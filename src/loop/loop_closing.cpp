#include "loop/loop_closing.hpp"

#include "bow/vocabulary.hpp"
#include "loop/loop_adapters.hpp"
#include "loop/loop_matching.hpp"
#include "map/keyframe.hpp"
#include "map/map.hpp"
#include "map/map_point.hpp"
#include "mapping/fusion.hpp"
#include "mapping/local_ba_adapter.hpp"
#include "optim/essential_graph.hpp"
#include "optim/global_ba.hpp"
#include "optim/relative_pose.hpp"

#include <spdlog/spdlog.h>

#include <Eigen/Core>
#include <Eigen/Geometry>
#include <algorithm>
#include <cassert>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <set>
#include <utility>
#include <vector>

namespace orb {

/// A loop that passed detection: the loop keyframe, the corrected pose of the current keyframe (`scw`, the original's
/// `mScw`), its matches into the loop keyframe's neighborhood and that neighborhood's points.
struct LoopClosing::Detection final {
  KeyFrameId loopKeyFrame;
  Sophus::SE3d scw;
  std::vector<MapPointId> matched;     ///< Per keypoint of the current keyframe: the loop point it matches.
  std::vector<MapPointId> loopPoints;  ///< Points of the loop keyframe and its covisible neighbors.
  int sim3Inliers = 0;
  int totalMatches = 0;
};

namespace {

void checkInvariants([[maybe_unused]] const Map& map) { assert(map.invariantViolations().empty()); }

Sophus::SE3d toSe3(const Sophus::Sim3d& sim3) {
  const Eigen::Quaterniond rotation = sim3.rxso3().quaternion().normalized();
  return {rotation, sim3.translation()};
}

double squaredSigma(const KeyFrame& keyFrame, int octave) {
  if (octave < 0 || std::cmp_greater_equal(octave, keyFrame.scaleFactors.size())) {
    return 1.0;
  }
  const auto scale = static_cast<double>(keyFrame.scaleFactors.at(static_cast<std::size_t>(octave)));
  return scale * scale;
}

/// The keyframe and its covisible neighbors (live ones), the keyframe first.
std::vector<KeyFrameId> neighborhood(const Map& map, KeyFrameId id) {
  std::vector<KeyFrameId> ids{id};
  if (const KeyFrame* keyFrame = map.keyFrame(id); keyFrame != nullptr) {
    for (const CovisibilityEdge& edge : keyFrame->covisibility) {
      if (map.keyFrame(edge.keyFrame) != nullptr) {
        ids.push_back(edge.keyFrame);
      }
    }
  }
  return ids;
}

/// One candidate under RANSAC.
struct Attempt final {
  KeyFrameId candidate;
  loop::KeypointPairs pairs;
  std::vector<std::size_t> pairOfCorrespondence;  ///< Index into `pairs` of each solver correspondence.
  std::unique_ptr<loop::Sim3Solver> solver;
  bool discarded = false;
};

std::optional<Attempt> prepareAttempt(const Map& map, KeyFrameId currentId, KeyFrameId candidateId,
                                      const LoopClosingParams& params) {
  Attempt attempt;
  attempt.candidate = candidateId;
  attempt.pairs = loop::matchByBow(map, currentId, candidateId, params.bow);
  if (std::cmp_less(attempt.pairs.size(), params.minBowMatches)) {
    return std::nullopt;
  }
  const KeyFrame* currentPtr = map.keyFrame(currentId);
  const KeyFrame* candidatePtr = map.keyFrame(candidateId);
  if (currentPtr == nullptr || candidatePtr == nullptr) {
    return std::nullopt;
  }
  const KeyFrame& current = *currentPtr;
  const KeyFrame& candidate = *candidatePtr;
  std::vector<loop::Sim3Correspondence> correspondences;
  for (std::size_t i = 0; i < attempt.pairs.size(); ++i) {
    const BowMatch& pair = attempt.pairs[i];
    const MapPoint* point1 = map.mapPoint(current.points.at(pair.first));
    const MapPoint* point2 = map.mapPoint(candidate.points.at(pair.second));
    if (point1 == nullptr || point2 == nullptr) {
      continue;
    }
    const Eigen::Vector3d p1 = current.tcw * point1->positionW;
    const Eigen::Vector3d p2 = candidate.tcw * point2->positionW;
    if (p1.z() <= 0.0 || p2.z() <= 0.0) {
      continue;
    }
    const cv::KeyPoint& keypoint1 = current.keypoints.at(pair.first);
    const cv::KeyPoint& keypoint2 = candidate.keypoints.at(pair.second);
    correspondences.push_back({.p1 = p1,
                               .p2 = p2,
                               .uv1 = {static_cast<double>(keypoint1.pt.x), static_cast<double>(keypoint1.pt.y)},
                               .uv2 = {static_cast<double>(keypoint2.pt.x), static_cast<double>(keypoint2.pt.y)},
                               .maxError1 = loop::kSim3Chi2 * squaredSigma(current, keypoint1.octave),
                               .maxError2 = loop::kSim3Chi2 * squaredSigma(candidate, keypoint2.octave)});
    attempt.pairOfCorrespondence.push_back(i);
  }
  if (std::cmp_less(correspondences.size(), params.minBowMatches)) {
    return std::nullopt;
  }
  const loop::Sim3Intrinsics intrinsics{
      .fx = current.camera.fx, .fy = current.camera.fy, .cx = current.camera.cx, .cy = current.camera.cy};
  attempt.solver = std::make_unique<loop::Sim3Solver>(std::move(correspondences), intrinsics, params.solver);
  return attempt;
}

/// The RANSAC result `t12` (`p1 = t12 * p2`) of `attempt`: guided match with it, refine with all matches. Returns the
/// refined pose and the matched points (per keypoint of the current keyframe) if enough matches survive.
struct Refined final {
  Sophus::SE3d t12;
  std::vector<MapPointId> matched;
  int inliers = 0;
};

std::optional<Refined> refineAttempt(const Map& map, KeyFrameId currentId, const Attempt& attempt,
                                     const loop::Sim3Result& ransac, const LoopClosingParams& params) {
  const KeyFrame* currentPtr = map.keyFrame(currentId);
  const KeyFrame* candidatePtr = map.keyFrame(attempt.candidate);
  if (currentPtr == nullptr || candidatePtr == nullptr) {
    return std::nullopt;
  }
  const KeyFrame& current = *currentPtr;
  const KeyFrame& candidate = *candidatePtr;
  const Sophus::SE3d t12 = toSe3(ransac.t12);

  loop::KeypointPairs pairs;
  for (std::size_t i = 0; i < ransac.inliers.size(); ++i) {
    if (ransac.inliers[i]) {
      pairs.push_back(attempt.pairs.at(attempt.pairOfCorrespondence.at(i)));
    }
  }
  const optim::PinholeStereo camera{.fx = current.camera.fx,
                                    .fy = current.camera.fy,
                                    .cx = current.camera.cx,
                                    .cy = current.camera.cy,
                                    .bf = current.camera.bf};
  const auto buildMatches =
      [&](const loop::KeypointPairs& list) -> std::optional<std::vector<optim::RelativePoseMatch>> {
    std::vector<optim::RelativePoseMatch> matches;
    for (const BowMatch& pair : list) {
      const MapPoint* point1 = map.mapPoint(current.points.at(pair.first));
      const MapPoint* point2 = map.mapPoint(candidate.points.at(pair.second));
      if (point1 == nullptr || point2 == nullptr) {
        return std::nullopt;
      }
      const cv::KeyPoint& keypoint1 = current.keypoints.at(pair.first);
      const cv::KeyPoint& keypoint2 = candidate.keypoints.at(pair.second);
      matches.push_back({.p1 = current.tcw * point1->positionW,
                         .p2 = candidate.tcw * point2->positionW,
                         .uv1 = {static_cast<double>(keypoint1.pt.x), static_cast<double>(keypoint1.pt.y)},
                         .uv2 = {static_cast<double>(keypoint2.pt.x), static_cast<double>(keypoint2.pt.y)},
                         .invSigma2One = 1.0 / squaredSigma(current, keypoint1.octave),
                         .invSigma2Two = 1.0 / squaredSigma(candidate, keypoint2.octave)});
    }
    return matches;
  };

  const loop::KeypointPairs more = loop::searchBySim3(map, currentId, attempt.candidate, t12, pairs, params.sim3Radius,
                                                      params.sim3MaxDescriptorDistance);
  pairs.insert(pairs.end(), more.begin(), more.end());
  const auto matches = buildMatches(pairs);
  if (!matches) {
    return std::nullopt;
  }
  const optim::RelativePoseResult refined = optim::optimizeRelativePose(*matches, camera, t12, params.refine);
  if (refined.numInliers < params.minRefinedInliers) {
    return std::nullopt;
  }
  Refined out;
  out.t12 = refined.t12;
  out.inliers = refined.numInliers;
  out.matched.assign(current.keypoints.size(), MapPointId{});
  for (std::size_t i = 0; i < pairs.size(); ++i) {
    if (refined.inliers[i]) {
      out.matched.at(pairs[i].first) = candidate.points.at(pairs[i].second);
    }
  }
  return out;
}

/// Points of the keyframe `id` and its neighbors, each once, in neighbor order.
std::vector<MapPointId> neighborhoodPoints(const Map& map, KeyFrameId id) {
  std::vector<MapPointId> points;
  std::set<std::uint64_t> seen;
  for (const KeyFrameId handle : neighborhood(map, id)) {
    const KeyFrame* keyFrame = map.keyFrame(handle);
    if (keyFrame == nullptr) {
      continue;
    }
    for (const MapPointId pointId : keyFrame->points) {
      const MapPoint* point = map.mapPoint(pointId);
      if (point != nullptr && seen.insert(point->serial).second) {
        points.push_back(pointId);
      }
    }
  }
  return points;
}

}  // namespace

std::optional<LoopClosing::Detection> LoopClosing::detect(const Map& map, KeyFrameId currentId,
                                                          LoopClosingStats& stats) {
  const KeyFrame* current = map.keyFrame(currentId);
  if (current == nullptr || current->bow.empty()) {
    return std::nullopt;
  }
  stats.detectionRan = true;

  // The lowest score of the current keyframe against its own neighbors: a loop candidate must look at least as
  // similar as that.
  double minScore = 1.0;
  std::set<KeyFrameId> connected;
  for (const CovisibilityEdge& edge : current->covisibility) {
    const KeyFrame* neighbor = map.keyFrame(edge.keyFrame);
    if (neighbor == nullptr) {
      continue;
    }
    connected.insert(edge.keyFrame);
    minScore = std::min(minScore, Vocabulary::score(current->bow, neighbor->bow));
  }
  const std::vector<KeyFrameId> found =
      map.keyFrameDatabase().detectLoopCandidates(map, currentId, minScore, connected, settings.candidates);
  stats.candidates = static_cast<int>(found.size());

  std::vector<loop::LoopCandidate<KeyFrameId>> candidates;
  for (const KeyFrameId id : found) {
    loop::LoopCandidate<KeyFrameId> candidate{.id = id, .group = {}};
    if (const KeyFrame* keyFrame = map.keyFrame(id); keyFrame != nullptr) {
      for (const CovisibilityEdge& edge : keyFrame->covisibility) {
        candidate.group.push_back(edge.keyFrame);
      }
    }
    candidates.push_back(std::move(candidate));
  }
  const std::vector<KeyFrameId> consistent = consistency.update(candidates);
  stats.consistent = static_cast<int>(consistent.size());
  if (consistent.empty()) {
    return std::nullopt;
  }

  // Sim3 of each consistent candidate: bag-of-words matches, then RANSAC rounds of a few iterations per candidate in
  // turn until one succeeds or all give up.
  std::vector<Attempt> attempts;
  for (const KeyFrameId id : consistent) {
    if (auto attempt = prepareAttempt(map, currentId, id, settings)) {
      attempts.push_back(std::move(*attempt));
    }
  }
  stats.withMatches = static_cast<int>(attempts.size());
  std::size_t active = attempts.size();
  std::optional<Refined> accepted;
  KeyFrameId loopKeyFrame;
  while (active > 0 && !accepted) {
    for (Attempt& attempt : attempts) {
      if (attempt.discarded) {
        continue;
      }
      const auto result = attempt.solver->iterate(settings.ransacChunk);
      if (!result) {
        if (result.error() != loop::Sim3Failure::notConverged) {
          attempt.discarded = true;
          --active;
        }
        continue;
      }
      if (auto refined = refineAttempt(map, currentId, attempt, *result, settings)) {
        accepted = std::move(refined);
        loopKeyFrame = attempt.candidate;
        break;
      }
    }
  }
  if (!accepted) {
    return std::nullopt;
  }

  // Confirm: project the loop keyframe's neighborhood into the current keyframe with the corrected pose.
  Detection detection;
  detection.loopKeyFrame = loopKeyFrame;
  const KeyFrame* loopFrame = map.keyFrame(loopKeyFrame);
  if (loopFrame == nullptr) {
    return std::nullopt;
  }
  detection.scw = accepted->t12 * loopFrame->tcw;
  detection.matched = std::move(accepted->matched);
  detection.sim3Inliers = accepted->inliers;
  detection.loopPoints = neighborhoodPoints(map, loopKeyFrame);
  loop::searchByProjectionWithPose(map, currentId, detection.scw, detection.loopPoints, detection.matched,
                                   settings.projectionRadius);
  detection.totalMatches =
      static_cast<int>(std::ranges::count_if(detection.matched, [](const MapPointId point) { return point.valid(); }));
  stats.sim3Inliers = detection.sim3Inliers;
  stats.totalMatches = detection.totalMatches;
  if (detection.totalMatches < settings.minTotalMatches) {
    return std::nullopt;
  }
  return detection;
}

namespace {

/// The corrected poses of the current keyframe's neighborhood and what has to move with them (read side).
struct Correction final {
  std::vector<KeyFrameId> connected;                       ///< Current first, then its neighbors.
  std::vector<Sophus::SE3d> before;                        ///< Pose of each before the correction.
  std::vector<Sophus::SE3d> after;                         ///< Corrected pose of each.
  std::map<KeyFrameId, Sophus::SE3d> nonCorrected;         ///< Poses of ALL keyframes before the correction.
  std::vector<std::vector<KeyFrameId>> previousNeighbors;  ///< Neighbors of each before the fusion.
  struct PointMove final {
    MapPointId point;
    Eigen::Vector3d position;
    KeyFrameId by;  ///< The neighbor whose correction moved it.
  };
  std::vector<PointMove> pointMoves;
};

Correction planCorrection(const Map& map, KeyFrameId currentId, const Sophus::SE3d& scw) {
  Correction plan;
  const KeyFrame* currentFrame = map.keyFrame(currentId);
  if (currentFrame == nullptr) {
    return plan;
  }
  const Sophus::SE3d twcCurrent = currentFrame->tcw.inverse();
  std::vector<const KeyFrame*> frames;
  for (const KeyFrameId id : neighborhood(map, currentId)) {
    const KeyFrame* keyFrame = map.keyFrame(id);
    if (keyFrame == nullptr) {
      continue;
    }
    plan.connected.push_back(id);
    frames.push_back(keyFrame);
    plan.before.push_back(keyFrame->tcw);
    // The neighbor keeps its pose relative to the current keyframe: Tic = Tiw * Twc.
    plan.after.push_back(id == currentId ? scw : (keyFrame->tcw * twcCurrent) * scw);
    std::vector<KeyFrameId> previous;
    for (const CovisibilityEdge& edge : keyFrame->covisibility) {
      previous.push_back(edge.keyFrame);
    }
    plan.previousNeighbors.push_back(std::move(previous));
  }
  map.keyFrames().forEach(
      [&plan](KeyFrameId id, const KeyFrame& keyFrame) { plan.nonCorrected.emplace(id, keyFrame.tcw); });
  std::set<MapPointId> moved;
  for (std::size_t k = 0; k < plan.connected.size(); ++k) {
    const Sophus::SE3d twcCorrected = plan.after[k].inverse();
    for (const MapPointId pointId : frames[k]->points) {
      const MapPoint* point = map.mapPoint(pointId);
      if (point == nullptr || !moved.insert(pointId).second) {
        continue;
      }
      // Into the camera with the old pose, back to the world with the corrected pose.
      plan.pointMoves.push_back(
          {.point = pointId, .position = twcCorrected * (plan.before[k] * point->positionW), .by = plan.connected[k]});
    }
  }
  return plan;
}

}  // namespace

void LoopClosing::correct(SharedMap& map, KeyFrameId currentId, const Detection& detection, LoopClosingStats& stats,
                          std::stop_token stopToken) {
  // 1. Plan the correction of the current keyframe's neighborhood.
  const Correction plan = map.read([&](const Map& view) { return planCorrection(view, currentId, detection.scw); });
  if (plan.connected.empty()) {  // the current keyframe is gone: nothing to correct
    spdlog::warn("loop closing: the current keyframe disappeared, loop not closed");
    return;
  }

  stats.tcwBefore = plan.before.front();
  stats.tcwSim3 = plan.after.front();
  stats.correctionDistance =
      (plan.after.front().inverse().translation() - plan.before.front().inverse().translation()).norm();

  // 2. Apply: poses and points of the neighborhood, then the matched loop points replace the current ones.
  std::map<MapPointId, KeyFrameId> correctedBy;
  map.write([&](Map& live) {
    for (std::size_t k = 0; k < plan.connected.size(); ++k) {
      live.setKeyFramePose(plan.connected[k], plan.after[k]);
    }
    for (const Correction::PointMove& move : plan.pointMoves) {
      if (live.setMapPointPosition(move.point, move.position)) {
        correctedBy.emplace(move.point, move.by);
      }
    }
    for (const Correction::PointMove& move : plan.pointMoves) {
      live.updateMapPoint(move.point);
    }
    stats.pointsCorrected = static_cast<int>(correctedBy.size());

    FusionPlan fusion;
    const KeyFrame* current = live.keyFrame(currentId);
    for (std::size_t i = 0; current != nullptr && i < detection.matched.size(); ++i) {
      const MapPointId loopPoint = detection.matched[i];
      if (!loopPoint.valid() || live.mapPoint(loopPoint) == nullptr) {
        continue;
      }
      if (current->points.at(i).valid()) {
        fusion.merges.push_back({.first = loopPoint, .second = current->points.at(i), .keepFirst = true});
      } else {
        fusion.links.push_back({.point = loopPoint, .keyFrame = currentId, .keypoint = static_cast<std::uint32_t>(i)});
      }
    }
    stats.pointsFused += applyFusion(live, currentId, fusion).pointsMerged;
    checkInvariants(live);
  });

  // 3. Fuse the whole loop neighborhood into the corrected keyframes (their map poses are corrected now).
  const FusionPlan fusion = map.read([&](const Map& view) {
    FusionPlan found;
    for (const KeyFrameId id : plan.connected) {
      fuseIntoKeyFrame(view, id, detection.loopPoints, settings.fusion, found);
    }
    return found;
  });
  std::map<KeyFrameId, std::vector<CovisibilityEdge>> loopConnections;
  map.write([&](Map& live) {
    stats.pointsFused += applyFusion(live, currentId, fusion).pointsMerged;
    for (const KeyFrameId id : plan.connected) {
      live.updateCovisibility(id);
    }
    // New covisibility links that attach the two sides of the loop: neighbors that are neither old ones nor in the
    // current neighborhood.
    const std::set<KeyFrameId> inNeighborhood(plan.connected.begin(), plan.connected.end());
    for (std::size_t k = 0; k < plan.connected.size(); ++k) {
      const KeyFrame* keyFrame = live.keyFrame(plan.connected[k]);
      if (keyFrame == nullptr) {
        continue;
      }
      const std::set<KeyFrameId> previous(plan.previousNeighbors[k].begin(), plan.previousNeighbors[k].end());
      for (const CovisibilityEdge& edge : keyFrame->covisibility) {
        if (!previous.contains(edge.keyFrame) && !inNeighborhood.contains(edge.keyFrame)) {
          loopConnections[plan.connected[k]].push_back(edge);
        }
      }
    }
    checkInvariants(live);
  });

  // 4. Essential graph: read the problem, optimize without a lock, apply.
  loop::EssentialGraphContext context{.current = currentId,
                                      .loopKeyFrame = detection.loopKeyFrame,
                                      .nonCorrected = plan.nonCorrected,
                                      .parents = parents,
                                      .loopEdges = loopEdges,
                                      .loopConnections = std::move(loopConnections),
                                      .correctedReference = std::move(correctedBy)};
  const auto graph = map.read([&](const Map& view) { return loop::buildEssentialGraphInput(view, context); });
  std::optional<optim::EssentialGraphResult> optimized;
  if (graph) {
    if (auto result = optim::optimizeEssentialGraph(graph->problem, settings.essentialGraph, stopToken)) {
      optimized = *result;
    }
  }
  if (!optimized || optimized->stopped) {
    // The neighborhood was already moved, but the rest of the map was not: report it and do not record the loop (no
    // loop edge, not counted as closed), so that the next detection can try again.
    spdlog::warn("loop closing: essential graph {}, loop not recorded", !optimized ? "failed" : "stopped");
    stats.correctionFailed = true;
    return;
  }
  stats.essentialGraphCost0 = optimized->initialCost;
  stats.essentialGraphCost1 = optimized->finalCost;
  map.write([&](Map& live) {
    loop::applyEssentialGraph(live, *graph, *optimized);
    checkInvariants(live);
  });
  loopEdges.emplace_back(currentId, detection.loopKeyFrame);

  // 5. Global bundle adjustment (synchronous here: nothing is added to the map meanwhile).
  if (settings.globalBa && !stopToken.stop_requested()) {
    const auto input = map.read([&](const Map& view) { return loop::buildGlobalBaInput(view); });
    if (input) {
      const optim::LocalBaResult result =
          optim::globalBundleAdjustment(input->problem, input->camera, settings.globalBaParams, stopToken);
      if (!result.stopped) {
        map.write([&](Map& live) {
          loop::applyGlobalBa(live, *input, result);
          checkInvariants(live);
        });
        stats.globalBaRan = true;
      }
    }
  }
  stats.closed = true;
  stats.tcw = map.read([&](const Map& view) {
    const KeyFrame* current = view.keyFrame(currentId);
    return current != nullptr ? current->tcw : detection.scw;
  });
}

LoopClosingStats LoopClosing::processKeyFrame(SharedMap& map, KeyFrameId keyFrame, std::stop_token stopToken) {
  LoopClosingStats stats;
  // Spanning tree parent: the strongest covisible keyframe when the keyframe is first seen (the original's first
  // connection). The first keyframe of the map is the root and is never a loop query.
  const bool isRoot = map.write([&](Map& live) {
    const KeyFrame* current = live.keyFrame(keyFrame);
    if (current == nullptr) {
      return true;
    }
    if (const std::vector<KeyFrameId> best = live.bestCovisibleKeyFrames(keyFrame, 1); !best.empty()) {
      parents.emplace(keyFrame, best.front());
      return false;
    }
    return true;
  });
  const int index = keyFramesSeen++;
  if (isRoot || index < lastLoop + settings.minKeyFramesBetweenLoops) {
    return stats;
  }

  const std::optional<Detection> detection = map.read([&](const Map& view) { return detect(view, keyFrame, stats); });
  if (!detection) {
    return stats;
  }
  stats.loopFound = true;
  stats.loopKeyFrame = detection->loopKeyFrame;
  correct(map, keyFrame, *detection, stats, std::move(stopToken));
  if (stats.closed) {
    ++closed;
    lastLoop = index;
  }
  return stats;
}

}  // namespace orb

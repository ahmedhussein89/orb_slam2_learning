#include "loop/loop_closing.hpp"

#include "bow/vocabulary.hpp"
#include "core/profiling.hpp"
#include "features/bow_matching.hpp"
#include "loop/loop_adapters.hpp"
#include "loop/loop_consistency.hpp"
#include "loop/loop_matching.hpp"
#include "loop/sim3_solver.hpp"
#include "map/keyframe.hpp"
#include "map/map.hpp"
#include "map/map_point.hpp"
#include "mapping/fusion.hpp"
#include "mapping/local_ba_adapter.hpp"
#include "optim/essential_graph.hpp"
#include "optim/global_ba.hpp"
#include "optim/local_ba.hpp"
#include "optim/pose_optimizer.hpp"
#include "optim/relative_pose.hpp"

#include <opencv2/core/types.hpp>
#include <sophus/se3.hpp>
#include <sophus/sim3.hpp>
#include <spdlog/spdlog.h>

#include <Eigen/Core>
#include <Eigen/Geometry>
#include <algorithm>
#include <atomic>
#include <cassert>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <map>
#include <memory>
#include <mutex>
#include <optional>
#include <set>
#include <shared_mutex>
#include <stop_token>
#include <thread>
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
  std::uint64_t revision = 0;  ///< `Map::revision()` of the map the detection read: the correction needs the same one.
};

/// What the global BA thread shares with `LoopClosing`. Behind a `unique_ptr` so that `LoopClosing` stays movable and
/// the thread keeps valid addresses. `thread` is the last member: it is stopped and joined first on destruction.
struct LoopClosing::GlobalBaWorker final {
  std::shared_mutex gate;  ///< The merge holds it exclusively, the local mapping step shared.
  mutable std::mutex outcomeMutex;
  std::optional<GlobalBaOutcome> outcome;
  std::atomic<bool> running{false};
  std::atomic<int> merges{0};
  std::jthread thread;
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
std::vector<KeyFrameId> neighborhood(const Map& map, KeyFrameId keyFrameId) {
  std::vector<KeyFrameId> ids{keyFrameId};
  if (const KeyFrame* keyFrame = map.keyFrame(keyFrameId); keyFrame != nullptr) {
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
    const BowMatch& pair = attempt.pairs.at(i);
    const MapPoint* point1 = map.mapPoint(current.points.at(pair.first));
    const MapPoint* point2 = map.mapPoint(candidate.points.at(pair.second));
    if (point1 == nullptr || point2 == nullptr) {
      continue;
    }
    const Eigen::Vector3d inCurrent = current.tcw * point1->positionW;
    const Eigen::Vector3d inCandidate = candidate.tcw * point2->positionW;
    if (inCurrent.z() <= 0.0 || inCandidate.z() <= 0.0) {
      continue;
    }
    const cv::KeyPoint& keypoint1 = current.keypoints.at(pair.first);
    const cv::KeyPoint& keypoint2 = candidate.keypoints.at(pair.second);
    correspondences.push_back({.p1 = inCurrent,
                               .p2 = inCandidate,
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
    if (ransac.inliers.at(i)) {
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
    if (refined.inliers.at(i)) {
      out.matched.at(pairs.at(i).first) = candidate.points.at(pairs.at(i).second);
    }
  }
  return out;
}

/// Points of the keyframe `keyFrameId` and its neighbors, each once, in neighbor order.
std::vector<MapPointId> neighborhoodPoints(const Map& map, KeyFrameId keyFrameId) {
  std::vector<MapPointId> points;
  std::set<std::uint64_t> seen;
  for (const KeyFrameId handle : neighborhood(map, keyFrameId)) {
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

namespace {

constexpr std::chrono::milliseconds kGateRetry{1};

/// What the global BA thread works on: the problem as the map was right after the essential graph, read by the caller
/// (so the set of keyframes in it is known and does not depend on when the thread starts).
struct GlobalBaJob final {
  std::optional<LocalBaInput> input;
  std::uint64_t revision = 0;
};

/// The body of the global BA thread: compute with no lock, then merge under the gate and the exclusive map lock. Stale
/// IDs are skipped by the merge; a stop request before the merge discards the result.
GlobalBaOutcome runGlobalBa(SharedMap& map, std::shared_mutex& gate, const GlobalBaJob& job,
                            const optim::GlobalBaParams& params, const std::stop_token& stopToken) {
  ORB_ZONE("global BA thread");
  GlobalBaOutcome outcome;
  const auto& input = job.input;
  if (!input) {
    return outcome;
  }
  const optim::LocalBaResult result = optim::globalBundleAdjustment(input->problem, input->camera, params, stopToken);
  if (result.stopped) {
    outcome.stopped = true;
    return outcome;
  }
  // Wait for the local mapping step that may be running (it holds the gate shared). Polled so that a stop request is
  // not stuck behind a holder that waits for this thread to finish.
  std::unique_lock gateLock(gate, std::defer_lock);
  while (!gateLock.try_lock()) {
    if (stopToken.stop_requested()) {
      outcome.stopped = true;
      return outcome;
    }
    std::this_thread::sleep_for(kGateRetry);
  }
  map.write([&](Map& live) {
    if (stopToken.stop_requested()) {  // a new loop arrived: its correction starts from the map as it is
      outcome.stopped = true;
      return;
    }
    const loop::GlobalBaMergeStats merged = loop::mergeGlobalBa(live, *input, result);
    outcome.merged = merged.applied;
    outcome.keyFramesUpdated = merged.keyFramesUpdated;
    outcome.keyFramesPropagated = merged.keyFramesPropagated;
    outcome.keyFramesStale = merged.keyFramesStale;
    outcome.pointsUpdated = merged.pointsUpdated;
    outcome.pointsPropagated = merged.pointsPropagated;
    outcome.pointsStale = merged.pointsStale;
    outcome.revisionsBehind = live.revision() - job.revision;
    checkInvariants(live);
  });
  return outcome;
}

}  // namespace

LoopClosing::LoopClosing(LoopClosingParams params)
    : settings(std::move(params)),
      consistency(settings.consistencyThreshold),
      worker(std::make_unique<GlobalBaWorker>()) {}

LoopClosing::~LoopClosing() = default;
LoopClosing::LoopClosing(LoopClosing&&) noexcept = default;
LoopClosing& LoopClosing::operator=(LoopClosing&&) noexcept = default;

void LoopClosing::stopGlobalBa() {
  if (worker != nullptr && worker->thread.joinable()) {
    worker->thread.request_stop();
    worker->thread.join();
  }
}

void LoopClosing::waitForGlobalBa() const {
  if (worker != nullptr && worker->thread.joinable()) {
    worker->thread.join();
  }
}

bool LoopClosing::globalBaRunning() const noexcept { return worker != nullptr && worker->running.load(); }

std::optional<GlobalBaOutcome> LoopClosing::lastGlobalBa() const {
  if (worker == nullptr) {
    return std::nullopt;
  }
  const std::scoped_lock lock(worker->outcomeMutex);
  return worker->outcome;
}

int LoopClosing::globalBaMerges() const noexcept { return worker != nullptr ? worker->merges.load() : 0; }

std::shared_lock<std::shared_mutex> LoopClosing::holdMapping() const {
  return worker != nullptr ? std::shared_lock(worker->gate) : std::shared_lock<std::shared_mutex>();
}

void LoopClosing::startGlobalBa(SharedMap& map) {
  stopGlobalBa();  // joins the previous one; `worker` is idle now
  GlobalBaWorker& state = *worker;
  GlobalBaJob job = map.read([](const Map& view) {
    return GlobalBaJob{.input = loop::buildGlobalBaInput(view), .revision = view.revision()};
  });
  state.running = true;
  state.thread = std::jthread(
      [&map, &state, job = std::move(job), params = settings.globalBaParams](const std::stop_token& stopToken) {
        const GlobalBaOutcome outcome = runGlobalBa(map, state.gate, job, params, stopToken);
        {
          const std::scoped_lock lock(state.outcomeMutex);
          state.outcome = outcome;
        }
        if (outcome.merged) {
          ++state.merges;
        }
        state.running = false;
      });
}

namespace {

/// The lowest score of the current keyframe against its own neighbors: a loop candidate must look at least as similar
/// as that. `connected` receives the live neighbors.
double lowestNeighborScore(const Map& map, const KeyFrame& current, std::set<KeyFrameId>& connected) {
  double minScore = 1.0;
  for (const CovisibilityEdge& edge : current.covisibility) {
    const KeyFrame* neighbor = map.keyFrame(edge.keyFrame);
    if (neighbor == nullptr) {
      continue;
    }
    connected.insert(edge.keyFrame);
    minScore = std::min(minScore, Vocabulary::score(current.bow, neighbor->bow));
  }
  return minScore;
}

/// Each candidate with its covisibility group, for the consistency check.
std::vector<loop::LoopCandidate<KeyFrameId>> candidateGroups(const Map& map, const std::vector<KeyFrameId>& found) {
  std::vector<loop::LoopCandidate<KeyFrameId>> candidates;
  candidates.reserve(found.size());
  for (const KeyFrameId keyFrameId : found) {
    loop::LoopCandidate<KeyFrameId> candidate{.id = keyFrameId, .group = {}};
    if (const KeyFrame* keyFrame = map.keyFrame(keyFrameId); keyFrame != nullptr) {
      candidate.group.reserve(keyFrame->covisibility.size());
      for (const CovisibilityEdge& edge : keyFrame->covisibility) {
        candidate.group.push_back(edge.keyFrame);
      }
    }
    candidates.push_back(std::move(candidate));
  }
  return candidates;
}

struct AcceptedLoop final {
  Refined refined;
  KeyFrameId loopKeyFrame;
};

/// Sim3 of each consistent candidate: bag-of-words matches, then RANSAC rounds of a few iterations per candidate in
/// turn until one succeeds or all give up.
std::optional<AcceptedLoop> acceptLoop(const Map& map, KeyFrameId currentId, const std::vector<KeyFrameId>& consistent,
                                       const LoopClosingParams& settings, LoopClosingStats& stats) {
  std::vector<Attempt> attempts;
  attempts.reserve(consistent.size());
  for (const KeyFrameId keyFrameId : consistent) {
    if (auto attempt = prepareAttempt(map, currentId, keyFrameId, settings)) {
      attempts.push_back(std::move(*attempt));
    }
  }
  stats.withMatches = static_cast<int>(attempts.size());
  std::size_t active = attempts.size();
  while (active > 0) {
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
        return AcceptedLoop{.refined = std::move(*refined), .loopKeyFrame = attempt.candidate};
      }
    }
  }
  return std::nullopt;
}

}  // namespace

std::optional<LoopClosing::Detection> LoopClosing::detect(const Map& map, KeyFrameId currentId,
                                                          LoopClosingStats& stats) {
  const KeyFrame* current = map.keyFrame(currentId);
  if (current == nullptr || current->bow.empty()) {
    return std::nullopt;
  }
  stats.detectionRan = true;
  const std::uint64_t revision = map.revision();

  std::set<KeyFrameId> connected;
  const double minScore = lowestNeighborScore(map, *current, connected);
  const std::vector<KeyFrameId> found =
      map.keyFrameDatabase().detectLoopCandidates(map, currentId, minScore, connected, settings.candidates);
  stats.candidates = static_cast<int>(found.size());

  const std::vector<loop::LoopCandidate<KeyFrameId>> candidates = candidateGroups(map, found);
  const std::vector<KeyFrameId> consistent = consistency.update(candidates);
  stats.consistent = static_cast<int>(consistent.size());
  if (consistent.empty()) {
    return std::nullopt;
  }

  std::optional<AcceptedLoop> accepted = acceptLoop(map, currentId, consistent, settings, stats);
  if (!accepted) {
    return std::nullopt;
  }

  // Confirm: project the loop keyframe's neighborhood into the current keyframe with the corrected pose.
  Detection detection;
  detection.loopKeyFrame = accepted->loopKeyFrame;
  detection.revision = revision;
  const KeyFrame* loopFrame = map.keyFrame(detection.loopKeyFrame);
  if (loopFrame == nullptr) {
    return std::nullopt;
  }
  detection.scw = accepted->refined.t12 * loopFrame->tcw;
  detection.matched = std::move(accepted->refined.matched);
  detection.sim3Inliers = accepted->refined.inliers;
  detection.loopPoints = neighborhoodPoints(map, detection.loopKeyFrame);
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
  for (const KeyFrameId keyFrameId : neighborhood(map, currentId)) {
    const KeyFrame* keyFrame = map.keyFrame(keyFrameId);
    if (keyFrame == nullptr) {
      continue;
    }
    plan.connected.push_back(keyFrameId);
    frames.push_back(keyFrame);
    plan.before.push_back(keyFrame->tcw);
    // The neighbor keeps its pose relative to the current keyframe: Tic = Tiw * Twc.
    plan.after.push_back(keyFrameId == currentId ? scw : (keyFrame->tcw * twcCurrent) * scw);
    std::vector<KeyFrameId> previous;
    previous.reserve(keyFrame->covisibility.size());
    for (const CovisibilityEdge& edge : keyFrame->covisibility) {
      previous.push_back(edge.keyFrame);
    }
    plan.previousNeighbors.push_back(std::move(previous));
  }
  map.keyFrames().forEach([&plan](KeyFrameId keyFrameId, const KeyFrame& keyFrame) {
    plan.nonCorrected.emplace(keyFrameId, keyFrame.tcw);
  });
  std::set<MapPointId> moved;
  for (std::size_t k = 0; k < plan.connected.size(); ++k) {
    const Sophus::SE3d twcCorrected = plan.after.at(k).inverse();
    for (const MapPointId pointId : frames.at(k)->points) {
      const MapPoint* point = map.mapPoint(pointId);
      if (point == nullptr || !moved.insert(pointId).second) {
        continue;
      }
      // Into the camera with the old pose, back to the world with the corrected pose.
      plan.pointMoves.push_back({.point = pointId,
                                 .position = twcCorrected * (plan.before.at(k) * point->positionW),
                                 .by = plan.connected.at(k)});
    }
  }
  return plan;
}

/// Step 2, poses and points: the neighborhood and its points move to the corrected poses. Returns, per point that
/// moved, the neighbor whose correction moved it.
std::map<MapPointId, KeyFrameId> applyPlan(Map& live, const Correction& plan, LoopClosingStats& stats) {
  std::map<MapPointId, KeyFrameId> correctedBy;
  for (std::size_t k = 0; k < plan.connected.size(); ++k) {
    live.setKeyFramePose(plan.connected.at(k), plan.after.at(k));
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
  return correctedBy;
}

/// Step 2, matched loop points replace the current ones (merge) or are added to the current keyframe (link).
void fuseMatchedLoopPoints(Map& live, KeyFrameId currentId, const std::vector<MapPointId>& matched,
                           LoopClosingStats& stats) {
  FusionPlan fusion;
  const KeyFrame* current = live.keyFrame(currentId);
  for (std::size_t i = 0; current != nullptr && i < matched.size(); ++i) {
    const MapPointId loopPoint = matched.at(i);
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
}

/// New covisibility links that attach the two sides of the loop: neighbors that are neither old ones nor in the
/// current neighborhood.
std::map<KeyFrameId, std::vector<CovisibilityEdge>> newLoopConnections(const Map& live, const Correction& plan) {
  std::map<KeyFrameId, std::vector<CovisibilityEdge>> loopConnections;
  const std::set<KeyFrameId> inNeighborhood(plan.connected.begin(), plan.connected.end());
  for (std::size_t k = 0; k < plan.connected.size(); ++k) {
    const KeyFrame* keyFrame = live.keyFrame(plan.connected.at(k));
    if (keyFrame == nullptr) {
      continue;
    }
    const std::set<KeyFrameId> previous(plan.previousNeighbors.at(k).begin(), plan.previousNeighbors.at(k).end());
    for (const CovisibilityEdge& edge : keyFrame->covisibility) {
      if (!previous.contains(edge.keyFrame) && !inNeighborhood.contains(edge.keyFrame)) {
        loopConnections[plan.connected.at(k)].push_back(edge);
      }
    }
  }
  return loopConnections;
}

/// Step 3: fuse the whole loop neighborhood into the corrected keyframes (their map poses are corrected now). Returns
/// the new covisibility links between the two sides of the loop.
std::map<KeyFrameId, std::vector<CovisibilityEdge>> fuseLoopNeighborhood(SharedMap& map, const Correction& plan,
                                                                         KeyFrameId currentId,
                                                                         const std::vector<MapPointId>& loopPoints,
                                                                         const FusionParams& fusionParams,
                                                                         LoopClosingStats& stats) {
  const FusionPlan fusion = map.read([&](const Map& view) {
    FusionPlan found;
    for (const KeyFrameId keyFrameId : plan.connected) {
      fuseIntoKeyFrame(view, keyFrameId, loopPoints, fusionParams, found);
    }
    return found;
  });
  std::map<KeyFrameId, std::vector<CovisibilityEdge>> loopConnections;
  map.write([&](Map& live) {
    stats.pointsFused += applyFusion(live, currentId, fusion).pointsMerged;
    for (const KeyFrameId keyFrameId : plan.connected) {
      live.updateCovisibility(keyFrameId);
    }
    loopConnections = newLoopConnections(live, plan);
    checkInvariants(live);
  });
  return loopConnections;
}

/// Step 4, the optimization without a lock. Nullopt if there is no problem or the solver failed.
std::optional<optim::EssentialGraphResult> solveEssentialGraph(const std::optional<loop::EssentialGraphInput>& graph,
                                                               const optim::EssentialGraphParams& params,
                                                               const std::stop_token& stopToken) {
  if (!graph) {
    return std::nullopt;
  }
  auto result = optim::optimizeEssentialGraph(graph->problem, params, stopToken);
  if (!result) {
    return std::nullopt;
  }
  return *result;
}

/// Step 5, synchronous mode (nothing is added to the map meanwhile). True if the BA finished and was applied.
bool runSynchronousGlobalBa(SharedMap& map, const optim::GlobalBaParams& params, const std::stop_token& stopToken) {
  const auto input = map.read([&](const Map& view) { return loop::buildGlobalBaInput(view); });
  if (!input) {
    return false;
  }
  const optim::LocalBaResult result = optim::globalBundleAdjustment(input->problem, input->camera, params, stopToken);
  if (result.stopped) {
    return false;
  }
  map.write([&](Map& live) {
    loop::applyGlobalBa(live, *input, result);
    checkInvariants(live);
  });
  return true;
}

}  // namespace

void LoopClosing::correct(SharedMap& map, KeyFrameId currentId, const Detection& detection, LoopClosingStats& stats,
                          const std::stop_token& stopToken) {
  ORB_ZONE("loop correction");
  // 0. A global BA of an earlier loop that is still running is stopped (its result would be for the map before this
  // loop). If it merged since the detection read the map, the detection is stale: drop it, the next keyframe finds the
  // loop again.
  stopGlobalBa();
  if (map.read([&](const Map& view) { return view.revision() != detection.revision; })) {
    spdlog::info("loop closing: the map changed since the loop was detected, loop dropped");
    stats.staleDetection = true;
    return;
  }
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
    correctedBy = applyPlan(live, plan, stats);
    fuseMatchedLoopPoints(live, currentId, detection.matched, stats);
  });

  // 3. Fuse the whole loop neighborhood into the corrected keyframes (their map poses are corrected now).
  auto loopConnections = fuseLoopNeighborhood(map, plan, currentId, detection.loopPoints, settings.fusion, stats);

  // 4. Essential graph: read the problem, optimize without a lock, apply.
  loop::EssentialGraphContext context{.current = currentId,
                                      .loopKeyFrame = detection.loopKeyFrame,
                                      .nonCorrected = plan.nonCorrected,
                                      .loopEdges = loopEdges,
                                      .loopConnections = std::move(loopConnections),
                                      .correctedReference = std::move(correctedBy)};
  const auto graph = map.read([&](const Map& view) { return loop::buildEssentialGraphInput(view, context); });
  const std::optional<optim::EssentialGraphResult> optimized =
      solveEssentialGraph(graph, settings.essentialGraph, stopToken);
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

  // 5. Global bundle adjustment: on its own thread (the merge propagates what was added meanwhile), or synchronous
  // (nothing is added to the map meanwhile).
  if (settings.globalBa && !stopToken.stop_requested()) {
    if (settings.threadedGlobalBa) {
      startGlobalBa(map);
      stats.globalBaStarted = true;
    } else if (runSynchronousGlobalBa(map, settings.globalBaParams, stopToken)) {
      stats.globalBaRan = true;
    }
  }
  stats.closed = true;
  stats.tcw = map.read([&](const Map& view) {
    const KeyFrame* current = view.keyFrame(currentId);
    return current != nullptr ? current->tcw : detection.scw;
  });
}

LoopClosingStats LoopClosing::processKeyFrame(SharedMap& map, KeyFrameId keyFrame, const std::stop_token& stopToken) {
  ORB_ZONE("loop closing");
  LoopClosingStats stats;
  // The first keyframe of the map (the spanning tree root, no covisible keyframe) is never a loop query.
  const bool isRoot = map.read([&](const Map& view) {
    return view.keyFrame(keyFrame) == nullptr || view.bestCovisibleKeyFrames(keyFrame, 1).empty();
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
  correct(map, keyFrame, *detection, stats, stopToken);
  if (stats.closed) {
    ++closed;
    lastLoop = index;
  }
  return stats;
}

}  // namespace orb

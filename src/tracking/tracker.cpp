#include "tracking/tracker.hpp"

#include "bow/vocabulary.hpp"
#include "core/bow_types.hpp"
#include "core/profiling.hpp"
#include "core/stereo_camera.hpp"
#include "features/bow_matching.hpp"
#include "features/brief_pattern.hpp"
#include "features/keypoint_grid.hpp"
#include "features/projection_matching.hpp"
#include "loop/loop_closing.hpp"
#include "map/frame.hpp"
#include "map/keyframe.hpp"
#include "map/keyframe_database.hpp"
#include "map/map.hpp"
#include "map/map_point.hpp"
#include "mapping/local_mapper.hpp"
#include "mapping/local_mapping.hpp"
#include "optim/pose_optimizer.hpp"
#include "tracking/motion_model.hpp"

#include <opencv2/calib3d.hpp>
#include <opencv2/core/mat.hpp>
#include <opencv2/core/matx.hpp>
#include <opencv2/core/types.hpp>
#include <sophus/se3.hpp>
#include <spdlog/common.h>
#include <spdlog/spdlog.h>

#include <Eigen/Core>
#include <algorithm>
#include <cassert>
#include <cstddef>
#include <cstdint>
#include <map>
#include <memory>
#include <optional>
#include <span>
#include <tuple>
#include <utility>
#include <vector>

namespace orb {

// The indices are bounded by the sizes of parallel per-keypoint / per-point arrays checked at the top of each function,
// and these loops run for every frame: an unchecked access is intended here.
// NOLINTBEGIN(cppcoreguidelines-pro-bounds-avoid-unchecked-container-access)

namespace {

optim::PinholeStereo toPinhole(const StereoCamera& camera) {
  return {.fx = camera.fx, .fy = camera.fy, .cx = camera.cx, .cy = camera.cy, .bf = camera.bf};
}

std::span<const std::uint8_t> descriptorRow(const Frame& frame, std::size_t keypoint) {
  return {frame.descriptors.ptr<std::uint8_t>(static_cast<int>(keypoint)), kDescriptorBytes};
}

void appendDescriptor(SearchPoints& points, std::span<const std::uint8_t> descriptor) {
  points.descriptors.insert(points.descriptors.end(), descriptor.begin(), descriptor.end());
}

/// Projection search of all `points` in `frame` with the pose `tcw` and the given matcher settings.
std::vector<ProjectionMatch> searchPoints(const SearchPoints& points, const Frame& frame, const Sophus::SE3d& tcw,
                                          const ProjectionMatchParams& matcher) {
  const ProjectionCandidates candidates{.pointsW = points.positions,
                                        .descriptors = points.descriptors,
                                        .levels = points.levels,
                                        .angles = points.angles,
                                        .normals = points.normals};
  const ProjectionTarget target{.keypoints = frame.keypoints,
                                .descriptors = frame.descriptors,
                                .grid = frame.grid,
                                .uRight = frame.uRight,
                                .scaleFactors = frame.scaleFactors,
                                .camera = frame.camera,
                                .tcw = tcw};
  return searchByProjection(candidates, target, matcher);
}

std::vector<ProjectionMatch> searchPoints(const SearchPoints& points, const Frame& frame, const Sophus::SE3d& tcw,
                                          float radius, const TrackerParams& params) {
  ProjectionMatchParams matcher = params.matcher;
  matcher.radius = radius;
  return searchPoints(points, frame, tcw, matcher);
}

/// Pose observation of keypoint `keypoint` of `frame` matched to the world point `pointW`. A keypoint with a stereo
/// match gives a 3 DOF observation (uL, v, uR), the others 2 DOF. A keypoint of a coarse pyramid level is less precise:
/// its weight is 1 / scaleFactor^(2 level).
optim::PoseObservation poseObservation(const Frame& frame, std::size_t keypoint, const Eigen::Vector3d& pointW) {
  const cv::KeyPoint& keyPoint = frame.keypoints[keypoint];
  const auto scale = static_cast<double>(frame.scaleFactors[static_cast<std::size_t>(keyPoint.octave)]);
  return {.pointW = pointW,
          .uv = {static_cast<double>(keyPoint.pt.x), static_cast<double>(keyPoint.pt.y)},
          .uRight = static_cast<double>(frame.uRight[keypoint]),
          .invSigma2 = 1.0 / (scale * scale)};
}

/// True if `pointW` is in view of `frame` at `tcw`: in front of the camera, projected inside the image bounds, and (if
/// `normal` is given, point -> camera) seen from within acos(`minViewCos`) of it. The same tests the projection search
/// applies, so "visible" means "the search could have found it".
bool isInView(const Frame& frame, const Sophus::SE3d& tcw, const Eigen::Vector3d& pointW, const Eigen::Vector3d* normal,
              float minViewCos) {
  const Eigen::Vector3d pointCam = tcw * pointW;
  if (!(pointCam.z() > 0.0)) {
    return false;
  }
  const Eigen::Vector2d pixel = frame.camera.project(pointCam);
  const ImageBounds& bounds = frame.grid.bounds;
  const auto pixelU = static_cast<float>(pixel.x());
  const auto pixelV = static_cast<float>(pixel.y());
  const bool inside = pixelU >= bounds.minX && pixelU < bounds.maxX && pixelV >= bounds.minY && pixelV < bounds.maxY;
  if (!inside) {
    return false;
  }
  if (normal == nullptr) {
    return true;
  }
  const Eigen::Vector3d toCamera = (tcw.inverse().translation() - pointW).normalized();
  return toCamera.dot(*normal) >= static_cast<double>(minViewCos);
}

/// Pose (world -> camera) of `reference` in the current map, also if it was erased since: the records of erased
/// keyframes lead to one that is alive. Nullopt if the chain ends without one. Read side.
std::optional<Sophus::SE3d> referencePose(const Map& map, KeyFrameId reference) {
  const std::optional<Map::ResolvedReference> resolved = map.resolveReference(reference);
  if (!resolved) {
    return std::nullopt;
  }
  const KeyFrame* alive = map.keyFrame(resolved->alive);
  return alive != nullptr ? std::optional<Sophus::SE3d>(resolved->trelative * alive->tcw) : std::nullopt;
}

/// Counts the close keypoints (valid depth below `thDepth`) with and without a map point into `input`.
void countCloseKeypoints(const Frame& frame, std::span<const MapPointId> points, KeyFrameDecisionInput& input) {
  for (std::size_t i = 0; i < frame.keypoints.size(); ++i) {
    const auto depth = static_cast<double>(frame.depth[i]);
    if (depth <= 0.0 || depth >= frame.thDepth) {
      continue;
    }
    if (points[i].valid()) {
      ++input.trackedClose;
    } else {
      ++input.nonTrackedClose;
    }
  }
}

}  // namespace

bool needNewKeyFrame(const KeyFrameDecisionInput& input, const KeyFrameDecisionParams& params) {
  const bool needClose =
      input.trackedClose < params.maxTrackedClose && input.nonTrackedClose > params.minNonTrackedClose;
  const bool weakTracking =
      static_cast<double>(input.inliers) < params.referenceRatio * static_cast<double>(input.referenceMatches);
  if (!(weakTracking || needClose) || input.inliers <= params.minInliers) {
    return false;
  }
  if (input.mapperIdle) {
    return true;
  }
  // A busy local mapper: a short queue and, as in the original, a strong reason on top of the usual one.
  const bool veryWeakTracking =
      static_cast<double>(input.inliers) < params.busyReferenceRatio * static_cast<double>(input.referenceMatches);
  const bool longSinceKeyFrame = input.framesSinceKeyFrame >= params.maxFramesSinceKeyFrame;
  return input.mapperQueue < params.maxQueuedKeyFrames && (veryWeakTracking || needClose || longSinceKeyFrame);
}

TrackAttempt trackFromPose(const SearchPoints& points, const Frame& frame, const Sophus::SE3d& initialTcw, float radius,
                           const TrackerParams& params) {
  TrackAttempt attempt;
  attempt.tcw = initialTcw;
  if (points.empty() || frame.keypoints.empty()) {
    return attempt;
  }
  // A frame built by `buildFrame` has one stereo entry per keypoint; refuse a malformed one instead of reading outside.
  if (frame.uRight.size() != frame.keypoints.size()) {
    return attempt;
  }

  // 1. Match: the radius is widened once if the first search finds too little (e.g. the motion model was off).
  std::vector<ProjectionMatch> matches = searchPoints(points, frame, initialTcw, radius, params);
  if (matches.size() < static_cast<std::size_t>(params.minMatches)) {
    matches = searchPoints(points, frame, initialTcw, radius * params.widenFactor, params);
  }
  attempt.numMatches = static_cast<int>(matches.size());
  if (matches.size() < static_cast<std::size_t>(params.minMatches)) {
    return attempt;
  }

  // 2. Refine the pose with the matches.
  std::vector<optim::PoseObservation> observations;
  observations.reserve(matches.size());
  for (const ProjectionMatch& match : matches) {
    observations.push_back(poseObservation(frame, match.keypoint, points.positions[match.candidate]));
  }
  const optim::PoseResult result =
      optim::optimizePose(initialTcw, observations, toPinhole(frame.camera), params.optimizer);

  // 3. Keep the inlier matches only.
  attempt.tcw = result.tcw;
  attempt.numInliers = result.numInliers;
  for (std::size_t i = 0; i < matches.size(); ++i) {
    if (result.isInlier[i]) {
      attempt.inliers.push_back(matches[i]);
    }
  }
  attempt.success = result.numInliers >= params.minInliers;
  return attempt;
}

TrackAttempt trackWithMotionModel(const SearchPoints& points, const Frame& frame, const Sophus::SE3d& predictedTcw,
                                  const TrackerParams& params) {
  return trackFromPose(points, frame, predictedTcw, params.searchRadius, params);
}

TrackAttempt trackWithLastPose(const SearchPoints& points, const Frame& frame, const Sophus::SE3d& lastTcw,
                               const TrackerParams& params) {
  return trackFromPose(points, frame, lastTcw, params.searchRadius * params.fallbackFactor, params);
}

std::vector<std::uint32_t> selectNewPointKeypoints(const Frame& frame, const std::vector<bool>& taken,
                                                   int minNewPoints) {
  assert(taken.size() == frame.keypoints.size());

  // Candidates: free keypoints with a stereo depth, nearest first (ties by keypoint index: deterministic).
  std::vector<std::uint32_t> order;
  for (std::size_t i = 0; i < frame.keypoints.size(); ++i) {
    if (!taken[i] && frame.depth[i] > 0.0F) {
      order.push_back(static_cast<std::uint32_t>(i));
    }
  }
  std::ranges::sort(order, [&](std::uint32_t lhs, std::uint32_t rhs) {
    return frame.depth[lhs] != frame.depth[rhs] ? frame.depth[lhs] < frame.depth[rhs] : lhs < rhs;
  });

  std::vector<std::uint32_t> selected;
  for (const std::uint32_t keypointIndex : order) {
    if (static_cast<double>(frame.depth[keypointIndex]) > frame.thDepth &&
        std::cmp_greater_equal(selected.size(), minNewPoints)) {
      break;
    }
    selected.push_back(keypointIndex);
  }
  return selected;
}

SearchPoints lastFrameSearchPoints(const Map& map, const Frame& lastFrame, const Sophus::SE3d& lastTcw,
                                   std::span<const MapPointId> lastPoints, int minNewPoints) {
  SearchPoints out;
  const std::size_t count = lastFrame.keypoints.size();
  std::vector<bool> taken(count, false);
  for (std::size_t i = 0; i < count && i < lastPoints.size(); ++i) {
    const MapPoint* point = map.mapPoint(lastPoints[i]);
    if (point == nullptr) {
      continue;  // no point, or it went stale
    }
    const cv::KeyPoint& keyPoint = lastFrame.keypoints[i];
    out.positions.push_back(point->positionW);
    appendDescriptor(out, point->descriptor);
    out.levels.push_back(keyPoint.octave);
    out.angles.push_back(keyPoint.angle);
    out.ids.push_back(lastPoints[i]);
    taken[i] = true;
  }
  // Temporary points (the original's "visual odometry" points of the last frame): never stored in the map.
  const Sophus::SE3d twc = lastTcw.inverse();
  for (const std::uint32_t keypointIndex : selectNewPointKeypoints(lastFrame, taken, minNewPoints)) {
    const auto pointCam = unprojectKeypoint(lastFrame, keypointIndex);
    if (!pointCam) {
      continue;  // cannot happen (depth > 0 was checked), but keeps the access checked
    }
    const cv::KeyPoint& keyPoint = lastFrame.keypoints[keypointIndex];
    out.positions.push_back(twc * *pointCam);
    appendDescriptor(out, descriptorRow(lastFrame, keypointIndex));
    out.levels.push_back(keyPoint.octave);
    out.angles.push_back(keyPoint.angle);
    out.ids.emplace_back();
  }
  return out;
}

namespace {

/// K1 votes: keyframes that observe a matched point, with the number of shared points. Falls back to `fallback` (0
/// votes) if no matched point is observed by a live keyframe.
std::map<KeyFrameId, int> countKeyFrameVotes(const Map& map, std::span<const MapPointId> framePoints,
                                             KeyFrameId fallback) {
  std::map<KeyFrameId, int> votes;
  for (const MapPointId pointId : framePoints) {
    const MapPoint* point = map.mapPoint(pointId);
    if (point == nullptr) {
      continue;
    }
    for (const MapObservation& obs : point->observations) {
      if (map.keyFrame(obs.keyFrame) != nullptr) {
        ++votes[obs.keyFrame];
      }
    }
  }
  if (votes.empty() && map.keyFrame(fallback) != nullptr) {
    votes[fallback] = 0;
  }
  return votes;
}

/// K1 in creation order into `local.keyFrames`; the reference is the one with the most shared points (ties: the older).
void orderFirstNeighborhood(const Map& map, const std::map<KeyFrameId, int>& votes, LocalMap& local) {
  struct Voted {
    std::uint64_t serial = 0;
    KeyFrameId id;
    int votes = 0;
  };
  std::vector<Voted> k1Voted;
  k1Voted.reserve(votes.size());
  for (const auto& [keyFrameId, count] : votes) {
    if (const KeyFrame* keyFrame = map.keyFrame(keyFrameId); keyFrame != nullptr) {
      k1Voted.push_back({.serial = keyFrame->serial, .id = keyFrameId, .votes = count});
    }
  }
  std::ranges::sort(k1Voted, {}, &Voted::serial);
  int bestVotes = -1;
  for (const Voted& voted : k1Voted) {
    local.keyFrames.push_back(voted.id);
    if (voted.votes > bestVotes) {
      bestVotes = voted.votes;
      local.reference = voted.id;
    }
  }
}

/// K2: the strongest covisible neighbor of each K1 keyframe that is not in the local map yet.
void addSecondNeighborhood(const Map& map, LocalMap& local, const TrackerParams& params) {
  const std::size_t k1Size = local.keyFrames.size();
  for (std::size_t i = 0; i < k1Size; ++i) {
    if (std::cmp_greater_equal(local.keyFrames.size(), params.maxLocalKeyFrames)) {
      break;
    }
    for (const KeyFrameId neighbor :
         map.bestCovisibleKeyFrames(local.keyFrames[i], static_cast<std::size_t>(params.covisibleNeighbors))) {
      if (std::ranges::find(local.keyFrames, neighbor) == local.keyFrames.end()) {
        local.keyFrames.push_back(neighbor);
        break;
      }
    }
  }
}

/// Points of the reference keyframe with enough observations. As in the original the observations are weighted (a
/// stereo observation counts twice), so two stereo keyframes are enough.
int countReferenceMatches(const Map& map, KeyFrameId referenceId) {
  const int minObservations = map.keyFrames().size() <= 2 ? 2 : 3;
  int count = 0;
  if (const KeyFrame* reference = map.keyFrame(referenceId); reference != nullptr) {
    for (const MapPointId pointId : reference->points) {
      if (map.weightedObservations(pointId) >= minObservations) {
        ++count;
      }
    }
  }
  return count;
}

/// Points of the local keyframes, once each, in creation order (serial), without the ones already matched.
std::vector<std::pair<std::uint64_t, MapPointId>> localPointCandidates(const Map& map,
                                                                       std::span<const KeyFrameId> keyFrames,
                                                                       std::span<const MapPointId> framePoints) {
  std::vector<MapPointId> matched;
  for (const MapPointId pointId : framePoints) {
    if (pointId.valid()) {
      matched.push_back(pointId);
    }
  }
  std::ranges::sort(matched);
  std::vector<std::pair<std::uint64_t, MapPointId>> candidates;
  for (const KeyFrameId keyFrameId : keyFrames) {
    const KeyFrame* keyFrame = map.keyFrame(keyFrameId);
    if (keyFrame == nullptr) {
      continue;
    }
    for (const MapPointId pointId : keyFrame->points) {
      const MapPoint* point = map.mapPoint(pointId);
      if (point == nullptr || std::ranges::binary_search(matched, pointId)) {
        continue;
      }
      candidates.emplace_back(point->serial, pointId);
    }
  }
  std::ranges::sort(candidates);
  const auto duplicates = std::ranges::unique(candidates);
  candidates.erase(duplicates.begin(), duplicates.end());
  return candidates;
}

/// Frustum check (the projection into the image and the viewing angle are checked by the search): adds the candidates
/// in front of the camera and inside the point's scale invariance range to `local.points`.
void addFrustumPoints(const Map& map, const Frame& frame, const Sophus::SE3d& tcw,
                      std::span<const std::pair<std::uint64_t, MapPointId>> candidates, LocalMap& local) {
  const Eigen::Vector3d center = tcw.inverse().translation();
  for (const auto& [serial, pointId] : candidates) {
    const MapPoint* found = map.mapPoint(pointId);
    if (found == nullptr) {
      continue;
    }
    const MapPoint& point = *found;
    if ((tcw * point.positionW).z() <= 0.0) {
      continue;
    }
    const double distance = (point.positionW - center).norm();
    if (distance < kMinDistanceFactor * point.minDistance || distance > kMaxDistanceFactor * point.maxDistance) {
      continue;
    }
    local.points.positions.push_back(point.positionW);
    appendDescriptor(local.points, point.descriptor);
    local.points.levels.push_back(predictOctave(point.maxDistance, distance, frame.scaleFactors));
    local.points.normals.emplace_back(-point.normal);  // the matcher wants point -> camera
    local.points.ids.push_back(pointId);
  }
}

}  // namespace

LocalMap buildLocalMap(const Map& map, const Frame& frame, const Sophus::SE3d& tcw,
                       std::span<const MapPointId> framePoints, KeyFrameId fallbackReference,
                       const TrackerParams& params) {
  ORB_ZONE("buildLocalMap");
  LocalMap local;
  const std::map<KeyFrameId, int> votes = countKeyFrameVotes(map, framePoints, fallbackReference);
  if (votes.empty()) {
    return local;
  }
  orderFirstNeighborhood(map, votes, local);
  addSecondNeighborhood(map, local, params);
  local.referenceMatches = countReferenceMatches(map, local.reference);
  addFrustumPoints(map, frame, tcw, localPointCandidates(map, local.keyFrames, framePoints), local);
  return local;
}

LocalMapResult trackLocalMap(const Frame& frame, const TrackAttempt& attempt, const SearchPoints& attemptPoints,
                             const SearchPoints& localPoints, const TrackerParams& params) {
  ORB_ZONE("trackLocalMap");
  LocalMapResult result;
  result.tcw = attempt.tcw;
  if (frame.uRight.size() != frame.keypoints.size()) {
    return result;
  }

  // One association per keypoint: the attempt's inliers first.
  struct Association {
    bool matched = false;
    Eigen::Vector3d pointW = Eigen::Vector3d::Zero();
    MapPointId id;  ///< Invalid: a temporary point.
  };
  std::vector<Association> byKeypoint(frame.keypoints.size());
  for (const ProjectionMatch& match : attempt.inliers) {
    byKeypoint[match.keypoint] = {
        .matched = true, .pointW = attemptPoints.positions[match.candidate], .id = attemptPoints.ids[match.candidate]};
  }
  if (!localPoints.empty()) {
    ProjectionMatchParams matcher = params.matcher;
    matcher.radius = params.localMapRadius;
    matcher.nnRatio = params.localMapNnRatio;
    matcher.checkOrientation = false;  // as the original's local map search
    for (const ProjectionMatch& match : searchPoints(localPoints, frame, attempt.tcw, matcher)) {
      Association& slot = byKeypoint[match.keypoint];
      if (slot.matched && slot.id.valid()) {
        continue;  // keypoint already has a map point
      }
      slot = {
          .matched = true, .pointW = localPoints.positions[match.candidate], .id = localPoints.ids[match.candidate]};
    }
  }

  // Visible: the map points matched so far, and the local points that project into the image.
  for (const ProjectionMatch& match : attempt.inliers) {
    if (attemptPoints.ids[match.candidate].valid()) {
      result.visible.push_back(attemptPoints.ids[match.candidate]);
    }
  }
  const bool haveNormals = localPoints.normals.size() == localPoints.size();
  for (std::size_t i = 0; i < localPoints.size(); ++i) {
    const Eigen::Vector3d* normal = haveNormals ? &localPoints.normals[i] : nullptr;
    if (isInView(frame, attempt.tcw, localPoints.positions[i], normal, params.matcher.minViewCos)) {
      result.visible.push_back(localPoints.ids[i]);
    }
  }

  std::vector<optim::PoseObservation> observations;
  std::vector<std::uint32_t> keypoints;
  for (std::size_t i = 0; i < byKeypoint.size(); ++i) {
    if (!byKeypoint[i].matched) {
      continue;
    }
    observations.push_back(poseObservation(frame, i, byKeypoint[i].pointW));
    keypoints.push_back(static_cast<std::uint32_t>(i));
  }
  result.numMatches = static_cast<int>(observations.size());
  const optim::PoseResult optimized =
      optim::optimizePose(attempt.tcw, observations, toPinhole(frame.camera), params.optimizer);

  result.tcw = optimized.tcw;
  result.points.assign(frame.keypoints.size(), MapPointId{});
  for (std::size_t k = 0; k < keypoints.size(); ++k) {
    const MapPointId pointId = byKeypoint[keypoints[k]].id;
    if (!optimized.isInlier[k] || !pointId.valid()) {
      continue;
    }
    result.points[keypoints[k]] = pointId;
    ++result.numInliers;
  }
  result.success = result.numInliers >= params.minLocalMapInliers;
  return result;
}

std::vector<RelocalizationCandidate> relocalizationCandidates(const Map& map, const BowVector& bow,
                                                              const CandidateParams& params) {
  std::vector<RelocalizationCandidate> out;
  for (const KeyFrameId candidateId : map.keyFrameDatabase().detectRelocalizationCandidates(map, bow, params)) {
    const KeyFrame* keyFrame = map.keyFrame(candidateId);
    if (keyFrame == nullptr) {
      continue;
    }
    RelocalizationCandidate candidate;
    candidate.keyFrame = candidateId;
    candidate.keypoints = keyFrame->keypoints;
    candidate.descriptors = keyFrame->descriptors.clone();
    candidate.features = keyFrame->bowFeatures;
    candidate.hasPoint.assign(keyFrame->keypoints.size(), 0);
    candidate.pointOfKeypoint.assign(keyFrame->keypoints.size(), -1);
    for (std::size_t i = 0; i < keyFrame->points.size(); ++i) {
      const MapPoint* point = map.mapPoint(keyFrame->points[i]);
      if (point == nullptr) {
        continue;
      }
      candidate.hasPoint[i] = 1;
      candidate.pointOfKeypoint[i] = static_cast<std::int32_t>(candidate.points.size());
      candidate.points.positions.push_back(point->positionW);
      appendDescriptor(candidate.points, point->descriptor);
      candidate.points.levels.push_back(keyFrame->keypoints[i].octave);
      candidate.points.angles.push_back(keyFrame->keypoints[i].angle);
      candidate.points.ids.push_back(keyFrame->points[i]);
      candidate.maxDistances.push_back(point->maxDistance);
    }
    out.push_back(std::move(candidate));
  }
  return out;
}

namespace {

/// A frame keypoint matched to point `point` (index into `RelocalizationCandidate::points`).
struct PointMatch final {
  std::uint32_t keypoint = 0;
  std::uint32_t point = 0;
};

/// Pose optimization of `matches`: returns the refined pose and keeps the inlier matches only.
Sophus::SE3d refineMatches(const Frame& frame, const RelocalizationCandidate& candidate, const Sophus::SE3d& tcw,
                           std::vector<PointMatch>& matches, const TrackerParams& params) {
  std::vector<optim::PoseObservation> observations;
  observations.reserve(matches.size());
  for (const PointMatch& match : matches) {
    observations.push_back(poseObservation(frame, match.keypoint, candidate.points.positions[match.point]));
  }
  const optim::PoseResult result = optim::optimizePose(tcw, observations, toPinhole(frame.camera), params.optimizer);
  std::vector<PointMatch> kept;
  for (std::size_t i = 0; i < matches.size(); ++i) {
    if (result.isInlier[i]) {
      kept.push_back(matches[i]);
    }
  }
  matches = std::move(kept);
  return result.tcw;
}

/// Guided search: projects the candidate's points that are not in `matches` with `tcw` and adds the matches whose
/// keypoint is still free. The window radius and the descriptor limit are those of the call.
void addGuidedMatches(const Frame& frame, const RelocalizationCandidate& candidate, const Sophus::SE3d& tcw,
                      float radius, int maxDescriptorDistance, const TrackerParams& params,
                      std::vector<PointMatch>& matches) {
  std::vector<bool> pointTaken(candidate.points.size(), false);
  std::vector<bool> keypointTaken(frame.keypoints.size(), false);
  for (const PointMatch& match : matches) {
    pointTaken[match.point] = true;
    keypointTaken[match.keypoint] = true;
  }
  SearchPoints rest;
  std::vector<std::uint32_t> restIndex;  // `rest` entry -> index in `candidate.points`
  const Eigen::Vector3d center = tcw.inverse().translation();
  for (std::size_t i = 0; i < candidate.points.size(); ++i) {
    if (pointTaken[i]) {
      continue;
    }
    const Eigen::Vector3d& position = candidate.points.positions[i];
    rest.positions.push_back(position);
    rest.descriptors.insert(rest.descriptors.end(),
                            candidate.points.descriptors.begin() + static_cast<long>(i * kDescriptorBytes),
                            candidate.points.descriptors.begin() + static_cast<long>((i + 1) * kDescriptorBytes));
    rest.levels.push_back(predictOctave(candidate.maxDistances[i], (position - center).norm(), frame.scaleFactors));
    rest.angles.push_back(candidate.points.angles[i]);
    restIndex.push_back(static_cast<std::uint32_t>(i));
  }
  if (rest.empty()) {
    return;
  }
  ProjectionMatchParams matcher = params.matcher;
  matcher.radius = radius;
  matcher.maxDescriptorDistance = maxDescriptorDistance;
  for (const ProjectionMatch& match : searchPoints(rest, frame, tcw, matcher)) {
    if (!keypointTaken[match.keypoint]) {
      matches.push_back({.keypoint = match.keypoint, .point = restIndex[match.candidate]});
    }
  }
}

/// Relocalization against one candidate; success if the final pose keeps `minInliers` matches.
bool relocalizeAgainst(const Frame& frame, const Vocabulary::Transformed& frameBow,
                       const RelocalizationCandidate& candidate, const TrackerParams& params, Sophus::SE3d& tcwOut,
                       std::vector<PointMatch>& matchesOut) {
  const RelocalizationParams& reloc = params.relocalizer;

  // 1. Bag-of-words matches between the keyframe's map points and the frame's keypoints.
  const BowMatchSide keyFrameSide{
      .keypoints = candidate.keypoints,
      .descriptors = {candidate.descriptors.ptr<std::uint8_t>(), candidate.keypoints.size() * kDescriptorBytes},
      .features = candidate.features,
      .valid = candidate.hasPoint};
  const BowMatchSide frameSide{
      .keypoints = frame.keypoints,
      .descriptors = {frame.descriptors.ptr<std::uint8_t>(), frame.keypoints.size() * kDescriptorBytes},
      .features = frameBow.features,
      .valid = {}};
  std::vector<PointMatch> matches;
  for (const BowMatch& match : searchByBoW(keyFrameSide, frameSide, reloc.bow)) {
    matches.push_back(
        {.keypoint = match.second, .point = static_cast<std::uint32_t>(candidate.pointOfKeypoint[match.first])});
  }
  if (matches.size() < static_cast<std::size_t>(reloc.minBowMatches)) {
    return false;
  }

  // 2. Pose from 3D-2D matches, robust to the wrong ones.
  std::vector<cv::Point3d> objectPoints;
  std::vector<cv::Point2d> imagePoints;
  for (const PointMatch& match : matches) {
    const Eigen::Vector3d& position = candidate.points.positions[match.point];
    objectPoints.emplace_back(position.x(), position.y(), position.z());
    imagePoints.emplace_back(frame.keypoints[match.keypoint].pt);
  }
  const cv::Matx33d intrinsics(frame.camera.fx, 0.0, frame.camera.cx, 0.0, frame.camera.fy, frame.camera.cy, 0.0, 0.0,
                               1.0);
  cv::Mat rvec;
  cv::Mat tvec;
  std::vector<int> pnpInliers;
  if (!cv::solvePnPRansac(objectPoints, imagePoints, intrinsics, cv::noArray(), rvec, tvec, false,
                          reloc.ransacIterations, reloc.ransacReprojectionError, reloc.ransacConfidence, pnpInliers,
                          cv::SOLVEPNP_AP3P) ||
      pnpInliers.size() < static_cast<std::size_t>(reloc.minPnpInliers)) {
    return false;
  }
  cv::Matx33d rotation;
  cv::Rodrigues(rvec, rotation);
  Eigen::Matrix3d rotationEigen;
  for (int row = 0; row < 3; ++row) {
    for (int col = 0; col < 3; ++col) {
      rotationEigen(row, col) = rotation(row, col);
    }
  }
  Sophus::SE3d tcw(Eigen::Quaterniond(rotationEigen).normalized(),
                   Eigen::Vector3d(tvec.at<double>(0), tvec.at<double>(1), tvec.at<double>(2)));

  // 3. Keep the PnP inliers, refine the pose.
  std::vector<PointMatch> good;
  good.reserve(pnpInliers.size());
  for (const int index : pnpInliers) {
    good.push_back(matches[static_cast<std::size_t>(index)]);
  }
  tcw = refineMatches(frame, candidate, tcw, good, params);
  if (good.size() < static_cast<std::size_t>(reloc.minPnpInliers)) {
    return false;
  }

  // 4. Guided search for more matches (the original does this only while the inliers are below the limit).
  if (good.size() < static_cast<std::size_t>(reloc.minInliers)) {
    addGuidedMatches(frame, candidate, tcw, reloc.guidedRadius, reloc.guidedDescriptorDistance, params, good);
    if (good.size() >= static_cast<std::size_t>(reloc.minInliers)) {
      tcw = refineMatches(frame, candidate, tcw, good, params);
      if (good.size() > static_cast<std::size_t>(reloc.narrowSearchMinInliers) &&
          good.size() < static_cast<std::size_t>(reloc.minInliers)) {
        addGuidedMatches(frame, candidate, tcw, reloc.narrowRadius, reloc.narrowDescriptorDistance, params, good);
        tcw = refineMatches(frame, candidate, tcw, good, params);
      }
    }
  }
  if (good.size() < static_cast<std::size_t>(reloc.minInliers)) {
    return false;
  }
  tcwOut = tcw;
  matchesOut = std::move(good);
  return true;
}

}  // namespace

RelocalizationResult relocalize(const Frame& frame, const Vocabulary::Transformed& frameBow,
                                std::span<const RelocalizationCandidate> candidates, const TrackerParams& params) {
  RelocalizationResult result;
  if (frame.keypoints.empty() || frame.uRight.size() != frame.keypoints.size() || !frame.descriptors.isContinuous()) {
    return result;
  }
  for (const RelocalizationCandidate& candidate : candidates) {
    Sophus::SE3d tcw;
    std::vector<PointMatch> matches;
    if (!relocalizeAgainst(frame, frameBow, candidate, params, tcw, matches)) {
      continue;
    }
    result.attempt.success = true;
    result.attempt.tcw = tcw;
    result.attempt.numMatches = static_cast<int>(matches.size());
    result.attempt.numInliers = static_cast<int>(matches.size());
    for (const PointMatch& match : matches) {
      result.attempt.inliers.push_back({.candidate = match.point, .keypoint = match.keypoint, .distance = 0});
    }
    result.points = candidate.points;
    result.keyFrame = candidate.keyFrame;
    return result;
  }
  return result;
}

KeyFrameId initializeMap(Map& map, const Frame& frame, const Sophus::SE3d& tcw, const TrackerParams& params) {
  const auto withDepth = std::ranges::count_if(frame.depth, [](float depth) { return depth > 0.0F; });
  if (withDepth < params.minInitPoints) {
    return {};
  }

  const KeyFrameId keyFrame = map.addKeyFrame(makeKeyFrame(frame, tcw));
  const Sophus::SE3d twc = tcw.inverse();
  for (std::size_t i = 0; i < frame.keypoints.size(); ++i) {
    const auto pointCam = unprojectKeypoint(frame, i);  // empty: no stereo depth
    if (pointCam) {
      map.addMapPoint(twc * *pointCam, keyFrame, static_cast<std::uint32_t>(i));
    }
  }
  return keyFrame;
}

KeyFrameId insertKeyFrame(Map& map, const Frame& frame, const Sophus::SE3d& tcw, std::span<const MapPointId> points,
                          const TrackerParams& params) {
  const KeyFrameId keyFrame = map.addKeyFrame(makeKeyFrame(frame, tcw));

  // Tracked points: the keyframe observes them (stale IDs fail and are skipped), then their derived data follows.
  std::vector<bool> taken(frame.keypoints.size(), false);
  for (std::size_t i = 0; i < taken.size() && i < points.size(); ++i) {
    if (points[i].valid() && map.addObservation(points[i], keyFrame, static_cast<std::uint32_t>(i))) {
      map.updateMapPoint(points[i]);
      taken[i] = true;
    }
  }
  // New points from the stereo depth of the other keypoints.
  const Sophus::SE3d twc = tcw.inverse();
  for (const std::uint32_t keypointIndex : selectNewPointKeypoints(frame, taken, params.minNewPoints)) {
    const auto pointCam = unprojectKeypoint(frame, keypointIndex);
    if (pointCam) {
      map.addMapPoint(twc * *pointCam, keyFrame, keypointIndex);
    }
  }
  map.updateCovisibility(keyFrame);
  assert(map.invariantViolations().empty());
  return keyFrame;
}

Tracker::Tracker(const TrackerParams& params) : settings(params), loopCloser(params.loopClosingParams) {
  if (settings.threaded && settings.localMapping) {
    if (settings.loopClosing) {
      spdlog::warn("threaded local mapping: loop closing is not supported in this mode and stays off");
      settings.loopClosing = false;
    }
    mapper = std::make_unique<LocalMapper>(sharedMap, settings.localMappingParams, settings.localMappingStep);
  }
}

Tracker::~Tracker() = default;

namespace {

const char* globalBaState(const GlobalBaOutcome& outcome) {
  if (outcome.merged) {
    return "merged";
  }
  return outcome.stopped ? "stopped" : "nothing to do";
}

}  // namespace

void Tracker::finish() const {
  if (mapper) {
    mapper->waitIdle();
  }
  if (loopCloser.globalBaRunning()) {
    spdlog::info("waiting for the global BA thread");
  }
  loopCloser.waitForGlobalBa();  // its merge moves keyframes: the final map is read after it
  if (const auto outcome = loopCloser.lastGlobalBa(); outcome && settings.loopClosingParams.threadedGlobalBa) {
    spdlog::info(
        "global BA thread: {} merges ({}); last: {} keyframes + {} propagated ({} stale), {} points + {} propagated "
        "({} stale), {} map revisions during the BA",
        loopCloser.globalBaMerges(), globalBaState(*outcome), outcome->keyFramesUpdated, outcome->keyFramesPropagated,
        outcome->keyFramesStale, outcome->pointsUpdated, outcome->pointsPropagated, outcome->pointsStale,
        outcome->revisionsBehind);
  }
}

std::uint64_t Tracker::processedKeyFrames() const { return mapper ? mapper->processed() : 0; }

TrackingResult Tracker::track(const Frame& frame) {
  ORB_ZONE("Tracker::track");
  ++frameSerial;
  const TrackingResult result =
      (TrackingState::notInitialized == trackerState) ? initialize(frame) : trackExisting(frame);

  if (spdlog::should_log(spdlog::level::debug)) {
    const auto nStereo = std::ranges::count_if(frame.depth, [](float depth) { return depth > 0.0F; });
    const auto [nKeyFrames, nPoints] =
        sharedMap.read([](const Map& map) { return std::pair{map.keyFrames().size(), map.mapPoints().size()}; });
    const Eigen::Vector3d position = result.tcw.inverse().translation();  // camera center in the world
    spdlog::debug(
        "frame {} t={} keypoints {} stereo {} | state {} matches {} inliers {} kf {} | map {} kfs {} points | pos "
        "{:.4f} {:.4f} {:.4f}",
        frameSerial, frame.timestampNs, frame.keypoints.size(), nStereo, static_cast<int>(result.state),
        result.numMatches, result.numInliers, result.keyFrameInserted, nKeyFrames, nPoints, position.x(), position.y(),
        position.z());
  }
  return result;
}

TrackingResult Tracker::initialize(const Frame& frame) {
  // Starts at the last good pose: identity for the very first frame, the pose where we got lost after a reset.
  TrackingResult result;
  result.tcw = lastTcw;
  auto bow = transformFrame(frame);
  auto [keyFrame, points] = sharedMap.write([&](Map& map) {
    const KeyFrameId keyFrameId = initializeMap(map, frame, lastTcw, settings);
    if (bow) {
      map.setKeyFrameBow(keyFrameId, std::move(bow->bow), std::move(bow->features));
    }
    const KeyFrame* created = map.keyFrame(keyFrameId);
    return std::pair{keyFrameId, created != nullptr ? created->points : std::vector<MapPointId>{}};
  });
  if (keyFrame.valid()) {
    trackerState = TrackingState::ok;
    hasVelocity = false;
    lostFrames = 0;
    referenceKeyFrame = keyFrame;
    lastReference = keyFrame;
    lastTcr = Sophus::SE3d();
    lastKeyFrameFrame = frameSerial;
    lastFrame = frame;
    lastFramePoints = std::move(points);
    result.keyFrameInserted = true;
    result.referenceKeyFrame = keyFrame;
  }
  result.state = trackerState;
  return result;
}

TrackingResult Tracker::trackExisting(const Frame& frame) {
  const bool wasOk = TrackingState::ok == trackerState;

  // The last pose follows its reference keyframe: local mapping may have moved it since the last frame.
  if (lastReference.valid()) {
    lastTcw = sharedMap.read([&](const Map& map) {
      const std::optional<Sophus::SE3d> reference = referencePose(map, lastReference);
      return reference ? lastTcr * *reference : lastTcw;
    });
  }

  // Read: the last frame's points. Compute: motion model, else the wide search around the last pose, else (with a
  // vocabulary) relocalization against the map.
  const SearchPoints lastPoints = sharedMap.read([&](const Map& map) {
    return lastFrameSearchPoints(map, lastFrame, lastTcw, lastFramePoints, settings.minNewPoints);
  });
  TrackAttempt attempt;
  if (wasOk && hasVelocity) {
    attempt = trackWithMotionModel(lastPoints, frame, predictPose(velocity, lastTcw), settings);
  }
  if (!attempt.success) {
    attempt = trackWithLastPose(lastPoints, frame, lastTcw, settings);
  }
  RelocalizationResult relocalization;
  if (!attempt.success && canRelocalize()) {
    relocalization = relocalizeFrame(frame);
    if (relocalization.attempt.success) {
      attempt = std::move(relocalization.attempt);
      referenceKeyFrame = relocalization.keyFrame;
      spdlog::debug("frame {}: relocalized against keyframe {} ({} inliers)", frameSerial, referenceKeyFrame.index,
                    attempt.numInliers);
    }
  }
  const bool relocalized = relocalization.keyFrame.valid() && attempt.success;
  const SearchPoints& attemptPoints = relocalized ? relocalization.points : lastPoints;

  // Read: the local map around the pose found. Compute: match it and optimize again.
  LocalMap localMap;
  LocalMapResult local;
  std::optional<Sophus::SE3d> trackedReferencePose;
  if (attempt.success) {
    std::vector<MapPointId> matched(frame.keypoints.size());
    for (const ProjectionMatch& match : attempt.inliers) {
      matched[match.keypoint] = attemptPoints.ids[match.candidate];
    }
    localMap = sharedMap.read([&](const Map& map) {
      LocalMap built = buildLocalMap(map, frame, attempt.tcw, matched, referenceKeyFrame, settings);
      // The reference pose of the same map state as the pose found: the frame's `tcr` must not mix two states.
      trackedReferencePose = referencePose(map, built.reference.valid() ? built.reference : referenceKeyFrame);
      return built;
    });
    local = trackLocalMap(frame, attempt, attemptPoints, localMap.points, settings);
  }

  if (local.success) {
    if (settings.localMapping) {
      recordSearchCounts(local);  // the found / visible ratio is what map point culling looks at
    }
    // The velocity is only meaningful between two consecutive tracked frames.
    hasVelocity = wasOk;
    if (wasOk) {
      velocity = computeVelocity(local.tcw, lastTcw);
    }
    lastTcw = local.tcw;
    trackerState = TrackingState::ok;
    lostFrames = 0;
    const int numMatches = local.numMatches;
    const int numInliers = local.numInliers;
    loopClosedOnFrame = false;
    const bool inserted = acceptFrame(frame, local.tcw, std::move(local.points), localMap, numInliers);
    // Pose relative to the reference keyframe: a keyframe is its own reference (identity, whatever local mapping or a
    // loop did to its pose since); another frame is placed by the reference pose of the state it was tracked in.
    const Sophus::SE3d relative = anchorToReference(inserted, local.tcw, trackedReferencePose);
    return {.state = TrackingState::ok,
            .tcw = lastTcw,
            .numMatches = numMatches,
            .numInliers = numInliers,
            .keyFrameInserted = inserted,
            .relocalized = relocalized,
            .loopClosed = loopClosedOnFrame,
            .referenceKeyFrame = referenceKeyFrame,
            .tcr = relative};
  }

  return handleLost(frame, attempt, local);
}

Sophus::SE3d Tracker::anchorToReference(bool inserted, const Sophus::SE3d& tcw,
                                        const std::optional<Sophus::SE3d>& trackedReferencePose) {
  Sophus::SE3d relative;
  lastReference = referenceKeyFrame;
  if (inserted) {
    lastKeyFrameFrame = frameSerial;
  } else if (trackedReferencePose) {
    relative = tcw * trackedReferencePose->inverse();
  } else {
    lastReference = {};  // no reference to anchor the pose to
  }
  lastTcr = relative;
  return relative;
}

TrackingResult Tracker::handleLost(const Frame& frame, const TrackAttempt& attempt, const LocalMapResult& local) {
  trackerState = TrackingState::lost;
  hasVelocity = false;
  ++lostFrames;
  // With relocalization the map is worth keeping: it is dropped only while it is tiny (the original's rule).
  const bool keepMap = canRelocalize() && sharedMap.read([](const Map& map) {
    return map.keyFrames().size() > detail::kKeepMapKeyFrames;
  });
  if (lostFrames > settings.maxLostFrames && !keepMap) {
    spdlog::warn("frame {}: lost for {} frames, dropping the map", frameSerial, lostFrames);
    if (mapper) {
      mapper->interruptBa();  // no point in finishing a BA on a map that is dropped
      mapper->waitIdle();     // nothing may work on the map that is dropped
    }
    loopCloser.stopGlobalBa();  // its problem is about the map that is dropped
    sharedMap.write([](Map& map) { map.clear(); });
    loopCloser = LoopClosing(settings.loopClosingParams);  // its keyframe IDs are stale now
    referenceKeyFrame = {};
    lastReference = {};
    lastFramePoints.clear();
    trackerState = TrackingState::notInitialized;
    return initialize(frame);
  }
  const bool reachedLocalMap = attempt.success;
  return {.state = TrackingState::lost,
          .tcw = lastTcw,
          .numMatches = reachedLocalMap ? local.numMatches : attempt.numMatches,
          .numInliers = reachedLocalMap ? local.numInliers : attempt.numInliers,
          .tcr = {}};
}

std::optional<Vocabulary::Transformed> Tracker::transformFrame(const Frame& frame) const {
  if (!settings.vocabulary || frame.keypoints.empty() || !frame.descriptors.isContinuous()) {
    return std::nullopt;
  }
  const std::span<const std::uint8_t> bytes(frame.descriptors.ptr<std::uint8_t>(),
                                            frame.keypoints.size() * kDescriptorBytes);
  return settings.vocabulary->transform(bytes);
}

RelocalizationResult Tracker::relocalizeFrame(const Frame& frame) const {
  const auto bow = transformFrame(frame);
  if (!bow) {
    return {};
  }
  const std::vector<RelocalizationCandidate> candidates = sharedMap.read(
      [&](const Map& map) { return relocalizationCandidates(map, bow->bow, settings.relocalizer.candidates); });
  return relocalize(frame, *bow, candidates, settings);
}

void Tracker::runLocalMapping(KeyFrameId keyFrame) {
  if (mapper) {
    mapper->insertKeyFrame(keyFrame);  // queued; also aborts the BA of the keyframe being processed
  } else if (settings.localMapping) {
    // A global BA merge (loop closing thread) waits until this step has applied its result.
    const auto mappingGuard = loopCloser.holdMapping();
    const LocalMappingStats stats = processKeyFrame(sharedMap, keyFrame, settings.localMappingParams);
    spdlog::debug(
        "local mapping: {} points culled, {} triangulated, {} merged, {} fused observations, BA {} ({} poses, {} "
        "points, "
        "{} observations erased), {} keyframes culled",
        stats.pointsCulled, stats.pointsTriangulated, stats.pointsMerged, stats.observationsFused, stats.baRan,
        stats.baPosesUpdated, stats.baPointsUpdated, stats.baObservationsErased, stats.keyFramesCulled);
  } else if (settings.localBa) {
    LocalMappingParams params = LocalMappingParams::bundleAdjustmentOnly();
    params.ba = settings.localMappingParams.ba;
    processKeyFrame(sharedMap, keyFrame, params);
  }
}

bool Tracker::runLoopClosing(KeyFrameId keyFrame) {
  if (!settings.loopClosing || !settings.localMapping || settings.vocabulary == nullptr) {
    return false;
  }
  const LoopClosingStats stats = loopCloser.processKeyFrame(sharedMap, keyFrame);
  if (stats.candidates > 0) {
    spdlog::debug("loop closing: {} candidates, {} consistent, {} with enough matches, Sim3 inliers {}, matches {}",
                  stats.candidates, stats.consistent, stats.withMatches, stats.sim3Inliers, stats.totalMatches);
  }
  if (!stats.closed) {
    return false;
  }
  const auto [currentSerial, loopSerial] = sharedMap.read([&](const Map& map) {
    const KeyFrame* current = map.keyFrame(keyFrame);
    const KeyFrame* loop = map.keyFrame(stats.loopKeyFrame);
    return std::pair<std::uint64_t, std::uint64_t>{current != nullptr ? current->serial : 0,
                                                   loop != nullptr ? loop->serial : 0};
  });
  spdlog::info(
      "frame {}: loop closed: keyframe {} matches keyframe {} ({} Sim3 inliers, {} matches, camera moved {:.3f} m), {} "
      "points corrected, {} merged, essential graph cost {:.4g} -> {:.4g}, global BA {}",
      frameSerial, currentSerial, loopSerial, stats.sim3Inliers, stats.totalMatches, stats.correctionDistance,
      stats.pointsCorrected, stats.pointsFused, stats.essentialGraphCost0, stats.essentialGraphCost1,
      stats.globalBaRan);
  const auto times = sharedMap.read([&](const Map& map) {
    const KeyFrame* current = map.keyFrame(keyFrame);
    const KeyFrame* loop = map.keyFrame(stats.loopKeyFrame);
    return std::pair<std::int64_t, std::int64_t>{current != nullptr ? current->timestampNs : 0,
                                                 loop != nullptr ? loop->timestampNs : 0};
  });
  const Eigen::Vector3d before = stats.tcwBefore.inverse().translation();
  const Eigen::Vector3d sim3 = stats.tcwSim3.inverse().translation();
  spdlog::debug("loop closing: current t={} loop t={} center before {:.3f} {:.3f} {:.3f} sim3 {:.3f} {:.3f} {:.3f}",
                times.first, times.second, before.x(), before.y(), before.z(), sim3.x(), sim3.y(), sim3.z());
  return true;
}

void Tracker::recordSearchCounts(const LocalMapResult& local) {
  sharedMap.write([&](Map& map) {
    for (const MapPointId point : local.visible) {
      map.addPointSearchCounts(point, 1, 0);
    }
    for (const MapPointId point : local.points) {
      if (point.valid()) {
        map.addPointSearchCounts(point, 0, 1);
      }
    }
  });
}

bool Tracker::acceptFrame(const Frame& frame, const Sophus::SE3d& tcw, std::vector<MapPointId> points,
                          const LocalMap& localMap, int inliers) {
  if (localMap.reference.valid()) {
    referenceKeyFrame = localMap.reference;
  }

  KeyFrameDecisionInput input{.inliers = inliers, .referenceMatches = localMap.referenceMatches};
  countCloseKeypoints(frame, points, input);
  input.framesSinceKeyFrame = static_cast<int>(frameSerial - lastKeyFrameFrame);
  if (mapper) {
    input.mapperIdle = mapper->acceptKeyFrames();
    input.mapperQueue = mapper->queueSize();
  }
  const bool insert = needNewKeyFrame(input, settings.keyFrame);
  if (mapper && !input.mapperIdle) {
    // The original's rule: a keyframe is wanted for a strong reason but local mapping is busy -> abort its BA (the
    // keyframe itself is inserted only if the queue is short, which `needNewKeyFrame` already decided).
    KeyFrameDecisionInput wanted = input;
    wanted.mapperQueue = 0;
    if (needNewKeyFrame(wanted, settings.keyFrame)) {
      mapper->interruptBa();
    }
  }
  if (insert) {
    auto bow = transformFrame(frame);
    auto [keyFrame, keyFramePoints] = sharedMap.write([&](Map& map) {
      const KeyFrameId keyFrameId = insertKeyFrame(map, frame, tcw, points, settings);
      if (bow) {
        map.setKeyFrameBow(keyFrameId, std::move(bow->bow), std::move(bow->features));
      }
      const KeyFrame* created = map.keyFrame(keyFrameId);
      return std::pair{keyFrameId, created != nullptr ? created->points : std::vector<MapPointId>{}};
    });
    referenceKeyFrame = keyFrame;
    points = std::move(keyFramePoints);
    runLocalMapping(keyFrame);  // erased points leave stale IDs in `points`; every reader skips those
    if (runLoopClosing(keyFrame)) {
      // The map moved: the frame is the keyframe, so its pose and points are the keyframe's now. The velocity is a
      // relative motion and stays valid.
      loopClosedOnFrame = true;
      std::tie(lastTcw, points) = sharedMap.read([&](const Map& map) {
        const KeyFrame* created = map.keyFrame(keyFrame);
        return created != nullptr ? std::pair{created->tcw, created->points} : std::pair{lastTcw, points};
      });
    }
  }
  lastFrame = frame;
  lastFramePoints = std::move(points);
  return insert;
}

// NOLINTEND(cppcoreguidelines-pro-bounds-avoid-unchecked-container-access)

}  // namespace orb

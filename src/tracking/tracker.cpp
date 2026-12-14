#include "tracking/tracker.hpp"

#include "tracking/motion_model.hpp"

#include <spdlog/spdlog.h>

#include <algorithm>
#include <cassert>
#include <utility>

namespace orb {
namespace {

optim::PinholeStereo toPinhole(const StereoCamera& camera) {
  return {.fx = camera.fx, .fy = camera.fy, .cx = camera.cx, .cy = camera.cy, .bf = camera.bf};
}

const std::uint8_t* descriptorRow(const Frame& frame, std::size_t keypoint) {
  return frame.descriptors.ptr<std::uint8_t>(static_cast<int>(keypoint));
}

/// Projection search of all map points in `frame` with the pose `tcw` and the given radius.
std::vector<ProjectionMatch> searchMap(const VoMap& map, const Frame& frame, const Sophus::SE3d& tcw, float radius,
                                       const TrackerParams& params) {
  const ProjectionCandidates candidates{.pointsW = map.positions,
                                        .descriptors = map.descriptors,
                                        .levels = map.levels,
                                        .angles = map.angles,
                                        .normals = {}};
  const ProjectionTarget target{.keypoints = frame.keypoints,
                                .descriptors = frame.descriptors,
                                .grid = frame.grid,
                                .uRight = frame.uRight,
                                .scaleFactors = frame.scaleFactors,
                                .camera = frame.camera,
                                .tcw = tcw};
  ProjectionMatchParams matcher = params.matcher;
  matcher.radius = radius;
  return searchByProjection(candidates, target, matcher);
}

}  // namespace

bool initializeFromStereoFrame(VoMap& map, const Frame& frame, const Sophus::SE3d& tcw, std::uint64_t frameSerial,
                               const TrackerParams& params) {
  map = VoMap{};
  const Sophus::SE3d twc = tcw.inverse();
  for (std::size_t i = 0; i < frame.keypoints.size(); ++i) {
    const auto pointCam = unprojectKeypoint(frame, i);  // empty: no stereo depth
    if (!pointCam) continue;
    const cv::KeyPoint& kp = frame.keypoints[i];
    addPoint(map, twc * *pointCam, descriptorRow(frame, i), kp.octave, kp.angle, frameSerial);
  }
  if (map.size() < static_cast<std::size_t>(params.minInitPoints)) {
    map = VoMap{};
    return false;
  }
  return true;
}

TrackAttempt trackFromPose(const VoMap& map, const Frame& frame, const Sophus::SE3d& initialTcw, float radius,
                           const TrackerParams& params) {
  TrackAttempt attempt;
  attempt.tcw = initialTcw;
  if (map.empty() || frame.keypoints.empty()) return attempt;
  // A frame built by `buildFrame` has one stereo entry per keypoint; refuse a malformed one instead of reading outside.
  if (frame.uRight.size() != frame.keypoints.size()) return attempt;

  // 1. Match: the radius is widened once if the first search finds too little (e.g. the motion model was off).
  std::vector<ProjectionMatch> matches = searchMap(map, frame, initialTcw, radius, params);
  if (matches.size() < static_cast<std::size_t>(params.minMatches)) {
    matches = searchMap(map, frame, initialTcw, radius * params.widenFactor, params);
  }
  attempt.numMatches = static_cast<int>(matches.size());
  if (matches.size() < static_cast<std::size_t>(params.minMatches)) return attempt;

  // 2. Refine the pose with the matches. A keypoint with a stereo match gives a 3 DOF observation (uL, v, uR), the
  //    others 2 DOF. A keypoint of a coarse pyramid level is less precise: its weight is 1 / scaleFactor^(2 level).
  std::vector<optim::PoseObservation> observations;
  observations.reserve(matches.size());
  for (const ProjectionMatch& match : matches) {
    const cv::KeyPoint& kp = frame.keypoints[match.keypoint];
    const auto scale = static_cast<double>(frame.scaleFactors[static_cast<std::size_t>(kp.octave)]);
    observations.push_back({.pointW = map.positions[match.candidate],
                            .uv = {static_cast<double>(kp.pt.x), static_cast<double>(kp.pt.y)},
                            .uRight = static_cast<double>(frame.uRight[match.keypoint]),
                            .invSigma2 = 1.0 / (scale * scale)});
  }
  const optim::PoseResult result =
      optim::optimizePose(initialTcw, observations, toPinhole(frame.camera), params.optimizer);

  // 3. Keep the inlier matches only.
  attempt.tcw = result.tcw;
  attempt.numInliers = result.numInliers;
  for (std::size_t i = 0; i < matches.size(); ++i) {
    if (result.isInlier[i]) attempt.inliers.push_back(matches[i]);
  }
  attempt.success = result.numInliers >= params.minInliers;
  return attempt;
}

TrackAttempt trackWithMotionModel(const VoMap& map, const Frame& frame, const Sophus::SE3d& predictedTcw,
                                  const TrackerParams& params) {
  return trackFromPose(map, frame, predictedTcw, params.searchRadius, params);
}

TrackAttempt trackWithLastPose(const VoMap& map, const Frame& frame, const Sophus::SE3d& lastTcw,
                               const TrackerParams& params) {
  return trackFromPose(map, frame, lastTcw, params.searchRadius * params.fallbackFactor, params);
}

std::size_t addNewPoints(VoMap& map, const Frame& frame, const Sophus::SE3d& tcw, const std::vector<bool>& taken,
                         std::uint64_t frameSerial, int minNewPoints) {
  assert(taken.size() == frame.keypoints.size());

  // Candidates: free keypoints with a stereo depth, nearest first (ties by keypoint index: deterministic).
  std::vector<std::uint32_t> order;
  for (std::size_t i = 0; i < frame.keypoints.size(); ++i) {
    if (!taken[i] && frame.depth[i] > 0.0F) order.push_back(static_cast<std::uint32_t>(i));
  }
  std::ranges::sort(order, [&](std::uint32_t a, std::uint32_t b) {
    return frame.depth[a] != frame.depth[b] ? frame.depth[a] < frame.depth[b] : a < b;
  });

  const Sophus::SE3d twc = tcw.inverse();
  std::size_t added = 0;
  for (const std::uint32_t i : order) {
    if (static_cast<double>(frame.depth[i]) > frame.thDepth && std::cmp_greater_equal(added, minNewPoints)) break;
    const auto pointCam = unprojectKeypoint(frame, i);
    if (!pointCam) continue;  // cannot happen (depth > 0 was checked), but keeps the access checked
    const cv::KeyPoint& kp = frame.keypoints[i];
    addPoint(map, twc * *pointCam, descriptorRow(frame, i), kp.octave, kp.angle, frameSerial);
    ++added;
  }
  return added;
}

TrackingResult Tracker::track(const Frame& frame) {
  ++frameSerial;
  const TrackingResult result =
      trackerState == TrackingState::notInitialized ? initialize(frame) : trackExisting(frame);

  const auto nStereo = std::ranges::count_if(frame.depth, [](float d) { return d > 0.0F; });
  const Eigen::Vector3d position = result.tcw.inverse().translation();  // camera center in the world
  spdlog::debug(
      "frame {} t={} keypoints {} stereo {} | state {} matches {} inliers {} map {} | pos {:.4f} {:.4f} {:.4f}",
      frameSerial, frame.timestampNs, frame.keypoints.size(), nStereo, static_cast<int>(result.state),
      result.numMatches, result.numInliers, voMap.size(), position.x(), position.y(), position.z());
  return result;
}

TrackingResult Tracker::initialize(const Frame& frame) {
  // Starts at the last good pose: identity for the very first frame, the pose where we got lost after a reset.
  TrackingResult result;
  result.tcw = lastTcw;
  if (initializeFromStereoFrame(voMap, frame, lastTcw, frameSerial, settings)) {
    trackerState = TrackingState::ok;
    hasVelocity = false;
    lostFrames = 0;
  }
  result.state = trackerState;
  return result;
}

TrackingResult Tracker::trackExisting(const Frame& frame) {
  const bool wasOk = trackerState == TrackingState::ok;

  TrackAttempt attempt;
  if (wasOk && hasVelocity) {
    attempt = trackWithMotionModel(voMap, frame, predictPose(velocity, lastTcw), settings);
  }
  if (!attempt.success) {
    attempt = trackWithLastPose(voMap, frame, lastTcw, settings);
  }

  if (attempt.success) {
    // The velocity is only meaningful between two consecutive tracked frames.
    hasVelocity = wasOk;
    if (wasOk) velocity = computeVelocity(attempt.tcw, lastTcw);
    lastTcw = attempt.tcw;
    trackerState = TrackingState::ok;
    lostFrames = 0;
    applyAttempt(frame, attempt);
    return {
        .state = TrackingState::ok, .tcw = lastTcw, .numMatches = attempt.numMatches, .numInliers = attempt.numInliers};
  }

  trackerState = TrackingState::lost;
  hasVelocity = false;
  ++lostFrames;
  if (lostFrames > settings.maxLostFrames) {
    spdlog::warn("frame {}: lost for {} frames, dropping the map", frameSerial, lostFrames);
    voMap = VoMap{};
    trackerState = TrackingState::notInitialized;
    return initialize(frame);
  }
  return {
      .state = TrackingState::lost, .tcw = lastTcw, .numMatches = attempt.numMatches, .numInliers = attempt.numInliers};
}

void Tracker::applyAttempt(const Frame& frame, const TrackAttempt& attempt) {
  // Matched points: the newest observation becomes the point's descriptor, level and angle.
  std::vector<bool> taken(frame.keypoints.size(), false);
  for (const ProjectionMatch& match : attempt.inliers) {
    const cv::KeyPoint& kp = frame.keypoints[match.keypoint];
    refreshPoint(voMap, match.candidate, descriptorRow(frame, match.keypoint), kp.octave, kp.angle, frameSerial);
    taken[match.keypoint] = true;
  }
  addNewPoints(voMap, frame, attempt.tcw, taken, frameSerial, settings.minNewPoints);
  if (frameSerial > settings.maxUnseenFrames) {
    removeUnobservedBefore(voMap, frameSerial - settings.maxUnseenFrames);
  }
}

}  // namespace orb

#pragma once

#include "features/projection_matching.hpp"
#include "map/frame.hpp"
#include "optim/pose_optimizer.hpp"
#include "tracking/vo_map.hpp"

#include <sophus/se3.hpp>

#include <cstddef>
#include <cstdint>
#include <vector>

namespace orb {

/// Settings of the visual odometry tracker. Defaults follow the original ORB-SLAM2 where it has a counterpart.
struct TrackerParams final {
  /// Search radius [px, level 0] of the motion model search (`th` = 7 in the original). It is scaled by the pyramid
  /// level of each point.
  float searchRadius = 7.0F;
  /// If the first search finds fewer than `minMatches` matches, it is repeated with `searchRadius * widenFactor`.
  int minMatches = 20;
  float widenFactor = 2.0F;
  /// Fallback when the motion model fails (no velocity yet, or too few matches): search around the last pose with
  /// `searchRadius * fallbackFactor`. Stands in for the original's bag-of-words reference frame tracking (Phase 5/8).
  float fallbackFactor = 4.0F;
  int minInliers = 10;  ///< Pose accepted if at least this many matches survive the optimization.
  /// Map initialization needs at least this many keypoints with valid depth. (The original wants 500 keypoints; the
  /// stereo matches are fewer on a poor frame, 50 is enough to start and a robust lower bound for tests.)
  int minInitPoints = 50;
  /// After each tracked frame, new points are created from unmatched keypoints with a stereo depth, nearest first:
  /// at least this many, and all the close ones (depth < `Frame::thDepth`) (as in the original's temporary points).
  int minNewPoints = 100;
  /// Points that were not observed for more than this many frames are removed from the map.
  std::uint64_t maxUnseenFrames = 2;
  /// After this many frames in a row without a pose the map is dropped and the tracker initializes again, at the last
  /// good pose, from the next frame with enough depth.
  int maxLostFrames = 10;

  /// Projection matcher settings: the original's last-frame search (`ORBmatcher(0.9, true)`: orientation check on,
  /// no ratio test). `matcher.radius` is overwritten by the search radii above.
  ProjectionMatchParams matcher{.checkOrientation = true};
  /// Motion-only BA: 4 rounds (Huber in the first 3), chi-square 7.815 / 5.991.
  optim::PoseOptimizerParams optimizer{};
};

/// State machine of the tracker: NotInitialized -> Ok <-> Lost (-> NotInitialized after `maxLostFrames`).
enum class TrackingState : std::uint8_t { notInitialized, ok, lost };

/// Result of tracking one frame. `tcw` is the world -> camera pose of the frame; when the state is not `Ok` it is the
/// last good pose (identity before the first one). `numMatches` / `numInliers` count the map points found in this
/// frame by the projection search and kept by the pose optimization (0 when the frame only initialized the map).
struct TrackingResult final {
  TrackingState state = TrackingState::notInitialized;
  Sophus::SE3d tcw;
  int numMatches = 0;
  int numInliers = 0;
};

/// Outcome of one pose estimation attempt against the map (`trackWithMotionModel`, `trackWithLastPose`).
struct TrackAttempt final {
  bool success = false;  ///< Enough matches and inliers.
  Sophus::SE3d tcw;      ///< Optimized pose (the initial pose if the attempt failed before the optimization).
  int numMatches = 0;    ///< Projection matches (after the optional widening).
  int numInliers = 0;    ///< Matches the optimizer kept.
  std::vector<ProjectionMatch> inliers;  ///< Those matches: `candidate` = map point index, `keypoint` = frame keypoint.
};

/// Empties `map` and fills it with one point per keypoint of `frame` that has a stereo depth, placed with the pose
/// `tcw` (world -> camera). Returns false (and leaves the map empty) if there are fewer than `params.minInitPoints`.
/// `frameSerial` is stored as the point's last observation.
bool initializeFromStereoFrame(VoMap& map, const Frame& frame, const Sophus::SE3d& tcw, std::uint64_t frameSerial,
                               const TrackerParams& params = {});

/// Pose estimation by projection: the map points are projected with `initialTcw` and matched in a window of radius
/// `radius` (repeated once with `widenFactor * radius` if there are fewer than `params.minMatches`), then the pose is
/// refined by the motion-only optimizer. Pure function: the map is not changed.
[[nodiscard]] TrackAttempt trackFromPose(const VoMap& map, const Frame& frame, const Sophus::SE3d& initialTcw,
                                         float radius, const TrackerParams& params = {});

/// Tracking with the motion model: `predictedTcw` (from `predictPose`) is the initial pose, radius `searchRadius`.
[[nodiscard]] TrackAttempt trackWithMotionModel(const VoMap& map, const Frame& frame, const Sophus::SE3d& predictedTcw,
                                                const TrackerParams& params = {});

/// Fallback tracking: the last pose is the initial pose and the search window is `fallbackFactor` times wider.
[[nodiscard]] TrackAttempt trackWithLastPose(const VoMap& map, const Frame& frame, const Sophus::SE3d& lastTcw,
                                             const TrackerParams& params = {});

/// Adds points for the keypoints of `frame` that have a stereo depth and are not `taken` (one flag per keypoint:
/// already matched to a map point). Nearest first; stops after `minNewPoints` points as soon as the depth exceeds
/// `frame.thDepth` (far points have a noisy depth and are only worth keeping when the scene has few close ones). The
/// positions use the pose `tcw`. Returns the number of added points.
std::size_t addNewPoints(VoMap& map, const Frame& frame, const Sophus::SE3d& tcw, const std::vector<bool>& taken,
                         std::uint64_t frameSerial, int minNewPoints);

/// Stereo visual odometry front end: tracks frame by frame against a small map of the recent frames. No keyframes, no
/// mapping and no loop closing yet, so it drifts. Deterministic: the same frames give the same poses.
///
/// Per frame (state Ok): predict the pose with the constant-velocity model, search the map points by projection, refine
/// the pose with the optimizer; if that fails, retry around the last pose with a wider window. On success the matched
/// points are refreshed, new points are created from the stereo depth of the unmatched keypoints, and old points
/// are dropped. If both attempts fail the state becomes Lost; it tries the wide search around the last good pose every
/// frame and re-initializes after `maxLostFrames` failures.
class Tracker final {
 public:
  explicit Tracker(const TrackerParams& params = {}) : settings(params) {}

  /// Tracks one frame. The frames must come in time order. `frame.tcw` is ignored.
  TrackingResult track(const Frame& frame);

  [[nodiscard]] TrackingState state() const { return trackerState; }
  [[nodiscard]] const VoMap& map() const { return voMap; }

 private:
  TrackingResult initialize(const Frame& frame);
  TrackingResult trackExisting(const Frame& frame);
  /// Updates the map after a successful attempt.
  void applyAttempt(const Frame& frame, const TrackAttempt& attempt);

  TrackerParams settings;
  TrackingState trackerState = TrackingState::notInitialized;
  VoMap voMap;
  std::uint64_t frameSerial = 0;  ///< Serial of the frame being tracked (1 for the first).
  Sophus::SE3d lastTcw;           ///< Last good pose.
  Sophus::SE3d velocity;          ///< Valid only when `hasVelocity`.
  bool hasVelocity = false;
  int lostFrames = 0;
};

}  // namespace orb

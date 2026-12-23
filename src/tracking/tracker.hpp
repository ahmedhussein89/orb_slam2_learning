/// @file
/// Stereo tracking front end: pose estimation by projection, local map tracking, keyframe decision and the `Tracker`
/// that drives them over a `SharedMap`. The free functions are split by map access: read side (copy data out), pure
/// compute, and apply side (change the map), so the `Tracker` can follow read -> compute -> apply.
#pragma once

#include "bow/vocabulary.hpp"
#include "features/bow_matching.hpp"
#include "features/projection_matching.hpp"
#include "loop/loop_closing.hpp"
#include "map/frame.hpp"
#include "map/map.hpp"
#include "mapping/local_mapper.hpp"
#include "mapping/local_mapping.hpp"
#include "optim/pose_optimizer.hpp"

#include <sophus/se3.hpp>

#include <Eigen/Core>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <optional>
#include <span>
#include <vector>

namespace orb {

namespace detail {
// Defaults of `KeyFrameDecisionParams` and `TrackerParams`.
inline constexpr int kMaxTrackedClose = 100;
inline constexpr int kMinNonTrackedClose = 70;
inline constexpr double kReferenceRatio = 0.75;
inline constexpr int kKeyFrameMinInliers = 15;
inline constexpr std::size_t kMaxQueuedKeyFrames = 3;
inline constexpr double kBusyReferenceRatio = 0.25;
inline constexpr int kMaxFramesBetweenKeyFrames = 20;
inline constexpr float kSearchRadius = 7.0F;
inline constexpr int kMinMatches = 20;
inline constexpr float kWidenFactor = 2.0F;
inline constexpr float kFallbackFactor = 4.0F;
inline constexpr int kMinInliers = 10;
inline constexpr int kMinInitPoints = 50;
inline constexpr int kMinNewPoints = 100;
inline constexpr int kMaxLostFrames = 10;
inline constexpr int kMaxLocalKeyFrames = 80;
inline constexpr int kCovisibleNeighbors = 10;
inline constexpr float kLocalMapRadius = 4.0F;
inline constexpr float kLocalMapNnRatio = 0.8F;
inline constexpr int kMinLocalMapInliers = 30;
inline constexpr int kMinBowMatches = 15;
inline constexpr int kRansacIterations = 300;
inline constexpr float kRansacReprojectionError = 4.0F;
inline constexpr double kRansacConfidence = 0.99;
inline constexpr int kMinPnpInliers = 10;
inline constexpr int kRelocalizationMinInliers = 50;
inline constexpr float kGuidedRadius = 10.0F;
inline constexpr int kGuidedDescriptorDistance = 100;
inline constexpr int kNarrowSearchMinInliers = 30;
inline constexpr float kNarrowRadius = 3.0F;
inline constexpr int kNarrowDescriptorDistance = 64;
inline constexpr float kRelocalizationNnRatio = 0.75F;
inline constexpr std::size_t kKeepMapKeyFrames = 5;
}  // namespace detail

/// Stereo keyframe decision (the original's `NeedNewKeyFrame` for stereo, single-thread: local mapping is always idle,
/// so only the "enough reason" conditions remain).
struct KeyFrameDecisionParams final {
  int maxTrackedClose = detail::kMaxTrackedClose;  ///< "Few close points tracked": fewer than this many ...
  int minNonTrackedClose =
      detail::kMinNonTrackedClose;  ///< ... and more than this many close points could become new map points.
  double referenceRatio =
      detail::kReferenceRatio;  ///< Or: fewer inliers than this fraction of the reference keyframe's points.
  int minInliers =
      detail::kKeyFrameMinInliers;  ///< Never with this many inliers or fewer (the pose is too weak to anchor points).
  /// With a local mapping thread that is still busy: a keyframe is inserted anyway while fewer than this many wait in
  /// its queue (the original's "stereo: queue < 3") ...
  std::size_t maxQueuedKeyFrames = detail::kMaxQueuedKeyFrames;
  /// ... and only for a strong reason (the original's `c1a || c1c`): fewer inliers than this fraction of the
  /// reference keyframe's points, or the close-point condition, or `maxFramesSinceKeyFrame` frames since the last
  /// keyframe. An idle local mapper needs none of these.
  double busyReferenceRatio = detail::kBusyReferenceRatio;
  int maxFramesSinceKeyFrame =
      detail::kMaxFramesBetweenKeyFrames;  ///< The original's `mMaxFrames` (= fps, 20 on EuRoC).
};

/// Counts of the tracked frame that drive the keyframe decision. "Close" = stereo depth in (0, thDepth).
struct KeyFrameDecisionInput final {
  int trackedClose = 0;      ///< Close keypoints matched to a map point (inliers).
  int nonTrackedClose = 0;   ///< Close keypoints without a map point.
  int inliers = 0;           ///< Map point inliers of the local map tracking.
  int referenceMatches = 0;  ///< Points of the reference keyframe with weighted observations >= 3 (2 while <= 2 KFs).
  bool mapperIdle =
      true;  ///< Local mapping accepts keyframes (`LocalMapper::acceptKeyFrames`); always in single thread.
  std::size_t mapperQueue = 0;  ///< Keyframes waiting for the local mapping thread.
  int framesSinceKeyFrame = 0;  ///< Frames since the last keyframe (only used while the mapper is busy).
};

/// True if the frame should become a keyframe:
/// (inliers < referenceRatio * referenceMatches  OR  (trackedClose < maxTrackedClose AND nonTrackedClose >
/// minNonTrackedClose))  AND  inliers > minInliers  AND  (mapperIdle OR (mapperQueue < maxQueuedKeyFrames AND (inliers
/// < busyReferenceRatio * referenceMatches OR the close-point condition OR framesSinceKeyFrame >=
/// maxFramesSinceKeyFrame))). Pure function.
/// @param input Counts of the tracked frame.
/// @param params Thresholds.
[[nodiscard]] bool needNewKeyFrame(const KeyFrameDecisionInput& input, const KeyFrameDecisionParams& params = {});

/// Relocalization settings (the original's `Relocalization`). Defaults are the original ORB-SLAM2 values where it has a
/// counterpart.
struct RelocalizationParams final {
  CandidateParams candidates{};  ///< Keyframe database query.
  /// Bag-of-words match of a candidate keyframe against the frame (keyframe keypoints that have a map point only).
  BowMatchParams bow{.nnRatio = detail::kRelocalizationNnRatio};
  int minBowMatches = detail::kMinBowMatches;  ///< A candidate with fewer matches is dropped.
  /// `cv::solvePnPRansac` (AP3P minimal sets). OpenCV draws its random samples from a fixed-seed generator, so the
  /// result is deterministic.
  int ransacIterations = detail::kRansacIterations;
  float ransacReprojectionError = detail::kRansacReprojectionError;  ///< Inlier threshold [px].
  double ransacConfidence = detail::kRansacConfidence;
  int minPnpInliers = detail::kMinPnpInliers;  ///< Fewer RANSAC inliers: next candidate.
  /// The frame is relocalized when the pose optimization (after the guided searches) keeps at least this many points.
  int minInliers = detail::kRelocalizationMinInliers;
  /// First guided search of the keyframe's other map points: radius [px] and descriptor limit.
  float guidedRadius = detail::kGuidedRadius;
  int guidedDescriptorDistance = detail::kGuidedDescriptorDistance;
  /// If 30 .. `minInliers` points survive, a second, tighter search (original: radius 3, distance 64).
  int narrowSearchMinInliers = detail::kNarrowSearchMinInliers;
  float narrowRadius = detail::kNarrowRadius;
  int narrowDescriptorDistance = detail::kNarrowDescriptorDistance;
};

/// Settings of the tracker. Defaults follow the original ORB-SLAM2 where it has a counterpart.
struct TrackerParams final {
  /// Search radius [px, level 0] of the motion model search (`th` = 7 in the original). It is scaled by the pyramid
  /// level of each point.
  float searchRadius = detail::kSearchRadius;
  /// If the first search finds fewer than `minMatches` matches, it is repeated with `searchRadius * widenFactor`.
  int minMatches = detail::kMinMatches;
  float widenFactor = detail::kWidenFactor;  ///< Radius multiplier of the repeated search.
  /// Fallback when the motion model fails (no velocity yet, or too few matches): search around the last pose with
  /// `searchRadius * fallbackFactor`. Stands in for the original's bag-of-words reference frame tracking (Phase 5/8).
  float fallbackFactor = detail::kFallbackFactor;
  int minInliers =
      detail::kMinInliers;  ///< Motion model / fallback pose accepted if at least this many matches survive.
  /// Map initialization needs at least this many keypoints with valid depth. (The original wants 500 keypoints; the
  /// stereo matches are fewer on a poor frame, 50 is enough to start and a robust lower bound for tests.)
  int minInitPoints = detail::kMinInitPoints;
  /// New points from stereo depth (temporary points of the last frame, new map points of a keyframe): free keypoints
  /// with a depth, nearest first: at least this many, and all the close ones (depth < `Frame::thDepth`).
  int minNewPoints = detail::kMinNewPoints;
  /// After this many frames in a row without a pose the map is dropped and the tracker initializes again, at the last
  /// good pose, from the next frame with enough depth.
  int maxLostFrames = detail::kMaxLostFrames;

  /// Local map: at most this many keyframes; each keyframe that shares points with the frame adds its strongest
  /// covisible neighbor among its best `covisibleNeighbors`.
  int maxLocalKeyFrames = detail::kMaxLocalKeyFrames;
  int covisibleNeighbors = detail::kCovisibleNeighbors;  ///< How many best covisible neighbors are considered.
  /// Local map search radius [px, level 0] (original: th = 1 times 4, the radius for points not seen head-on).
  float localMapRadius = detail::kLocalMapRadius;
  float localMapNnRatio = detail::kLocalMapNnRatio;  ///< Ratio test of the local map search (original: 0.8).
  int minLocalMapInliers =
      detail::kMinLocalMapInliers;  ///< Frame tracked if at least this many map points are inliers after the local map.

  KeyFrameDecisionParams keyFrame{};  ///< Keyframe decision thresholds.

  /// Bag-of-words vocabulary. If set, every keyframe gets its bag of words and is indexed in the map's keyframe
  /// database, and a frame that cannot be tracked is relocalized against the map (`relocalization`). Null (default):
  /// no bag of words, no relocalization, the tracker behaves exactly as before.
  std::shared_ptr<const Vocabulary> vocabulary;
  bool relocalization = true;  ///< Relocalize when tracking fails (needs `vocabulary`).
  RelocalizationParams relocalizer{};

  /// Close loops after each keyframe (single thread, after local mapping). Needs `localMapping` and `vocabulary`;
  /// without either it does nothing. Off by default: the tracker then behaves exactly as before.
  bool loopClosing = false;
  LoopClosingParams loopClosingParams{};

  /// Projection matcher settings: the original's last-frame search (`ORBmatcher(0.9, true)`: orientation check on,
  /// no ratio test). `matcher.radius` is overwritten by the search radii above.
  ProjectionMatchParams matcher{.checkOrientation = true};
  /// Motion-only BA: 4 rounds (Huber in the first 3), chi-square 7.815 / 5.991.
  optim::PoseOptimizerParams optimizer{};

  /// Single-thread local mapping: after each keyframe insertion run `processKeyFrame` on it (read -> compute -> apply
  /// for each stage, stage switches and settings in `localMappingParams`) and record the visible / found counters of
  /// the local map points that the culling rule needs. Off by default: the baseline run stays unchanged.
  bool localMapping = false;
  /// Only local BA after each keyframe insertion (`LocalMappingParams::bundleAdjustmentOnly`, no counters). Ignored if
  /// `localMapping` is on.
  bool localBa = false;
  LocalMappingParams localMappingParams{};  ///< Used if `localMapping`; `localBa` uses its BA and keeps the rest off.
  /// Run local mapping on its own thread (`LocalMapper`; needs `localMapping`). The tracker queues each new keyframe
  /// and goes on; it asks `acceptKeyFrames` before inserting the next one and aborts the running BA when it wants one.
  /// Loop closing is ignored in this mode (it needs the map at rest; Phase 9). Off by default: single thread, same
  /// output every run. Call `Tracker::finish` after the last frame to wait for the queue.
  bool threaded = false;
  /// What the local mapping thread runs for each keyframe; empty = `processKeyFrame`. Tests pass a slow or recording
  /// step here.
  LocalMappingStep localMappingStep;
};

/// State machine of the tracker: notInitialized -> ok <-> lost (-> notInitialized after `maxLostFrames`).
enum class TrackingState : std::uint8_t { notInitialized, ok, lost };

/// Result of tracking one frame. `tcw` is the world -> camera pose of the frame; when the state is not `Ok` it is the
/// last good pose (identity before the first one). `numMatches` / `numInliers` count the matches of the last pose
/// optimization and the map point inliers among them (0 when the frame only initialized the map).
struct TrackingResult final {
  TrackingState state = TrackingState::notInitialized;  ///< State after this frame.
  Sophus::SE3d tcw;                                     ///< World -> camera.
  int numMatches = 0;                                   ///< Matches of the last pose optimization.
  int numInliers = 0;                                   ///< Map point inliers among them.
  bool keyFrameInserted = false;  ///< The frame became a keyframe (also the first keyframe of an initialization).
  bool relocalized = false;       ///< The pose of this frame comes from relocalization (the state is `ok` again).
  bool loopClosed = false;        ///< A loop was closed on this frame's keyframe (`tcw` is the corrected pose).
  /// Reference keyframe of this frame and the pose of the frame relative to it (`tcw = tcr * reference.tcw`). A later
  /// correction of the keyframe (local BA, loop closing) moves the frame with it: the final trajectory is made from
  /// these. Invalid / identity if the frame was not tracked.
  KeyFrameId referenceKeyFrame{};
  Sophus::SE3d tcr;
};

/// 3D points to search in a frame, as plain parallel arrays (entry `i` of every non-empty array is point `i`), plus
/// the map point each one came from. An invalid ID marks a temporary point (made from the last frame's stereo depth,
/// not in the map). Copied out of the map under the read lock; the search itself needs no lock.
struct SearchPoints final {
  std::vector<Eigen::Vector3d> positions;  ///< World frame.
  std::vector<std::uint8_t> descriptors;   ///< `kDescriptorBytes` per point.
  std::vector<int> levels;                 ///< Expected pyramid level.
  std::vector<float> angles;               ///< Optional: keypoint angle of the observation (orientation check).
  /// Optional (view angle check): unit direction from the point towards the cameras that saw it, the matcher's
  /// convention (`ProjectionCandidates::normals`); it is the negated `MapPoint::normal`.
  std::vector<Eigen::Vector3d> normals;
  std::vector<MapPointId> ids;  ///< Source map point per entry; invalid = temporary point.

  /// Number of points.
  [[nodiscard]] std::size_t size() const { return positions.size(); }
  /// True if there are no points.
  [[nodiscard]] bool empty() const { return positions.empty(); }
};

/// Outcome of one pose estimation attempt (`trackWithMotionModel`, `trackWithLastPose`).
struct TrackAttempt final {
  bool success = false;  ///< Enough matches and inliers.
  Sophus::SE3d tcw;      ///< Optimized pose (the initial pose if the attempt failed before the optimization).
  int numMatches = 0;    ///< Projection matches (after the optional widening).
  int numInliers = 0;    ///< Matches the optimizer kept.
  std::vector<ProjectionMatch> inliers;  ///< Those matches: `candidate` = index into the `SearchPoints`.
};

/// Pose estimation by projection: the points are projected with `initialTcw` and matched in a window of radius
/// `radius` (repeated once with `widenFactor * radius` if there are fewer than `params.minMatches`), then the pose is
/// refined by the motion-only optimizer. Pure function.
/// @param points Points to search (world frame).
/// @param frame Frame to match against (`frame.tcw` is not used).
/// @param initialTcw Initial pose, world -> camera.
/// @param radius Search radius [px, level 0], scaled per point by its pyramid level.
/// @param params Matcher and optimizer settings.
[[nodiscard]] TrackAttempt trackFromPose(const SearchPoints& points, const Frame& frame, const Sophus::SE3d& initialTcw,
                                         float radius, const TrackerParams& params = {});

/// Tracking with the motion model: `predictedTcw` (from `predictPose`) is the initial pose, radius `searchRadius`.
/// @see trackFromPose
[[nodiscard]] TrackAttempt trackWithMotionModel(const SearchPoints& points, const Frame& frame,
                                                const Sophus::SE3d& predictedTcw, const TrackerParams& params = {});

/// Fallback tracking: the last pose is the initial pose and the search window is `fallbackFactor` times wider.
/// @see trackFromPose
[[nodiscard]] TrackAttempt trackWithLastPose(const SearchPoints& points, const Frame& frame,
                                             const Sophus::SE3d& lastTcw, const TrackerParams& params = {});

/// Keypoints of `frame` that should get a new point from their stereo depth: not `taken` (one flag per keypoint),
/// with a depth, nearest first (ties by index); all those closer than `frame.thDepth`, and far ones only until
/// `minNewPoints` are selected. Pure function.
/// @param frame Frame with stereo depth.
/// @param taken One flag per keypoint: true = already has a point.
/// @param minNewPoints Minimum number to select (fewer if the frame has fewer candidates).
/// @return Keypoint indices, nearest first.
[[nodiscard]] std::vector<std::uint32_t> selectNewPointKeypoints(const Frame& frame, const std::vector<bool>& taken,
                                                                 int minNewPoints);

/// Points to search with the motion model: the map points seen in the last frame (`lastPoints`, one ID per keypoint;
/// level and angle of the last frame's keypoint, the point's descriptor), then temporary points from the stereo depth
/// of the last frame's other keypoints (`selectNewPointKeypoints`), placed with `lastTcw`.
/// Read side: call it under `SharedMap::read`.
/// @param map Map to read the map points from.
/// @param lastFrame Last tracked frame.
/// @param lastTcw Its pose, world -> camera.
/// @param lastPoints Its map points, one ID per keypoint (invalid or stale = none).
/// @param minNewPoints Passed to `selectNewPointKeypoints`.
[[nodiscard]] SearchPoints lastFrameSearchPoints(const Map& map, const Frame& lastFrame, const Sophus::SE3d& lastTcw,
                                                 std::span<const MapPointId> lastPoints, int minNewPoints);

/// The local map of a frame: keyframes K1 (they observe a map point matched in the frame) and K2 (the strongest
/// covisible neighbor of each K1 keyframe), the reference keyframe (the K1 keyframe with the most shared points), and
/// their map points that are not matched yet and could be seen from `tcw` (in front of the camera, distance in the
/// point's range with a 20 % margin), with the predicted pyramid level and the normal.
struct LocalMap final {
  std::vector<KeyFrameId> keyFrames;  ///< K1 (by serial), then K2.
  KeyFrameId reference;               ///< Reference keyframe (invalid if none was found).
  int referenceMatches = 0;  ///< Points of the reference keyframe with enough observations (for `needNewKeyFrame`).
  SearchPoints points;       ///< Not yet matched points to search; `normals` use the matcher's convention.
};

/// Builds the local map (read side, call it under `SharedMap::read`). `framePoints` are the map points matched in the
/// frame so far, one ID per keypoint; if none of them is in the map, `fallbackReference` alone is K1.
/// @param tcw Pose of the frame, world -> camera.
/// @param fallbackReference Keyframe used as K1 when no matched point is in the map.
[[nodiscard]] LocalMap buildLocalMap(const Map& map, const Frame& frame, const Sophus::SE3d& tcw,
                                     std::span<const MapPointId> framePoints, KeyFrameId fallbackReference,
                                     const TrackerParams& params = {});

/// Result of the local map tracking.
struct LocalMapResult final {
  bool success = false;            ///< At least `minLocalMapInliers` map point inliers.
  Sophus::SE3d tcw;                ///< Optimized pose, world -> camera.
  int numMatches = 0;              ///< Matches in the final optimization (map points + temporary points).
  int numInliers = 0;              ///< Map point inliers.
  std::vector<MapPointId> points;  ///< Per keypoint: the inlier map point; invalid = none (temporary points dropped).
  /// Map points that were in view of the frame (matched inliers or not): the local points that project inside the image
  /// and are seen from within acos(`minViewCos`) of their normal, plus every map point of the pose attempt. `points`
  /// are the ones among them that were found. Feeds `Map::addPointSearchCounts` (the original's visible / found).
  std::vector<MapPointId> visible;
};

/// Local map tracking (compute side): matches `localPoints` around `attempt.tcw` (keypoints already matched to a map
/// point stay; a match to a temporary point is replaced), then optimizes the pose with all matches (`attempt.inliers`
/// index `attemptPoints`). Pure function.
/// @param frame Frame being tracked.
/// @param attempt Result of the previous pose estimation (its pose is the starting point).
/// @param attemptPoints Points that `attempt.inliers` refer to.
/// @param localPoints Points of the local map (`LocalMap::points`).
[[nodiscard]] LocalMapResult trackLocalMap(const Frame& frame, const TrackAttempt& attempt,
                                           const SearchPoints& attemptPoints, const SearchPoints& localPoints,
                                           const TrackerParams& params = {});

/// What relocalization needs of one candidate keyframe, copied out of the map under the read lock.
struct RelocalizationCandidate final {
  KeyFrameId keyFrame;
  std::vector<cv::KeyPoint> keypoints;
  cv::Mat descriptors;                        ///< Own copy, one 32-byte row per keypoint.
  FeatureVector features;                     ///< Direct index of the keyframe (`KeyFrame::bowFeatures`).
  std::vector<std::uint8_t> hasPoint;         ///< Per keypoint: 1 if it has a live map point.
  std::vector<std::int32_t> pointOfKeypoint;  ///< Per keypoint: index into `points`, -1 = none.
  SearchPoints points;               ///< The map points of the keyframe; `levels` / `angles` are the keypoint's.
  std::vector<double> maxDistances;  ///< Per point: `MapPoint::maxDistance` (predicts the level when projecting).
};

/// Relocalization candidates (read side, call it under `SharedMap::read`): the keyframes the database proposes for a
/// frame with bag of words `bow`, best first, with their keypoints and map points.
[[nodiscard]] std::vector<RelocalizationCandidate> relocalizationCandidates(const Map& map, const BowVector& bow,
                                                                            const CandidateParams& params = {});

/// Result of `relocalize`. If `attempt.success`, `attempt.inliers` index `points` (the winning keyframe's map points),
/// so it can feed `buildLocalMap` / `trackLocalMap` like a motion model attempt.
struct RelocalizationResult final {
  TrackAttempt attempt;
  SearchPoints points;
  KeyFrameId keyFrame;  ///< The keyframe that gave the pose (invalid if it failed).
};

/// Relocalization (compute side): for each candidate in order, match its map points to the frame through the bag of
/// words, estimate the pose with `cv::solvePnPRansac`, refine it with the pose optimizer, add matches by guided
/// projection of the keyframe's other points (twice if the first round is short) and accept the first candidate that
/// keeps `params.relocalizer.minInliers` points. Pure function (deterministic).
/// @param frame Frame to relocalize (left keypoints, descriptors, stereo).
/// @param frameBow Bag of words and direct index of the frame (same vocabulary and levelsUp as the keyframes').
/// @param candidates From `relocalizationCandidates`.
[[nodiscard]] RelocalizationResult relocalize(const Frame& frame, const Vocabulary::Transformed& frameBow,
                                              std::span<const RelocalizationCandidate> candidates,
                                              const TrackerParams& params = {});

/// Map initialization (apply side, call it under `SharedMap::write`): adds `frame` at `tcw` as a keyframe with one map
/// point per keypoint with a stereo depth. Returns an invalid ID and changes nothing if there are fewer than
/// `params.minInitPoints` such keypoints.
KeyFrameId initializeMap(Map& map, const Frame& frame, const Sophus::SE3d& tcw, const TrackerParams& params = {});

/// Keyframe insertion (apply side, call it under `SharedMap::write`): adds `frame` at `tcw` as a keyframe, links it to
/// the tracked map points
/// (`points`, one ID per keypoint; stale IDs are skipped) and updates them, creates new map points from the stereo
/// depth of the other keypoints (`selectNewPointKeypoints`), and updates the covisibility graph. Returns the new ID.
KeyFrameId insertKeyFrame(Map& map, const Frame& frame, const Sophus::SE3d& tcw, std::span<const MapPointId> points,
                          const TrackerParams& params = {});

/// Stereo tracking front end with keyframes. No local mapping thread, no loop closing yet, so it drifts.
/// Deterministic: the same frames give the same poses.
///
/// Per frame (state Ok): predict the pose with the constant-velocity model and search the points of the last frame by
/// projection, refine the pose; if that fails, retry around the last pose with a wider window. Then track the local
/// map (covisible keyframes and their points) and optimize again. If the stereo keyframe decision says so, the frame
/// becomes a keyframe with new map points from its stereo depth. Each map access follows read -> compute -> apply
/// through the `SharedMap`. If tracking fails the state becomes Lost; it tries the wide search around the last good
/// frame every frame and re-initializes (new map) after `maxLostFrames` failures.
class Tracker final {
 public:
  explicit Tracker(const TrackerParams& params = {});
  ~Tracker();
  Tracker(const Tracker&) = delete;
  Tracker& operator=(const Tracker&) = delete;

  /// Tracks one frame. The frames must come in time order. `frame.tcw` is ignored.
  /// @return Pose and state after this frame (see `TrackingResult`).
  /// @note Not thread safe: call from one thread. Other threads may use `map()`.
  TrackingResult track(const Frame& frame);

  /// Current tracking state.
  [[nodiscard]] TrackingState state() const { return trackerState; }
  /// Waits until the local mapping thread has processed every queued keyframe. No-op in single-thread mode. Call it
  /// after the last frame (and before reading the final map), since the thread may still be changing it.
  void finish() const;
  /// Keyframes the local mapping thread has fully processed so far (0 in single-thread mode).
  [[nodiscard]] std::uint64_t processedKeyFrames() const;
  /// The map the tracker builds. Read it with `SharedMap::read`; do not hold references past the lock.
  [[nodiscard]] const SharedMap& map() const { return sharedMap; }

 private:
  TrackingResult initialize(const Frame& frame);
  TrackingResult trackExisting(const Frame& frame);
  /// Sets `lastReference` / `lastTcr` / `lastKeyFrameFrame` for a tracked frame; returns its pose relative to the
  /// reference keyframe. A keyframe is its own reference (identity); another frame uses `trackedReferencePose`.
  Sophus::SE3d anchorToReference(bool inserted, const Sophus::SE3d& tcw,
                                 const std::optional<Sophus::SE3d>& trackedReferencePose);
  /// A frame whose tracking failed: counts it, and after `maxLostFrames` drops the map and re-initializes.
  TrackingResult handleLost(const Frame& frame, const TrackAttempt& attempt, const LocalMapResult& local);
  /// Local mapping step (`processKeyFrame`) for the keyframe just inserted, if enabled.
  void runLocalMapping(KeyFrameId keyFrame);
  /// Loop closing step for the keyframe just inserted, if enabled. True if a loop was closed (the map moved).
  bool runLoopClosing(KeyFrameId keyFrame);
  [[nodiscard]] bool canRelocalize() const { return settings.relocalization && settings.vocabulary != nullptr; }
  /// Bag of words of the frame's descriptors; empty without a vocabulary or without keypoints.
  [[nodiscard]] std::optional<Vocabulary::Transformed> transformFrame(const Frame& frame) const;
  /// Read + compute: relocalizes the frame against the map. Fails (default result) without a vocabulary.
  [[nodiscard]] RelocalizationResult relocalizeFrame(const Frame& frame) const;
  /// Adds this frame's visible / found counts to the map points (`LocalMapResult::visible`, `points`).
  void recordSearchCounts(const LocalMapResult& local);
  /// The frame is tracked at `tcw` with `points`: keyframe decision and insertion, then it becomes the last frame.
  bool acceptFrame(const Frame& frame, const Sophus::SE3d& tcw, std::vector<MapPointId> points,
                   const LocalMap& localMap, int inliers);

  TrackerParams settings;
  SharedMap sharedMap;
  LoopClosing loopCloser;
  Sophus::SE3d lastTcw;  ///< Last good pose.
  /// The last frame's pose as it was reported: relative to `lastReference` (`lastTcr`). `lastTcw` is rebuilt from them
  /// at the start of each frame, so a pose change of the reference since (local BA, loop closing) does not leak into
  /// the velocity or the search of the next frame.
  Sophus::SE3d lastTcr;
  Sophus::SE3d velocity;                    ///< Valid only when `hasVelocity`.
  Frame lastFrame;                          ///< Last tracked frame ...
  std::vector<MapPointId> lastFramePoints;  ///< ... and its map points, one per keypoint.
  std::uint64_t frameSerial = 0;            ///< Serial of the frame being tracked (1 for the first).
  std::uint64_t lastKeyFrameFrame = 0;      ///< `frameSerial` of the last keyframe (for the keyframe decision).
  KeyFrameId referenceKeyFrame;
  KeyFrameId lastReference;
  int lostFrames = 0;
  TrackingState trackerState = TrackingState::notInitialized;
  bool hasVelocity = false;
  bool loopClosedOnFrame = false;  ///< Set by `acceptFrame` when its keyframe closed a loop.
  /// The local mapping thread (`TrackerParams::threaded`); null in single-thread mode. Last: it stops and joins first,
  /// while `sharedMap` is still alive.
  std::unique_ptr<LocalMapper> mapper;
};

}  // namespace orb

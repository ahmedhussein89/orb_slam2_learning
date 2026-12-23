#include "tracking/tracker.hpp"

#include "bow_test_util.hpp"
#include "features/orb_extractor.hpp"
#include "map/map.hpp"
#include "test_images.hpp"
#include "tracking/motion_model.hpp"

#include <gtest/gtest.h>
#include <opencv2/core.hpp>
#include <sophus/se3.hpp>

#include <Eigen/Core>
#include <algorithm>
#include <array>
#include <atomic>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

namespace {

constexpr int kWidth = 752;
constexpr int kHeight = 480;

orb::StereoCamera euroc() { return {.fx = 435.2047, .fy = 435.2047, .cx = 367.4517, .cy = 252.2009, .bf = 47.9064}; }

/// A frame built by hand: keypoint i at (x, 100) with the given depth (negative = no stereo match).
orb::Frame handMadeFrame(const std::vector<float>& depths) {
  orb::Frame frame;
  frame.camera = euroc();
  frame.thDepth = 35.0 * frame.camera.baseline();
  frame.descriptors = cv::Mat(static_cast<int>(depths.size()), orb::kDescriptorBytes, CV_8UC1);
  for (std::size_t i = 0; i < depths.size(); ++i) {
    cv::KeyPoint kp;
    kp.pt = {50.0F + 5.0F * static_cast<float>(i), 100.0F};
    kp.octave = static_cast<int>(i % 3);
    kp.angle = static_cast<float>(i);
    frame.keypoints.push_back(kp);
    frame.depth.push_back(depths[i]);
    frame.uRight.push_back(depths[i] > 0.0F ? kp.pt.x - static_cast<float>(frame.camera.bf) / depths[i] : -1.0F);
    frame.descriptors.row(static_cast<int>(i)).setTo(cv::Scalar(static_cast<double>(i)));
  }
  frame.grid = orb::buildKeypointGrid(
      frame.keypoints,
      {.minX = 0.0F, .maxX = static_cast<float>(kWidth), .minY = 0.0F, .maxY = static_cast<float>(kHeight)});
  return frame;
}

/// The keyframe of a live ID; throws (a test failure) for a stale one, so the tests never dereference null.
const orb::KeyFrame& keyFrameOf(const orb::Map& map, orb::KeyFrameId id) {
  const orb::KeyFrame* keyFrame = map.keyFrame(id);
  if (keyFrame == nullptr) throw std::runtime_error("stale keyframe ID");
  return *keyFrame;
}

}  // namespace

// ---- motion model ----------------------------------------------------------------------------------------------

TEST(MotionModel, ConstantVelocitySequenceIsPredictedExactly) {
  // Poses T_k = V^k * T_0 with a fixed camera-to-camera motion V (rotation and translation).
  const Sophus::SE3d v(Sophus::SO3d::exp(Eigen::Vector3d(0.01, -0.02, 0.015)), Eigen::Vector3d(0.05, -0.01, 0.1));
  const Sophus::SE3d t0(Sophus::SO3d::exp(Eigen::Vector3d(0.3, 0.1, -0.2)), Eigen::Vector3d(1.0, 2.0, 3.0));
  const Sophus::SE3d t1 = v * t0;
  const Sophus::SE3d t2 = v * t1;
  const Sophus::SE3d t3 = v * t2;

  const Sophus::SE3d velocity = orb::computeVelocity(t2, t1);
  EXPECT_LT((velocity.inverse() * v).log().norm(), 1e-12);
  EXPECT_LT((orb::predictPose(velocity, t2).inverse() * t3).log().norm(), 1e-12);
}

TEST(MotionModel, PureTranslationMovesTheCameraCenterByTheSameStep) {
  // Camera translating along +x of the world by 0.1 m per frame, no rotation: Tcw translation is -x.
  const Sophus::SE3d t1(Sophus::SO3d(), Eigen::Vector3d(-0.1, 0.0, 0.0));
  const Sophus::SE3d t2(Sophus::SO3d(), Eigen::Vector3d(-0.2, 0.0, 0.0));
  const Sophus::SE3d predicted = orb::predictPose(orb::computeVelocity(t2, t1), t2);
  const Eigen::Vector3d center = predicted.inverse().translation();
  EXPECT_NEAR(center.x(), 0.3, 1e-12);
  EXPECT_NEAR(center.y(), 0.0, 1e-12);
  EXPECT_NEAR(center.z(), 0.0, 1e-12);
}

TEST(MotionModel, ZeroVelocityPredictsTheSamePose) {
  const Sophus::SE3d t(Sophus::SO3d::exp(Eigen::Vector3d(0.1, 0.2, 0.3)), Eigen::Vector3d(1.0, -2.0, 0.5));
  const Sophus::SE3d velocity = orb::computeVelocity(t, t);
  EXPECT_LT(velocity.log().norm(), 1e-12);
  EXPECT_LT((orb::predictPose(velocity, t).inverse() * t).log().norm(), 1e-12);
}

// ---- Keyframe decision ------------------------------------------------------------------------------------------

TEST(KeyFrameDecision, FewTrackedAndManyNewClosePointsAskForAKeyFrame) {
  // 99 tracked close points (< 100) and 71 that could be created (> 70): yes. One more tracked or one less new: no.
  EXPECT_TRUE(orb::needNewKeyFrame({.trackedClose = 99, .nonTrackedClose = 71, .inliers = 200, .referenceMatches = 0}));
  EXPECT_FALSE(orb::needNewKeyFrame({.trackedClose = 100, .nonTrackedClose = 71, .inliers = 200}));
  EXPECT_FALSE(orb::needNewKeyFrame({.trackedClose = 99, .nonTrackedClose = 70, .inliers = 200}));
}

TEST(KeyFrameDecision, FewInliersComparedToTheReferenceKeyFrameAskForAKeyFrame) {
  // 74 inliers < 0.75 * 100 reference points: yes; 75: no (and the close-point rule does not fire).
  EXPECT_TRUE(
      orb::needNewKeyFrame({.trackedClose = 500, .nonTrackedClose = 0, .inliers = 74, .referenceMatches = 100}));
  EXPECT_FALSE(
      orb::needNewKeyFrame({.trackedClose = 500, .nonTrackedClose = 0, .inliers = 75, .referenceMatches = 100}));
}

TEST(KeyFrameDecision, NeverWithFifteenInliersOrFewer) {
  EXPECT_FALSE(
      orb::needNewKeyFrame({.trackedClose = 10, .nonTrackedClose = 300, .inliers = 15, .referenceMatches = 100}));
  EXPECT_TRUE(
      orb::needNewKeyFrame({.trackedClose = 10, .nonTrackedClose = 300, .inliers = 16, .referenceMatches = 100}));
}

TEST(KeyFrameDecision, ABusyLocalMappingThreadAcceptsOnlyAShortQueue) {
  const orb::KeyFrameDecisionInput wanted{.trackedClose = 10, .nonTrackedClose = 300, .inliers = 200};
  EXPECT_TRUE(orb::needNewKeyFrame(wanted));  // idle (the single-thread case)
  orb::KeyFrameDecisionInput busy = wanted;
  busy.mapperIdle = false;
  busy.mapperQueue = 2;
  EXPECT_TRUE(orb::needNewKeyFrame(busy));  // original: stereo inserts while fewer than 3 wait
  busy.mapperQueue = 3;
  EXPECT_FALSE(orb::needNewKeyFrame(busy));
  busy.mapperQueue = 0;
  EXPECT_TRUE(orb::needNewKeyFrame(busy));  // busy with an empty queue: still short
  // Not wanted stays not wanted whatever local mapping does.
  EXPECT_FALSE(orb::needNewKeyFrame({.trackedClose = 500, .nonTrackedClose = 0, .inliers = 200, .mapperIdle = false}));
}

// ---- Map initialization and new points ---------------------------------------------------------------------------

TEST(Tracking, InitializationCreatesAKeyFrameWithOnePointPerStereoKeypointInTheWorldFrame) {
  const orb::Frame frame = handMadeFrame({2.0F, -1.0F, 4.0F, 5.0F, -1.0F, 3.0F});
  const Sophus::SE3d tcw(Sophus::SO3d::exp(Eigen::Vector3d(0.0, 0.1, 0.0)), Eigen::Vector3d(0.5, 0.0, 0.0));

  orb::Map map;
  orb::TrackerParams params;
  params.minInitPoints = 4;
  const orb::KeyFrameId keyFrameId = orb::initializeMap(map, frame, tcw, params);
  ASSERT_TRUE(keyFrameId.valid());
  ASSERT_EQ(map.keyFrames().size(), 1U);
  ASSERT_EQ(map.mapPoints().size(), 4U);
  EXPECT_TRUE(map.invariantViolations().empty());

  const orb::KeyFrame& keyFrame = keyFrameOf(map, keyFrameId);
  EXPECT_EQ((keyFrame.tcw.matrix() - tcw.matrix()).norm(), 0.0);
  EXPECT_NE(keyFrame.descriptors.data, frame.descriptors.data);  // own copy
  // Each world point projects back to its keypoint and has the stereo depth in the camera frame.
  for (const std::size_t i : {0U, 2U, 3U, 5U}) {
    const orb::MapPoint* point = map.mapPoint(keyFrame.points[i]);
    ASSERT_NE(point, nullptr) << "keypoint " << i;
    const Eigen::Vector3d pointCam = tcw * point->positionW;
    EXPECT_NEAR(pointCam.z(), frame.depth[i], 1e-5);
    const Eigen::Vector2d uv = frame.camera.project(pointCam);
    EXPECT_NEAR(uv.x(), frame.keypoints[i].pt.x, 1e-3);
    EXPECT_NEAR(uv.y(), frame.keypoints[i].pt.y, 1e-3);
    EXPECT_EQ(point->descriptor[0], static_cast<std::uint8_t>(i));
    EXPECT_EQ(point->referenceKeyFrame, keyFrameId);
  }
  EXPECT_FALSE(keyFrame.points[1].valid());
  EXPECT_FALSE(keyFrame.points[4].valid());

  orb::Map other;
  params.minInitPoints = 5;  // only 4 keypoints have depth
  EXPECT_FALSE(orb::initializeMap(other, frame, tcw, params).valid());
  EXPECT_TRUE(other.keyFrames().empty());
  EXPECT_TRUE(other.mapPoints().empty());
}

TEST(Tracking, NewPointsAreTheNearestFreeKeypointsAndFarOnesOnlyFillUpToTheMinimum) {
  // Keypoint depths [m]; thDepth = 35 * 0.11 = 3.85 m. Keypoint 1 has no depth, keypoint 3 is "taken".
  const orb::Frame frame = handMadeFrame({3.0F, -1.0F, 1.0F, 2.0F, 6.0F, 8.0F, 2.5F});
  std::vector<bool> taken(frame.keypoints.size(), false);
  taken[3] = true;

  // minNewPoints = 2: the close points 2 (1 m), 6 (2.5 m), 0 (3 m) are all selected even though that is more than 2;
  // the far point 4 (6 m) would be the 4th, and the minimum is reached: stop.
  EXPECT_EQ(orb::selectNewPointKeypoints(frame, taken, 2), (std::vector<std::uint32_t>{2, 6, 0}));
  // minNewPoints = 4: after the three close ones the far ones are added until 4 points exist.
  EXPECT_EQ(orb::selectNewPointKeypoints(frame, taken, 4), (std::vector<std::uint32_t>{2, 6, 0, 4}));
}

TEST(Tracking, LastFrameSearchPointsAreTheMapPointsFirstThenTemporaryPoints) {
  const orb::Frame frame = handMadeFrame({2.0F, -1.0F, 4.0F, 5.0F, -1.0F, 3.0F});
  orb::Map map;
  orb::TrackerParams params;
  params.minInitPoints = 1;
  const orb::KeyFrameId keyFrameId = orb::initializeMap(map, frame, Sophus::SE3d(), params);
  ASSERT_TRUE(keyFrameId.valid());

  // The last frame matched only the point of keypoint 3; keypoints 0, 2 and 5 become temporary points.
  std::vector<orb::MapPointId> lastPoints(frame.keypoints.size());
  lastPoints[3] = keyFrameOf(map, keyFrameId).points[3];
  const orb::SearchPoints points = orb::lastFrameSearchPoints(map, frame, Sophus::SE3d(), lastPoints, 100);
  ASSERT_EQ(points.size(), 4U);
  EXPECT_EQ(points.ids[0], lastPoints[3]);
  EXPECT_EQ(points.levels[0], frame.keypoints[3].octave);
  for (std::size_t i = 1; i < 4; ++i) EXPECT_FALSE(points.ids[i].valid());
  EXPECT_NEAR(points.positions[1].z(), 2.0, 1e-6);  // nearest first: keypoint 0 (2 m), 5 (3 m), 2 (4 m)
  EXPECT_NEAR(points.positions[2].z(), 3.0, 1e-6);
  EXPECT_NEAR(points.positions[3].z(), 4.0, 1e-6);
  EXPECT_EQ(points.descriptors.size(), 4U * orb::kDescriptorBytes);
  EXPECT_EQ(points.angles.size(), 4U);
  EXPECT_TRUE(points.normals.empty());

  // A stale ID (the point was erased) is skipped and its keypoint becomes a temporary point.
  map.eraseMapPoint(lastPoints[3]);
  const orb::SearchPoints afterErase = orb::lastFrameSearchPoints(map, frame, Sophus::SE3d(), lastPoints, 100);
  EXPECT_EQ(afterErase.size(), 4U);
  EXPECT_TRUE(std::ranges::none_of(afterErase.ids, [](orb::MapPointId id) { return id.valid(); }));
}

// ---- Tracker on a synthetic stereo sequence --------------------------------------------------------------------

namespace {

/// A camera that moves sideways along a fronto-parallel textured plane at depth `kPlaneDepth`: frame k is at
/// x = k * kStep metres. Left image k = the scene shifted by fx * x / Z pixels; the right image sees the scene
/// additionally shifted by the disparity bf / Z.
class PlaneSequence {
 public:
  static constexpr double kPlaneDepth = 3.0;
  static constexpr double kStep = 0.01;  // m per frame: 1.45 px

  PlaneSequence() : camera(euroc()), wide(orbtest::smoothScene(kHeight, kWidth + 400, 7)) {}

  /// Frame k with the camera at x = k * step along the world x axis.
  [[nodiscard]] orb::Frame frame(int k, double step = kStep) const { return frameAt(k, static_cast<double>(k) * step); }

  /// Frame k (timestamp k seconds) with the camera at x metres along the world x axis.
  [[nodiscard]] orb::Frame frameAt(int k, double x) const {
    const double shiftPx = camera.fx * x / kPlaneDepth;
    const double disparity = camera.bf / kPlaneDepth;
    const cv::Mat left = orbtest::sidewaysView(wide, kWidth, 100.0 + shiftPx);
    const cv::Mat right = orbtest::sidewaysView(wide, kWidth, 100.0 + shiftPx + disparity);
    return orb::buildFrame(left, right, 1000000000LL * k, camera, extractor);
  }

  /// A frame without texture: no keypoints.
  [[nodiscard]] orb::Frame blankFrame(int k) const {
    const cv::Mat gray(kHeight, kWidth, CV_8UC1, cv::Scalar(128));
    return orb::buildFrame(gray, gray, 1000000000LL * k, camera, extractor);
  }

  orb::StereoCamera camera;
  orb::OrbExtractor extractor;
  cv::Mat wide;
};

}  // namespace

namespace {

std::size_t mapPointCount(const orb::Tracker& tracker) {
  return tracker.map().read([](const orb::Map& map) { return map.mapPoints().size(); });
}

std::size_t keyFrameCount(const orb::Tracker& tracker) {
  return tracker.map().read([](const orb::Map& map) { return map.keyFrames().size(); });
}

}  // namespace

TEST(Tracker, FirstFrameInitializesTheMapAtTheIdentity) {
  const PlaneSequence sequence;
  orb::Tracker tracker;
  EXPECT_EQ(tracker.state(), orb::TrackingState::notInitialized);
  const orb::TrackingResult result = tracker.track(sequence.frame(0));
  EXPECT_EQ(result.state, orb::TrackingState::ok);
  EXPECT_LT(result.tcw.log().norm(), 1e-12);
  EXPECT_TRUE(result.keyFrameInserted);
  EXPECT_EQ(keyFrameCount(tracker), 1U);
  EXPECT_GT(mapPointCount(tracker), 100U);
}

TEST(Tracker, FollowsALateralTranslationOverTwentyFrames) {
  const PlaneSequence sequence;
  orb::Tracker tracker;
  for (int k = 0; k < 21; ++k) {
    const orb::TrackingResult result = tracker.track(sequence.frame(k));
    ASSERT_EQ(result.state, orb::TrackingState::ok) << "frame " << k;
    if (k == 0) continue;
    EXPECT_GE(result.numInliers, 10) << "frame " << k;

    // Truth: the camera centre is at (k * step, 0, 0) and the orientation is unchanged.
    const Eigen::Vector3d center = result.tcw.inverse().translation();
    const double truth = static_cast<double>(k) * PlaneSequence::kStep;
    EXPECT_NEAR(center.x(), truth, 0.01) << "frame " << k;
    EXPECT_NEAR(center.y(), 0.0, 0.01) << "frame " << k;
    EXPECT_NEAR(center.z(), 0.0, 0.03) << "frame " << k;
    EXPECT_LT(result.tcw.so3().log().norm(), 0.01) << "frame " << k;
  }
}

TEST(Tracker, IsDeterministic) {
  const PlaneSequence sequence;
  orb::Tracker a;
  orb::Tracker b;
  for (int k = 0; k < 6; ++k) {
    const orb::Frame frame = sequence.frame(k);
    const orb::TrackingResult ra = a.track(frame);
    const orb::TrackingResult rb = b.track(frame);
    EXPECT_EQ(ra.numMatches, rb.numMatches);
    EXPECT_EQ(ra.numInliers, rb.numInliers);
    EXPECT_EQ((ra.tcw.matrix() - rb.tcw.matrix()).norm(), 0.0);
  }
}

TEST(Tracker, FrameWithoutTextureIsLostAndTrackingRecoversAtThePreviousPlace) {
  const PlaneSequence sequence;
  orb::Tracker tracker;
  orb::TrackingResult last;
  for (int k = 0; k < 6; ++k) last = tracker.track(sequence.frame(k));
  ASSERT_EQ(last.state, orb::TrackingState::ok);

  const orb::TrackingResult lost = tracker.track(sequence.blankFrame(6));
  EXPECT_EQ(lost.state, orb::TrackingState::lost);
  EXPECT_EQ(lost.numInliers, 0);
  EXPECT_EQ((lost.tcw.matrix() - last.tcw.matrix()).norm(), 0.0);  // the last good pose is reported
  EXPECT_EQ(tracker.state(), orb::TrackingState::lost);

  // The next textured frame is found again by the wide search around the last pose.
  const orb::TrackingResult recovered = tracker.track(sequence.frame(7));
  EXPECT_EQ(recovered.state, orb::TrackingState::ok);
  EXPECT_NEAR(recovered.tcw.inverse().translation().x(), 7 * PlaneSequence::kStep, 0.01);
}

TEST(Tracker, ReinitializesAtTheLastGoodPoseAfterTooManyLostFrames) {
  const PlaneSequence sequence;
  orb::TrackerParams params;
  params.maxLostFrames = 2;
  orb::Tracker tracker(params);
  orb::TrackingResult last;
  for (int k = 0; k < 4; ++k) last = tracker.track(sequence.frame(k));
  ASSERT_EQ(last.state, orb::TrackingState::ok);

  EXPECT_EQ(tracker.track(sequence.blankFrame(4)).state, orb::TrackingState::lost);
  EXPECT_EQ(tracker.track(sequence.blankFrame(5)).state, orb::TrackingState::lost);
  // Third blank frame: the map is dropped and there is nothing to initialize from.
  EXPECT_EQ(tracker.track(sequence.blankFrame(6)).state, orb::TrackingState::notInitialized);
  EXPECT_EQ(mapPointCount(tracker), 0U);
  EXPECT_EQ(keyFrameCount(tracker), 0U);

  // The next textured frame initializes the map at the last good pose, so the trajectory continues from there.
  const orb::TrackingResult restarted = tracker.track(sequence.frame(20));
  EXPECT_EQ(restarted.state, orb::TrackingState::ok);
  EXPECT_EQ((restarted.tcw.matrix() - last.tcw.matrix()).norm(), 0.0);
  EXPECT_EQ(keyFrameCount(tracker), 1U);
  EXPECT_GT(mapPointCount(tracker), 100U);
}

TEST(Tracker, BlankFirstFrameStaysNotInitialized) {
  const PlaneSequence sequence;
  orb::Tracker tracker;
  const orb::TrackingResult result = tracker.track(sequence.blankFrame(0));
  EXPECT_EQ(result.state, orb::TrackingState::notInitialized);
  EXPECT_EQ(mapPointCount(tracker), 0U);
}

TEST(Tracker, RecoversFromAWrongMotionPrediction) {
  // Constant velocity for 6 frames (1.45 px per frame), then the camera moves back by 2 frames: the predicted
  // pose is ~4.4 px off. The search radius of 7 px (14 after widening) still finds the points; the result must be
  // accurate anyway.
  const PlaneSequence sequence;
  orb::Tracker tracker;
  for (int k = 0; k < 6; ++k) ASSERT_EQ(tracker.track(sequence.frame(k)).state, orb::TrackingState::ok);
  const orb::TrackingResult result = tracker.track(sequence.frame(3));  // back at x = 0.03
  ASSERT_EQ(result.state, orb::TrackingState::ok);
  EXPECT_NEAR(result.tcw.inverse().translation().x(), 3 * PlaneSequence::kStep, 0.01);
}

TEST(Tracker, MotionModelMustPredictWhenTheSearchWindowIsSmallerThanTheMotion) {
  // The camera accelerates for 7 frames (1 px more per frame), then moves 8 px per frame. The window is 2 px (level 0)
  // and not widened, so a search around the last pose cannot reach the points once the step is above ~3 px: only a
  // correct constant-velocity prediction keeps the tracker alive (a wrong sign or argument order, or no prediction at
  // all, loses it).
  const PlaneSequence sequence;
  orb::TrackerParams params;
  params.searchRadius = 2.0F;
  params.widenFactor = 1.0F;
  params.fallbackFactor = 1.0F;
  orb::Tracker tracker(params);

  const double metresPerPixel = PlaneSequence::kPlaneDepth / sequence.camera.fx;
  double x = 0.0;
  ASSERT_EQ(tracker.track(sequence.frameAt(0, x)).state, orb::TrackingState::ok);
  for (int k = 1; k <= 14; ++k) {
    x += std::min(static_cast<double>(k), 8.0) * metresPerPixel;  // steps 1, 2, ..., 8, 8, 8, ...
    const orb::TrackingResult result = tracker.track(sequence.frameAt(k, x));
    ASSERT_EQ(result.state, orb::TrackingState::ok) << "frame " << k;
    EXPECT_GE(result.numInliers, 20) << "frame " << k;
    EXPECT_NEAR(result.tcw.inverse().translation().x(), x, 0.005) << "frame " << k;
  }
}

TEST(Tracker, FrameWithMismatchedStereoArraysIsRejectedWithoutReadingOutside) {
  const PlaneSequence sequence;
  orb::Tracker tracker;
  ASSERT_EQ(tracker.track(sequence.frame(0)).state, orb::TrackingState::ok);

  const orb::SearchPoints points = tracker.map().read(
      [&](const orb::Map& map) { return orb::lastFrameSearchPoints(map, sequence.frame(0), Sophus::SE3d(), {}, 100); });
  ASSERT_FALSE(points.empty());
  orb::Frame broken = sequence.frame(1);
  ASSERT_GT(broken.keypoints.size(), 10U);
  broken.uRight.resize(broken.keypoints.size() / 2);
  const orb::TrackAttempt attempt = orb::trackWithLastPose(points, broken, Sophus::SE3d());
  EXPECT_FALSE(attempt.success);
  EXPECT_EQ(attempt.numInliers, 0);
  EXPECT_EQ(attempt.tcw.matrix(), Sophus::SE3d().matrix());
}

TEST(Tracker, InsertsKeyFramesThatShareTrackedPointsAndKeepsTheMapConsistent) {
  // The plane is close (3 m < thDepth), so with the default limits all its points stay "tracked close" and no keyframe
  // is needed this early. Raise the tracked-close limit: every frame with more than 70 untracked close keypoints
  // becomes a keyframe.
  const PlaneSequence sequence;
  orb::TrackerParams params;
  params.keyFrame.maxTrackedClose = 1000000;
  orb::Tracker tracker(params);
  int inserted = 0;
  for (int k = 0; k < 12; ++k) {
    const orb::TrackingResult result = tracker.track(sequence.frame(k, 0.02));
    ASSERT_EQ(result.state, orb::TrackingState::ok) << "frame " << k;
    if (result.keyFrameInserted) ++inserted;
    EXPECT_NEAR(result.tcw.inverse().translation().x(), 0.02 * k, 0.01) << "frame " << k;
  }
  EXPECT_GE(inserted, 3);
  EXPECT_EQ(keyFrameCount(tracker), static_cast<std::size_t>(inserted));

  tracker.map().read([](const orb::Map& map) {
    const std::vector<std::string> violations = map.invariantViolations();
    EXPECT_TRUE(violations.empty()) << (violations.empty() ? std::string{} : violations.front());
    // Consecutive keyframes see the same plane: each has a strong covisibility edge, and points are seen by several.
    map.keyFrames().forEach([&map](orb::KeyFrameId id, const orb::KeyFrame& keyFrame) {
      ASSERT_FALSE(keyFrame.covisibility.empty()) << "keyframe " << keyFrame.serial;
      EXPECT_GE(keyFrame.covisibility.front().weight, orb::Map::kMinCovisibilityWeight);
      EXPECT_FALSE(map.bestCovisibleKeyFrames(id, 1).empty());
    });
    std::size_t multiView = 0;
    map.mapPoints().forEach([&multiView](orb::MapPointId, const orb::MapPoint& point) {
      if (point.observations.size() > 1) ++multiView;
    });
    EXPECT_GT(multiView, 100U);
  });
}

TEST(Tracker, LocalBaAfterKeyFrameInsertionRefinesTheMapAndKeepsItConsistent) {
  // Same keyframe-heavy run with and without local BA: BA changes the map (poses / points) but tracking stays correct
  // and the map invariants (two-way observations, symmetric covisibility) hold after every apply.
  const PlaneSequence sequence;
  orb::TrackerParams params;
  params.keyFrame.maxTrackedClose = 1000000;
  orb::Tracker plain(params);
  params.localBa = true;
  orb::Tracker withBa(params);
  int inserted = 0;
  for (int k = 0; k < 12; ++k) {
    const orb::Frame frame = sequence.frame(k, 0.02);
    const orb::TrackingResult baseline = plain.track(frame);
    const orb::TrackingResult result = withBa.track(frame);
    ASSERT_EQ(result.state, orb::TrackingState::ok) << "frame " << k;
    ASSERT_EQ(baseline.state, orb::TrackingState::ok) << "frame " << k;
    EXPECT_NEAR(result.tcw.inverse().translation().x(), 0.02 * k, 0.02) << "frame " << k;
    if (result.keyFrameInserted) ++inserted;
  }
  ASSERT_GE(inserted, 3);
  // (The keyframe decisions may differ: BA drops outlier observations, which changes the tracked-point counts.)
  EXPECT_GE(keyFrameCount(withBa), 3U);

  // Gather the first keyframe's pose and the multi-view point positions of the BA run and of the plain run.
  const auto summarize = [](const orb::Tracker& tracker) {
    return tracker.map().read([](const orb::Map& map) {
      const std::vector<std::string> violations = map.invariantViolations();
      EXPECT_TRUE(violations.empty()) << (violations.empty() ? std::string{} : violations.front());
      std::vector<Eigen::Vector3d> positions;
      map.mapPoints().forEach([&](orb::MapPointId, const orb::MapPoint& point) {
        if (point.observations.size() > 1) positions.push_back(point.positionW);
      });
      map.keyFrames().forEach([&map](orb::KeyFrameId id, const orb::KeyFrame& keyFrame) {
        ASSERT_FALSE(keyFrame.covisibility.empty()) << "keyframe " << keyFrame.serial;
        EXPECT_FALSE(map.bestCovisibleKeyFrames(id, 1).empty());
      });
      return positions;
    });
  };
  const std::vector<Eigen::Vector3d> refined = summarize(withBa);
  const std::vector<Eigen::Vector3d> original = summarize(plain);
  ASSERT_FALSE(refined.empty());
  ASSERT_FALSE(original.empty());
  // Local BA ran and moved something, but nothing blew up: the refined points stay near the plane (depth 3 m).
  // Individual points are only as good as their stereo depth: a few keypoints get a disparity error of about 1.5 px
  // (z = 3.3 m even without BA), and BA balances that against the parallax between keyframes (up to 0.6 m with clang,
  // 0.35 m with gcc: the exact keypoint set depends on floating point rounding). So bound the outliers loosely and
  // check the typical point tightly.
  EXPECT_NE(refined, original);
  std::vector<double> errors;
  for (const Eigen::Vector3d& position : refined) errors.push_back(std::abs(position.z() - PlaneSequence::kPlaneDepth));
  std::ranges::sort(errors);
  EXPECT_LT(errors[errors.size() / 2], 0.1);
  EXPECT_LT(errors.back(), 1.0);
}

TEST(Tracker, LocalMappingKeepsTheMapConsistentAndCountsPointSearches) {
  const PlaneSequence sequence;
  orb::TrackerParams params;
  params.keyFrame.maxTrackedClose = 1000000;
  params.localMapping = true;
  orb::Tracker tracker(params);
  orb::Tracker plain([&] {
    orb::TrackerParams off = params;
    off.localMapping = false;
    return off;
  }());
  for (int k = 0; k < 12; ++k) {
    const orb::Frame frame = sequence.frame(k, 0.02);
    const orb::TrackingResult result = tracker.track(frame);
    ASSERT_EQ(result.state, orb::TrackingState::ok) << "frame " << k;
    EXPECT_NEAR(result.tcw.inverse().translation().x(), 0.02 * k, 0.02) << "frame " << k;
    plain.track(frame);
  }
  const auto counters = [](const orb::Tracker& t) {
    return t.map().read([](const orb::Map& map) {
      EXPECT_TRUE(map.invariantViolations().empty());
      int maxVisible = 0;
      int maxFound = 0;
      map.mapPoints().forEach([&](orb::MapPointId, const orb::MapPoint& point) {
        EXPECT_LE(point.found, point.visible);
        maxVisible = std::max(maxVisible, point.visible);
        maxFound = std::max(maxFound, point.found);
      });
      return std::pair{maxVisible, maxFound};
    });
  };
  // Tracking reports the local map points it expected / found; with local mapping off the counters stay at 1.
  EXPECT_GT(counters(tracker).first, 3);
  EXPECT_GT(counters(tracker).second, 3);
  EXPECT_EQ(counters(plain), (std::pair{1, 1}));
}

TEST(Tracking, LocalMapIsTheObservingKeyFramePlusItsCovisibleNeighborAndTheirUnmatchedPoints) {
  const PlaneSequence sequence;
  orb::TrackerParams params;
  params.keyFrame.maxTrackedClose = 1000000;  // a keyframe on most frames (see the test above)
  orb::Tracker tracker(params);
  for (int k = 0; k < 8; ++k) ASSERT_EQ(tracker.track(sequence.frame(k, 0.02)).state, orb::TrackingState::ok);
  const orb::Frame frame = sequence.frame(8, 0.02);

  tracker.map().read([&](const orb::Map& map) {
    ASSERT_GE(map.keyFrames().size(), 2U);
    // The newest keyframe and the points only it observes (created there): they vote for it alone.
    orb::KeyFrameId newest;
    std::uint64_t newestSerial = 0;
    map.keyFrames().forEach([&](orb::KeyFrameId id, const orb::KeyFrame& keyFrame) {
      if (keyFrame.serial > newestSerial) {
        newestSerial = keyFrame.serial;
        newest = id;
      }
    });
    const orb::KeyFrame& keyFrame = keyFrameOf(map, newest);
    std::vector<orb::MapPointId> framePoints(frame.keypoints.size());
    std::size_t nMatched = 0;
    for (std::size_t i = 0; i < keyFrame.points.size() && nMatched < 50; ++i) {
      const orb::MapPoint* point = map.mapPoint(keyFrame.points[i]);
      if (point == nullptr || point->observations.size() != 1) continue;
      framePoints[nMatched++] = keyFrame.points[i];  // keypoint index of the frame does not matter here
    }
    ASSERT_EQ(nMatched, 50U);

    const orb::LocalMap local = orb::buildLocalMap(map, frame, keyFrame.tcw, framePoints, orb::KeyFrameId{}, params);
    EXPECT_EQ(local.reference, newest);
    ASSERT_EQ(local.keyFrames.size(), 2U);  // K1 = the newest keyframe, K2 = its strongest neighbor
    EXPECT_EQ(local.keyFrames[0], newest);
    EXPECT_EQ(local.keyFrames[1], map.bestCovisibleKeyFrames(newest, 1).front());

    const orb::SearchPoints& points = local.points;
    ASSERT_GT(points.size(), 100U);
    EXPECT_EQ(points.normals.size(), points.size());
    EXPECT_EQ(points.levels.size(), points.size());
    EXPECT_TRUE(points.angles.empty());
    for (std::size_t i = 0; i < points.size(); ++i) {
      EXPECT_NE(map.mapPoint(points.ids[i]), nullptr);
      EXPECT_EQ(std::ranges::count(framePoints, points.ids[i]), 0);  // already matched points are left out
      EXPECT_GE(points.levels[i], 0);
      EXPECT_LT(points.levels[i], 8);
    }
    // Each point once.
    std::vector<orb::MapPointId> ids = points.ids;
    std::ranges::sort(ids);
    EXPECT_EQ(std::ranges::adjacent_find(ids), ids.end());
  });
}

TEST(Tracking, ReferenceMatchesCountWeightedObservations) {
  // As in the original, an observation by a stereo keypoint counts twice: a point seen by two stereo keyframes already
  // has the 3 observations the reference keyframe asks for (it does not need three keyframes).
  const PlaneSequence sequence;
  orb::TrackerParams params;
  params.keyFrame.maxTrackedClose = 1000000;  // a keyframe on most frames
  orb::Tracker tracker(params);
  for (int k = 0; k < 8; ++k) ASSERT_EQ(tracker.track(sequence.frame(k, 0.02)).state, orb::TrackingState::ok);
  const orb::Frame frame = sequence.frame(8, 0.02);

  tracker.map().read([&](const orb::Map& map) {
    ASSERT_GT(map.keyFrames().size(), 2U);
    orb::KeyFrameId newest;
    std::uint64_t newestSerial = 0;
    map.keyFrames().forEach([&](orb::KeyFrameId id, const orb::KeyFrame& keyFrame) {
      if (keyFrame.serial > newestSerial) {
        newestSerial = keyFrame.serial;
        newest = id;
      }
    });
    const orb::KeyFrame& keyFrame = keyFrameOf(map, newest);
    int weighted = 0;
    int plain = 0;
    for (const orb::MapPointId pointId : keyFrame.points) {
      const orb::MapPoint* point = map.mapPoint(pointId);
      if (point == nullptr) continue;
      weighted += map.weightedObservations(pointId) >= 3 ? 1 : 0;
      plain += point->observations.size() >= 3 ? 1 : 0;
    }
    ASSERT_GT(weighted, plain) << "the sequence must have points seen by exactly two stereo keyframes";

    std::vector<orb::MapPointId> framePoints(frame.keypoints.size());
    const orb::LocalMap local = orb::buildLocalMap(map, frame, keyFrame.tcw, framePoints, newest, params);
    EXPECT_EQ(local.reference, newest);
    EXPECT_EQ(local.referenceMatches, weighted);
  });
}

// ---- Relocalization ---------------------------------------------------------------------------------------------

namespace {

/// A tracker with the tiny test vocabulary (relocalization on) that never drops its map on its own.
orb::TrackerParams relocalizationParams() {
  orb::TrackerParams params;
  params.vocabulary = std::make_shared<const orb::Vocabulary>(bowtest::tinyVocabulary());
  params.maxLostFrames = 1000;
  return params;
}

constexpr double kJump = 1.0;  // m = 145 px of shift: far outside the search window of the last pose fallback
constexpr int kDroppedFrames = 30;
constexpr int kTracked = 6;  // frames tracked before the loss

/// The camera is "covered" for `count` frames after frame `first`: blank frames (one built, then copied).
void dropFrames(orb::Tracker& tracker, const PlaneSequence& sequence, int first, int count) {
  const orb::Frame blank = sequence.blankFrame(first);
  for (int k = first; k < first + count; ++k) {
    orb::Frame frame = blank;
    frame.timestampNs = 1000000000LL * k;
    EXPECT_EQ(tracker.track(frame).state, orb::TrackingState::lost) << "dropped frame " << k;
  }
}

}  // namespace

TEST(Relocalization, KeyFramesGetTheirBagOfWordsAndAreIndexedOnlyWithAVocabulary) {
  const PlaneSequence sequence;
  orb::Tracker plain;
  orb::Tracker withVocabulary(relocalizationParams());
  for (int k = 0; k < 4; ++k) {
    plain.track(sequence.frame(k));
    withVocabulary.track(sequence.frame(k));
  }
  EXPECT_EQ(plain.map().read([](const orb::Map& map) { return map.keyFrameDatabase().size(); }), 0U);
  withVocabulary.map().read([](const orb::Map& map) {
    EXPECT_EQ(map.keyFrameDatabase().size(), map.keyFrames().size());
    EXPECT_GE(map.keyFrames().size(), 1U);
    map.keyFrames().forEach([](orb::KeyFrameId, const orb::KeyFrame& keyFrame) {
      EXPECT_FALSE(keyFrame.bow.empty());
      EXPECT_FALSE(keyFrame.bowFeatures.empty());
    });
    EXPECT_TRUE(map.invariantViolations().empty());
  });
}

TEST(Relocalization, WithoutAVocabularyTheMapIsDroppedAndTheJumpIsNotRecovered) {
  const PlaneSequence sequence;
  orb::Tracker tracker;
  for (int k = 0; k < kTracked; ++k) ASSERT_EQ(tracker.track(sequence.frame(k)).state, orb::TrackingState::ok);
  const orb::Frame blank = sequence.blankFrame(kTracked);
  for (int k = 0; k < kDroppedFrames; ++k) tracker.track(blank);
  // The map was dropped after 10 lost frames; the next frame starts a new map at the last good pose, not at x = 1 m.
  const orb::TrackingResult result = tracker.track(sequence.frameAt(100, kJump));
  EXPECT_FALSE(result.relocalized);
  EXPECT_LT(result.tcw.inverse().translation().x(), 0.5 * kJump);
}

TEST(Relocalization, RecoversAfterThirtyDroppedFramesAndThePoseIsRight) {
  const PlaneSequence sequence;
  orb::Tracker tracker(relocalizationParams());
  for (int k = 0; k < kTracked; ++k) ASSERT_EQ(tracker.track(sequence.frame(k)).state, orb::TrackingState::ok);
  dropFrames(tracker, sequence, kTracked, kDroppedFrames);
  ASSERT_EQ(tracker.state(), orb::TrackingState::lost);

  const orb::TrackingResult result = tracker.track(sequence.frameAt(100, kJump));
  ASSERT_EQ(result.state, orb::TrackingState::ok);
  EXPECT_TRUE(result.relocalized);
  EXPECT_GE(result.numInliers, 30);
  EXPECT_NEAR(result.tcw.inverse().translation().x(), kJump, 0.02);
  EXPECT_NEAR(result.tcw.inverse().translation().y(), 0.0, 0.02);
  EXPECT_NEAR(result.tcw.inverse().translation().z(), 0.0, 0.02);

  // Tracking goes on from the recovered pose and the map stays consistent and indexed.
  const orb::TrackingResult next = tracker.track(sequence.frameAt(101, kJump + PlaneSequence::kStep));
  EXPECT_EQ(next.state, orb::TrackingState::ok);
  EXPECT_FALSE(next.relocalized);
  EXPECT_NEAR(next.tcw.inverse().translation().x(), kJump + PlaneSequence::kStep, 0.02);
  tracker.map().read([](const orb::Map& map) {
    EXPECT_TRUE(map.invariantViolations().empty());
    EXPECT_EQ(map.keyFrameDatabase().size(), map.keyFrames().size());
  });
}

TEST(Relocalization, IsDeterministic) {
  const PlaneSequence sequence;
  orb::Tracker a(relocalizationParams());
  orb::Tracker b(relocalizationParams());
  for (int k = 0; k < kTracked; ++k) {
    const orb::Frame frame = sequence.frame(k);
    a.track(frame);
    b.track(frame);
  }
  dropFrames(a, sequence, kTracked, 2);
  dropFrames(b, sequence, kTracked, 2);
  const orb::Frame jumped = sequence.frameAt(100, kJump);
  const orb::TrackingResult ra = a.track(jumped);
  const orb::TrackingResult rb = b.track(jumped);
  ASSERT_TRUE(ra.relocalized);
  EXPECT_EQ(ra.numInliers, rb.numInliers);
  EXPECT_EQ((ra.tcw.matrix() - rb.tcw.matrix()).norm(), 0.0);
}

TEST(Relocalization, SwitchedOffTheTrackerDoesNotRelocalizeEvenWithAVocabulary) {
  const PlaneSequence sequence;
  orb::TrackerParams params = relocalizationParams();
  params.relocalization = false;
  orb::Tracker tracker(params);
  for (int k = 0; k < kTracked; ++k) tracker.track(sequence.frame(k));
  dropFrames(tracker, sequence, kTracked, 2);
  EXPECT_FALSE(tracker.track(sequence.frameAt(100, kJump)).relocalized);
}

TEST(Relocalization, ATinyMapIsStillDroppedWhenTrackingIsLostForTooLong) {
  // The original resets a lost tracker whose map is tiny; with relocalization only a map of more than 5 keyframes is
  // kept for good.
  const PlaneSequence sequence;
  orb::TrackerParams params = relocalizationParams();
  params.maxLostFrames = 2;
  orb::Tracker tracker(params);
  for (int k = 0; k < 4; ++k) tracker.track(sequence.frame(k));
  ASSERT_LE(keyFrameCount(tracker), 5U);
  const orb::Frame blank = sequence.blankFrame(4);
  for (int k = 0; k < 4; ++k) tracker.track(blank);
  EXPECT_EQ(tracker.state(), orb::TrackingState::notInitialized);
}

// ---- Local mapping on its own thread ----------------------------------------------------------------------------

TEST(Threaded, TracksTheSequenceWhileLocalMappingRunsOnItsThreadAndTheMapStaysConsistent) {
  const PlaneSequence sequence;
  orb::TrackerParams params;
  params.keyFrame.maxTrackedClose = 1000000;  // a keyframe whenever there are enough untracked close points
  params.localMapping = true;
  params.threaded = true;
  orb::Tracker tracker(params);

  // The viewer's side: a reader that takes the shared lock all the time while tracking and mapping write.
  std::atomic<bool> readerRuns{true};
  std::atomic<int> violations{0};
  std::atomic<int> reads{0};
  std::thread reader([&] {
    while (readerRuns.load()) {
      tracker.map().read([&](const orb::Map& map) {
        if (!map.invariantViolations().empty()) violations.fetch_add(1);
        reads.fetch_add(1);
      });
      std::this_thread::yield();
    }
  });

  constexpr int kFrames = 14;
  for (int k = 0; k < kFrames; ++k) {
    const orb::TrackingResult result = tracker.track(sequence.frame(k, 0.02));
    ASSERT_EQ(result.state, orb::TrackingState::ok) << "frame " << k;
    EXPECT_NEAR(result.tcw.inverse().translation().x(), 0.02 * k, 0.03) << "frame " << k;
  }
  tracker.finish();
  readerRuns = false;
  reader.join();

  EXPECT_EQ(violations.load(), 0);
  EXPECT_GT(reads.load(), 0);
  tracker.map().read([](const orb::Map& map) {
    const std::vector<std::string> broken = map.invariantViolations();
    EXPECT_TRUE(broken.empty()) << (broken.empty() ? std::string{} : broken.front());
    EXPECT_GE(map.keyFrames().size(), 3U);
    EXPECT_GT(map.mapPoints().size(), 100U);
  });
}

TEST(Threaded, FinishWaitsForTheQueueAndSingleThreadModeHasNothingToWaitFor) {
  const PlaneSequence sequence;
  orb::TrackerParams params;
  params.keyFrame.maxTrackedClose = 1000000;
  params.localMapping = true;
  orb::Tracker single(params);  // `finish` is a no-op without the thread
  single.track(sequence.frame(0));
  single.finish();

  params.threaded = true;
  orb::Tracker tracker(params);
  for (int k = 0; k < 6; ++k) tracker.track(sequence.frame(k, 0.02));
  tracker.finish();
  tracker.map().read([](const orb::Map& map) { EXPECT_TRUE(map.invariantViolations().empty()); });
}

TEST(Threaded, FlagWithoutLocalMappingDoesNothingAndLoopClosingIsSwitchedOff) {
  const PlaneSequence sequence;
  orb::TrackerParams params;
  params.threaded = true;  // no localMapping: nothing to put on a thread
  orb::Tracker tracker(params);
  EXPECT_EQ(tracker.track(sequence.frame(0)).state, orb::TrackingState::ok);
  tracker.finish();

  params.localMapping = true;
  params.loopClosing = true;  // ignored in threaded mode (needs a vocabulary anyway)
  orb::Tracker threaded(params);
  EXPECT_EQ(threaded.track(sequence.frame(0)).state, orb::TrackingState::ok);
  threaded.finish();
}

#include "tracking/tracker.hpp"

#include "features/orb_extractor.hpp"
#include "test_images.hpp"
#include "tracking/motion_model.hpp"
#include "tracking/vo_map.hpp"

#include <gtest/gtest.h>
#include <opencv2/core.hpp>
#include <sophus/se3.hpp>

#include <Eigen/Core>
#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <vector>

namespace {

constexpr int kWidth = 752;
constexpr int kHeight = 480;

orb::StereoCamera euroc() { return {.fx = 435.2047, .fy = 435.2047, .cx = 367.4517, .cy = 252.2009, .bf = 47.9064}; }

std::array<std::uint8_t, orb::kDescriptorBytes> descriptorFilledWith(std::uint8_t value) {
  std::array<std::uint8_t, orb::kDescriptorBytes> d{};
  d.fill(value);
  return d;
}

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

// ---- VO map ------------------------------------------------------------------------------------------------------

TEST(VoMap, AddRefreshAndRemoveKeepTheArraysInStep) {
  orb::VoMap map;
  for (int i = 0; i < 5; ++i) {
    const auto d = descriptorFilledWith(static_cast<std::uint8_t>(i));
    orb::addPoint(map, Eigen::Vector3d(i, 0.0, 1.0), d.data(), i, static_cast<float>(10 * i),
                  static_cast<std::uint64_t>(i));
  }
  ASSERT_EQ(map.size(), 5U);
  ASSERT_EQ(map.descriptors.size(), 5U * orb::kDescriptorBytes);

  const auto fresh = descriptorFilledWith(99);
  orb::refreshPoint(map, 1, fresh.data(), 7, 77.0F, 10);
  EXPECT_EQ(map.descriptors[orb::kDescriptorBytes], 99);
  EXPECT_EQ(map.levels[1], 7);
  EXPECT_EQ(map.lastObservedFrame[1], 10U);

  // Points observed before frame 3 go: points 0 and 2 (point 1 was refreshed to frame 10).
  EXPECT_EQ(orb::removeUnobservedBefore(map, 3), 2U);
  ASSERT_EQ(map.size(), 3U);
  EXPECT_EQ(map.positions[0].x(), 1.0);  // old point 1, order kept
  EXPECT_EQ(map.positions[1].x(), 3.0);
  EXPECT_EQ(map.positions[2].x(), 4.0);
  EXPECT_EQ(map.descriptors.size(), 3U * orb::kDescriptorBytes);
  EXPECT_EQ(map.descriptors[0], 99);
  EXPECT_EQ(map.descriptors[orb::kDescriptorBytes], 3);
  EXPECT_EQ(map.descriptors[2U * orb::kDescriptorBytes], 4);
  EXPECT_EQ(map.levels[1], 3);
  EXPECT_EQ(map.angles[2], 40.0F);
}

TEST(Tracking, InitializationCreatesOnePointPerStereoKeypointInTheWorldFrame) {
  const orb::Frame frame = handMadeFrame({2.0F, -1.0F, 4.0F, 5.0F, -1.0F, 3.0F});
  const Sophus::SE3d tcw(Sophus::SO3d::exp(Eigen::Vector3d(0.0, 0.1, 0.0)), Eigen::Vector3d(0.5, 0.0, 0.0));

  orb::VoMap map;
  orb::TrackerParams params;
  params.minInitPoints = 4;
  ASSERT_TRUE(orb::initializeFromStereoFrame(map, frame, tcw, 1, params));
  ASSERT_EQ(map.size(), 4U);
  // Each world point projects back to its keypoint and has the stereo depth in the camera frame.
  const std::array<std::size_t, 4> keypoints = {0, 2, 3, 5};
  for (std::size_t i = 0; i < 4; ++i) {
    const Eigen::Vector3d pointCam = tcw * map.positions[i];
    EXPECT_NEAR(pointCam.z(), frame.depth[keypoints[i]], 1e-5);
    const Eigen::Vector2d uv = frame.camera.project(pointCam);
    EXPECT_NEAR(uv.x(), frame.keypoints[keypoints[i]].pt.x, 1e-3);
    EXPECT_NEAR(uv.y(), frame.keypoints[keypoints[i]].pt.y, 1e-3);
    EXPECT_EQ(map.levels[i], frame.keypoints[keypoints[i]].octave);
    EXPECT_EQ(map.lastObservedFrame[i], 1U);
    EXPECT_EQ(map.descriptors[i * orb::kDescriptorBytes], static_cast<std::uint8_t>(keypoints[i]));
  }

  params.minInitPoints = 5;  // only 4 keypoints have depth
  EXPECT_FALSE(orb::initializeFromStereoFrame(map, frame, tcw, 1, params));
  EXPECT_TRUE(map.empty());
}

TEST(Tracking, NewPointsAreTheNearestFreeKeypointsAndFarOnesOnlyFillUpToTheMinimum) {
  // Keypoint depths [m]; thDepth = 35 * 0.11 = 3.85 m. Keypoint 1 has no depth, keypoint 3 is "taken".
  const orb::Frame frame = handMadeFrame({3.0F, -1.0F, 1.0F, 2.0F, 6.0F, 8.0F, 2.5F});
  std::vector<bool> taken(frame.keypoints.size(), false);
  taken[3] = true;

  orb::VoMap map;
  // minNewPoints = 2: the close points 2 (1 m), 6 (2.5 m), 0 (3 m) are all added even though that is more than 2; the
  // far point 4 (6 m) would be the 4th, and the minimum is reached: stop.
  EXPECT_EQ(orb::addNewPoints(map, frame, Sophus::SE3d(), taken, 7, 2), 3U);
  ASSERT_EQ(map.size(), 3U);
  EXPECT_NEAR(map.positions[0].z(), 1.0, 1e-6);
  EXPECT_NEAR(map.positions[1].z(), 2.5, 1e-6);
  EXPECT_NEAR(map.positions[2].z(), 3.0, 1e-6);

  // minNewPoints = 4: after the three close ones the far ones 4 and 5 are added until 4 points exist, then the
  // next far one stops.
  orb::VoMap more;
  EXPECT_EQ(orb::addNewPoints(more, frame, Sophus::SE3d(), taken, 7, 4), 4U);
  EXPECT_NEAR(more.positions[3].z(), 6.0, 1e-6);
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

TEST(Tracker, FirstFrameInitializesTheMapAtTheIdentity) {
  const PlaneSequence sequence;
  orb::Tracker tracker;
  EXPECT_EQ(tracker.state(), orb::TrackingState::notInitialized);
  const orb::TrackingResult result = tracker.track(sequence.frame(0));
  EXPECT_EQ(result.state, orb::TrackingState::ok);
  EXPECT_LT(result.tcw.log().norm(), 1e-12);
  EXPECT_GT(tracker.map().size(), 100U);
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
  EXPECT_TRUE(tracker.map().empty());

  // The next textured frame initializes the map at the last good pose, so the trajectory continues from there.
  const orb::TrackingResult restarted = tracker.track(sequence.frame(20));
  EXPECT_EQ(restarted.state, orb::TrackingState::ok);
  EXPECT_EQ((restarted.tcw.matrix() - last.tcw.matrix()).norm(), 0.0);
  EXPECT_GT(tracker.map().size(), 100U);
}

TEST(Tracker, BlankFirstFrameStaysNotInitialized) {
  const PlaneSequence sequence;
  orb::Tracker tracker;
  const orb::TrackingResult result = tracker.track(sequence.blankFrame(0));
  EXPECT_EQ(result.state, orb::TrackingState::notInitialized);
  EXPECT_TRUE(tracker.map().empty());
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

  orb::Frame broken = sequence.frame(1);
  ASSERT_GT(broken.keypoints.size(), 10U);
  broken.uRight.resize(broken.keypoints.size() / 2);
  const orb::TrackAttempt attempt = orb::trackWithLastPose(tracker.map(), broken, Sophus::SE3d());
  EXPECT_FALSE(attempt.success);
  EXPECT_EQ(attempt.numInliers, 0);
  EXPECT_EQ(attempt.tcw.matrix(), Sophus::SE3d().matrix());
}

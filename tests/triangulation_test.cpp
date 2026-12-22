// Triangulation of new map points on synthetic stereo-camera data: two keyframes see seed points (already in the map,
// they make the keyframes covisible) and new points (only keypoints, to be triangulated).
#include "mapping/triangulation.hpp"

#include "core/stereo_camera.hpp"
#include "features/brief_pattern.hpp"
#include "map/keyframe.hpp"
#include "map/map.hpp"

#include <gtest/gtest.h>
#include <opencv2/core/hal/interface.h>
#include <opencv2/core/mat.hpp>
#include <opencv2/core/types.hpp>
#include <sophus/se3.hpp>

#include <Eigen/Core>
#include <cstddef>
#include <cstdint>
#include <random>
#include <utility>
#include <vector>

namespace orb {
namespace {

constexpr std::uint32_t kNumSeeds = 20;  // observed by both keyframes: they become covisible (>= 15 shared points)
constexpr std::uint32_t kNumNew = 25;
constexpr std::uint32_t kNumKeypoints = kNumSeeds + kNumNew;
constexpr std::uint32_t kPermuteStep = 7;  // keyframe B stores point i at (i * 7 + 3) % 45: a permutation
constexpr std::uint32_t kPermuteShift = 3;
constexpr double kFocal = 435.0;
constexpr double kCenterU = 367.0;
constexpr double kCenterV = 252.0;
constexpr double kBaselineFocal = 47.9;  // stereo baseline 0.11 m
constexpr double kFarOffset = 0.5;       // camera B is 0.5 m to the right of camera A
constexpr double kNearOffset = 0.05;     // closer than the stereo baseline
constexpr double kTinyOffset = 0.002;
constexpr double kTinyBaselineFocal = 0.4;  // stereo baseline 0.9 mm
constexpr double kXMax = 2.0;
constexpr double kZMin = 3.0;
constexpr double kZMax = 8.0;
constexpr float kScaleStep = 1.2F;
constexpr float kScaleStep2 = 1.44F;
constexpr int kOctave = 1;
constexpr int kSeed = 11;
constexpr int kMaxByte = 255;
constexpr float kOffEpipolarPx = 30.0F;
constexpr std::uint32_t kBrokenPoint = kNumSeeds + 4;
constexpr double kPositionTolerance = 1e-3;
constexpr float kOddAngle = 90.0F;  // degrees: one keypoint turned against all the others

Sophus::SE3d cameraAt(double offsetX) { return {Sophus::SO3d(), Eigen::Vector3d(-offsetX, 0.0, 0.0)}; }

StereoCamera makeCamera(double baselineFocal) {
  return {.fx = kFocal, .fy = kFocal, .cx = kCenterU, .cy = kCenterV, .bf = baselineFocal};
}

std::uint32_t slotInB(std::uint32_t point) { return ((point * kPermuteStep) + kPermuteShift) % kNumKeypoints; }

struct World final {
  Map map;
  KeyFrameId keyFrameA;
  KeyFrameId keyFrameB;
  std::vector<Eigen::Vector3d> truePoints;
};

KeyFrame emptyKeyFrame(const Sophus::SE3d& tcw, double baselineFocal) {
  KeyFrame keyFrame;
  keyFrame.tcw = tcw;
  keyFrame.camera = makeCamera(baselineFocal);
  keyFrame.scaleFactors = {1.0F, kScaleStep, kScaleStep2};
  keyFrame.descriptors = cv::Mat::zeros(static_cast<int>(kNumKeypoints), kDescriptorBytes, CV_8UC1);
  keyFrame.keypoints.resize(kNumKeypoints);
  keyFrame.uRight.assign(kNumKeypoints, -1.0F);
  keyFrame.depth.assign(kNumKeypoints, -1.0F);
  return keyFrame;
}

void observe(KeyFrame& keyFrame, std::uint32_t slot, const Eigen::Vector3d& pointW,
             const std::vector<std::uint8_t>& descriptor, bool stereo) {
  const Eigen::Vector3d pointCam = keyFrame.tcw * pointW;
  const Eigen::Vector2d pixel = keyFrame.camera.project(pointCam);
  cv::KeyPoint& keypoint = keyFrame.keypoints.at(slot);
  keypoint.pt = {static_cast<float>(pixel.x()), static_cast<float>(pixel.y())};
  keypoint.octave = kOctave;
  for (int byte = 0; byte < kDescriptorBytes; ++byte) {
    keyFrame.descriptors.at<std::uint8_t>(static_cast<int>(slot), byte) = descriptor.at(static_cast<std::size_t>(byte));
  }
  if (stereo) {
    keyFrame.uRight.at(slot) = static_cast<float>(pixel.x() - (kBaselineFocal / pointCam.z()));
    keyFrame.depth.at(slot) = static_cast<float>(pointCam.z());
  }
}

// Keyframe A at the origin (keypoint i = point i), keyframe B at `offsetB` (keypoint order permuted). Seeds are map
// points seen by both; new points have keypoints only. With `breakOne`, B's keypoint of one new point sits 30 px off
// its epipolar line.
World makeWorld(double offsetB, bool stereo, bool breakOne = false, double baselineFocal = kBaselineFocal,
                bool rotateOne = false) {
  std::mt19937 rng(kSeed);  // NOLINT(bugprone-random-generator-seed): deterministic tests
  std::uniform_real_distribution<double> distX(0.0, kXMax);
  std::uniform_real_distribution<double> distY(-1.0, 1.0);
  std::uniform_real_distribution<double> distZ(kZMin, kZMax);
  std::uniform_int_distribution<int> distByte(0, kMaxByte);

  World world;
  KeyFrame frameA = emptyKeyFrame(cameraAt(0.0), baselineFocal);
  KeyFrame frameB = emptyKeyFrame(cameraAt(offsetB), baselineFocal);
  for (std::uint32_t i = 0; i < kNumKeypoints; ++i) {
    const Eigen::Vector3d pointW(distX(rng), distY(rng), distZ(rng));
    world.truePoints.push_back(pointW);
    std::vector<std::uint8_t> descriptor(kDescriptorBytes);
    for (std::uint8_t& byte : descriptor) {
      byte = static_cast<std::uint8_t>(distByte(rng));
    }
    observe(frameA, i, pointW, descriptor, stereo);
    observe(frameB, slotInB(i), pointW, descriptor, stereo);
    if (breakOne && i == kBrokenPoint) {
      frameB.keypoints.at(slotInB(i)).pt.y += kOffEpipolarPx;
    }
    if (rotateOne && i == kBrokenPoint) {
      frameB.keypoints.at(slotInB(i)).angle = kOddAngle;
    }
  }
  world.keyFrameA = world.map.addKeyFrame(std::move(frameA));
  world.keyFrameB = world.map.addKeyFrame(std::move(frameB));
  for (std::uint32_t i = 0; i < kNumSeeds; ++i) {
    const MapPointId point = world.map.addMapPoint(world.truePoints.at(i), world.keyFrameA, i);
    world.map.addObservation(point, world.keyFrameB, slotInB(i));
    world.map.updateMapPoint(point);
  }
  world.map.updateCovisibility(world.keyFrameA);
  return world;
}

class TriangulationTest : public ::testing::TestWithParam<bool> {};

TEST_P(TriangulationTest, RecoversKnownPoints) {
  const World world = makeWorld(kFarOffset, GetParam());
  const std::vector<NewPointCandidate> candidates = triangulateNewPoints(world.map, world.keyFrameA);
  ASSERT_EQ(candidates.size(), kNumNew);
  for (const NewPointCandidate& candidate : candidates) {
    ASSERT_GE(candidate.keypointA, kNumSeeds);
    EXPECT_EQ(candidate.keypointB, slotInB(candidate.keypointA));
    EXPECT_LT((candidate.positionW - world.truePoints.at(candidate.keypointA)).norm(), kPositionTolerance);
  }
}

TEST_P(TriangulationTest, CandidatesNameBothKeyFrames) {
  const World world = makeWorld(kFarOffset, GetParam());
  for (const NewPointCandidate& candidate : triangulateNewPoints(world.map, world.keyFrameA)) {
    EXPECT_EQ(candidate.keyFrameA, world.keyFrameA);
    EXPECT_EQ(candidate.keyFrameB, world.keyFrameB);
  }
}

TEST_P(TriangulationTest, ApplyCreatesPointsAndKeepsInvariants) {
  World world = makeWorld(kFarOffset, GetParam());
  const auto candidates = triangulateNewPoints(world.map, world.keyFrameA);
  const TriangulationStats stats = applyNewPoints(world.map, world.keyFrameA, candidates);
  EXPECT_EQ(stats.pointsCreated, static_cast<int>(kNumNew));
  EXPECT_EQ(stats.candidatesSkipped, 0);
  EXPECT_EQ(world.map.mapPoints().size(), kNumKeypoints);
  EXPECT_TRUE(world.map.invariantViolations().empty());
  // A second run finds nothing: every keypoint has its point.
  EXPECT_TRUE(triangulateNewPoints(world.map, world.keyFrameA).empty());
}

void expectNewPoint(const World& world, const KeyFrame& frameA, std::uint32_t keypoint) {
  const MapPoint* point = world.map.mapPoint(frameA.points.at(keypoint));
  ASSERT_NE(point, nullptr);
  EXPECT_EQ(point->observations.size(), 2U);
  EXPECT_LT((point->positionW - world.truePoints.at(keypoint)).norm(), kPositionTolerance);
  EXPECT_GT(point->maxDistance, 0.0);
}

TEST_P(TriangulationTest, AppliedPointsHaveBothObservationsAndTruePosition) {
  World world = makeWorld(kFarOffset, GetParam());
  applyNewPoints(world.map, world.keyFrameA, triangulateNewPoints(world.map, world.keyFrameA));
  const KeyFrame* frameA = world.map.keyFrame(world.keyFrameA);
  ASSERT_NE(frameA, nullptr);
  for (std::uint32_t i = kNumSeeds; i < kNumKeypoints; ++i) {
    expectNewPoint(world, *frameA, i);
  }
}

TEST_P(TriangulationTest, AppliedPointsUpdateCovisibility) {
  World world = makeWorld(kFarOffset, GetParam());
  applyNewPoints(world.map, world.keyFrameA, triangulateNewPoints(world.map, world.keyFrameA));
  const KeyFrame* frameA = world.map.keyFrame(world.keyFrameA);
  ASSERT_NE(frameA, nullptr);
  // Both keyframes see every point now: the covisibility edge carries all of them.
  ASSERT_EQ(frameA->covisibility.size(), 1U);
  EXPECT_EQ(frameA->covisibility.front().weight, static_cast<int>(kNumKeypoints));
}

INSTANTIATE_TEST_SUITE_P(MonoAndStereo, TriangulationTest, ::testing::Bool());

TEST(Triangulation, SkipsNeighborCloserThanStereoBaseline) {
  const World world = makeWorld(kNearOffset, false);
  EXPECT_TRUE(triangulateNewPoints(world.map, world.keyFrameA).empty());
}

TEST(Triangulation, RejectsPairOffTheEpipolarLine) {
  const World world = makeWorld(kFarOffset, false, true);
  const auto candidates = triangulateNewPoints(world.map, world.keyFrameA);
  EXPECT_EQ(candidates.size(), kNumNew - 1);
  for (const NewPointCandidate& candidate : candidates) {
    EXPECT_NE(candidate.keypointA, kBrokenPoint);
  }
}

TEST(Triangulation, RejectsPairWhoseOrientationDisagreesWithTheOthers) {
  // Every keypoint has angle 0 except one in keyframe B: its pair is in a lone orientation bin and goes.
  const World world = makeWorld(kFarOffset, false, false, kBaselineFocal, true);
  const auto candidates = triangulateNewPoints(world.map, world.keyFrameA);
  EXPECT_EQ(candidates.size(), kNumNew - 1);
  for (const NewPointCandidate& candidate : candidates) {
    EXPECT_NE(candidate.keypointA, kBrokenPoint);
  }
  // With the filter off the pair is kept.
  TriangulationParams params;
  params.orientationBins = 0;
  EXPECT_EQ(triangulateNewPoints(world.map, world.keyFrameA, params).size(), kNumNew);
}

TEST(Triangulation, RejectsLowParallaxMonoPair) {
  // 2 mm between the cameras at 3..8 m: the rays are nearly parallel (cos > 0.9998) and there are no stereo keypoints
  // to fall back on. The stereo baseline is made tiny so that the baseline filter does not skip the neighbor first.
  const World world = makeWorld(kTinyOffset, false, false, kTinyBaselineFocal);
  const auto candidates = triangulateNewPoints(world.map, world.keyFrameA);
  EXPECT_TRUE(candidates.empty());
}

TEST(Triangulation, StaleCurrentGivesNothing) {
  World world = makeWorld(kFarOffset, false);
  const KeyFrameId stale = world.keyFrameB;
  world.map.clear();
  EXPECT_TRUE(triangulateNewPoints(world.map, stale).empty());
}

TEST(Triangulation, ApplySkipsKeypointsThatGotAPointMeanwhile) {
  World world = makeWorld(kFarOffset, false);
  const auto candidates = triangulateNewPoints(world.map, world.keyFrameA);
  ASSERT_EQ(candidates.size(), kNumNew);
  // Someone else claims the first candidate's keypoint in B.
  const NewPointCandidate& first = candidates.front();
  ASSERT_TRUE(world.map.addMapPoint(first.positionW, world.keyFrameB, first.keypointB).valid());
  const TriangulationStats stats = applyNewPoints(world.map, world.keyFrameA, candidates);
  EXPECT_EQ(stats.pointsCreated, static_cast<int>(kNumNew) - 1);
  EXPECT_EQ(stats.candidatesSkipped, 1);
  EXPECT_TRUE(world.map.invariantViolations().empty());
}

}  // namespace
}  // namespace orb

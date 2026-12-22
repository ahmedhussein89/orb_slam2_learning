// Local BA adapter: selection of local and fixed keyframes from a real Map, and write-back of the result.
#include "mapping/local_ba_adapter.hpp"

#include "core/stereo_camera.hpp"
#include "features/brief_pattern.hpp"
#include "map/keyframe.hpp"
#include "map/map.hpp"
#include "optim/local_ba.hpp"

#include <gtest/gtest.h>
#include <opencv2/core/hal/interface.h>
#include <opencv2/core/mat.hpp>
#include <opencv2/core/types.hpp>
#include <sophus/se3.hpp>

#include <Eigen/Core>
#include <array>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <optional>
#include <random>
#include <utility>
#include <vector>

namespace orb {
namespace {

constexpr int kNumKeyFrames = 4;
constexpr std::uint32_t kPointsA = 30;  // seen by keyframes 0, 1, 2
constexpr std::uint32_t kPointsB = 12;  // seen by keyframes 2, 3
constexpr std::uint32_t kKeypoints = kPointsA + kPointsB;
constexpr int kLastKeyFrameOfA = 2;
constexpr int kFirstKeyFrameOfB = 2;
constexpr int kLastKeyFrameOfB = 3;
constexpr int kWrongPoseKeyFrame = 2;
constexpr int kNumOctaves = 3;
constexpr int kSeed = 7;
constexpr double kFocal = 435.0;
constexpr double kCenterU = 367.0;
constexpr double kCenterV = 252.0;
constexpr double kBaselineFocal = 47.9;
constexpr double kKeyFrameSpacing = 0.4;
constexpr double kXMax = 2.0;
constexpr double kZMin = 3.0;
constexpr double kZMax = 8.0;
constexpr float kScaleStep = 1.2F;
constexpr float kScaleStep2 = 1.44F;
constexpr float kCorruptionPx = 60.0F;
constexpr double kPointNoiseXy = 0.05;
constexpr double kPointNoiseZ = 0.1;
constexpr double kRecoveryFactor = 0.3;
constexpr int kPoseDof = 6;
constexpr double kWrongRotX = 0.05;
constexpr double kWrongRotY = -0.03;
constexpr double kWrongRotZ = 0.02;
constexpr double kWrongTransX = 0.01;
constexpr double kWrongTransZ = -0.01;

Sophus::SE3d cameraAt(double offsetX) { return {Sophus::SO3d(), Eigen::Vector3d(-offsetX, 0.0, 0.0)}; }

StereoCamera makeCamera() { return {.fx = kFocal, .fy = kFocal, .cx = kCenterU, .cy = kCenterV, .bf = kBaselineFocal}; }

// A keyframe whose keypoints are filled in later (see `project`).
KeyFrame emptyKeyFrame(const Sophus::SE3d& tcw) {
  KeyFrame keyFrame;
  keyFrame.tcw = tcw;
  keyFrame.camera = makeCamera();
  keyFrame.scaleFactors = {1.0F, kScaleStep, kScaleStep2};
  keyFrame.descriptors = cv::Mat::zeros(static_cast<int>(kKeypoints), static_cast<int>(kDescriptorBytes), CV_8UC1);
  keyFrame.keypoints.resize(kKeypoints);
  keyFrame.uRight.assign(kKeypoints, -1.0F);
  keyFrame.depth.assign(kKeypoints, -1.0F);
  return keyFrame;
}

struct World final {
  Map map;
  std::array<KeyFrameId, kNumKeyFrames> keyFrames;
  std::array<Sophus::SE3d, kNumKeyFrames> truePoses;
  std::vector<MapPointId> points;
  std::vector<Eigen::Vector3d> truePoints;
};

// Keyframes 0..3 along x. Points A: keyframes 0, 1, 2 (keypoint i). Points B: keyframes 2, 3. Observations are exact
// projections of the true points; the map then gets a wrong pose for keyframe 2 and wrong point positions.
World makeWorld(bool corruptOneObservation = false) {
  std::mt19937 rng(kSeed);  // NOLINT(bugprone-random-generator-seed): deterministic tests
  std::uniform_real_distribution<double> distX(0.0, kXMax);
  std::uniform_real_distribution<double> distY(-1.0, 1.0);
  std::uniform_real_distribution<double> distZ(kZMin, kZMax);
  std::normal_distribution<double> unit(0.0, 1.0);
  World world;
  std::array<KeyFrame, kNumKeyFrames> frames;
  for (int k = 0; k < kNumKeyFrames; ++k) {
    world.truePoses.at(static_cast<std::size_t>(k)) = cameraAt(kKeyFrameSpacing * k);
    frames.at(static_cast<std::size_t>(k)) = emptyKeyFrame(world.truePoses.at(static_cast<std::size_t>(k)));
  }
  for (std::uint32_t i = 0; i < kKeypoints; ++i) {
    const Eigen::Vector3d pointW(distX(rng), distY(rng), distZ(rng));
    world.truePoints.push_back(pointW);
    const int first = i < kPointsA ? 0 : kFirstKeyFrameOfB;
    const int last = i < kPointsA ? kLastKeyFrameOfA : kLastKeyFrameOfB;
    for (int k = first; k <= last; ++k) {
      KeyFrame& frame = frames.at(static_cast<std::size_t>(k));
      const Eigen::Vector3d pointCam = world.truePoses.at(static_cast<std::size_t>(k)) * pointW;
      const double pixelU = ((kFocal * pointCam.x() / pointCam.z()) + kCenterU);
      const double pixelV = ((kFocal * pointCam.y() / pointCam.z()) + kCenterV);
      cv::KeyPoint& keypoint = frame.keypoints.at(i);
      keypoint.pt = {static_cast<float>(pixelU), static_cast<float>(pixelV)};
      keypoint.octave = static_cast<int>(i % kNumOctaves);
      // Optionally: the first point seen by keyframe 0 is off by 60 px in u.
      if (corruptOneObservation && k == 0 && i == 0) {
        keypoint.pt.x += kCorruptionPx;
      }
      frame.uRight.at(i) = static_cast<float>(pixelU - (kBaselineFocal / pointCam.z()));
    }
  }
  for (int k = 0; k < kNumKeyFrames; ++k) {
    KeyFrame frame = std::move(frames.at(static_cast<std::size_t>(k)));
    // Keyframe 2 starts with a wrong pose.
    if (k == kWrongPoseKeyFrame) {
      Eigen::Matrix<double, kPoseDof, 1> perturbation;
      perturbation << kWrongRotX, kWrongRotY, kWrongRotZ, kWrongTransX, 0.0, kWrongTransZ;
      frame.tcw = Sophus::SE3d::exp(perturbation) * frame.tcw;
    }
    world.keyFrames.at(static_cast<std::size_t>(k)) = world.map.addKeyFrame(std::move(frame));
  }
  for (std::uint32_t i = 0; i < kKeypoints; ++i) {
    const int first = i < kPointsA ? 0 : kFirstKeyFrameOfB;
    const int last = i < kPointsA ? kLastKeyFrameOfA : kLastKeyFrameOfB;
    const Eigen::Vector3d wrong =
        world.truePoints.at(i) +
        Eigen::Vector3d(kPointNoiseXy * unit(rng), kPointNoiseXy * unit(rng), kPointNoiseZ * unit(rng));
    const MapPointId point = world.map.addMapPoint(wrong, world.keyFrames.at(static_cast<std::size_t>(first)), i);
    for (int k = first + 1; k <= last; ++k) {
      world.map.addObservation(point, world.keyFrames.at(static_cast<std::size_t>(k)), i);
    }
    world.points.push_back(point);
  }
  for (const KeyFrameId keyFrame : world.keyFrames) {
    world.map.updateCovisibility(keyFrame);
  }
  return world;
}

double poseError(const Map& map, KeyFrameId handle, const Sophus::SE3d& truth) {
  const auto* kf = map.keyFrame(handle);
  if (kf == nullptr) {
    return std::numeric_limits<double>::infinity();
  }
  return (kf->tcw.translation() - truth.translation()).norm();
}

}  // namespace

// gtest macros expand to branches and inflate the complexity count.
// NOLINTNEXTLINE(readability-function-cognitive-complexity)
TEST(LocalBaAdapter, SelectsLocalAndFixedKeyFrames) {
  const World world = makeWorld();
  ASSERT_TRUE(world.map.invariantViolations().empty());
  // Current = keyframe 1: covisible with 0 (30 shared points) and 2 (30); keyframe 3 only shares 12 points with 2.
  const std::optional<LocalBaInput> maybeInput = buildLocalBaInput(world.map, world.keyFrames.at(1));
  if (!maybeInput.has_value()) {
    FAIL() << "no local BA input";
  }
  const LocalBaInput& input = *maybeInput;
  ASSERT_EQ(input.keyFrames.size(), 4U);
  EXPECT_EQ(input.keyFrames.front(), world.keyFrames.at(1));  // current first
  EXPECT_EQ(input.points.size(), kKeypoints);
  for (std::size_t k = 0; k < input.keyFrames.size(); ++k) {
    const bool isOldest = input.keyFrames.at(k) == world.keyFrames.at(0);
    const bool isOutside = input.keyFrames.at(k) == world.keyFrames.at(3);
    EXPECT_EQ(input.problem.keyFrames.at(k).fixed, isOldest || isOutside) << "slot " << k;
  }
  EXPECT_EQ(input.problem.observations.size(), (3U * kPointsA) + (2U * kPointsB));
  EXPECT_FALSE(buildLocalBaInput(world.map, KeyFrameId{}).has_value());
}

// gtest macros expand to branches and inflate the complexity count.
// NOLINTNEXTLINE(readability-function-cognitive-complexity)
TEST(LocalBaAdapter, ApplyWritesBackPosesPointsAndRemovesOutliers) {
  World world = makeWorld(/*corruptOneObservation=*/true);
  const double before = poseError(world.map, world.keyFrames.at(2), world.truePoses.at(2));
  const auto* fixedKf = world.map.keyFrame(world.keyFrames.at(3));
  ASSERT_NE(fixedKf, nullptr);
  const Sophus::SE3d fixedBefore = fixedKf->tcw;

  const MapPointId victim = world.points.front();

  const std::optional<LocalBaInput> maybeInput = buildLocalBaInput(world.map, world.keyFrames.at(1));
  if (!maybeInput.has_value()) {
    FAIL() << "no local BA input";
  }
  const LocalBaInput& input = *maybeInput;
  const optim::LocalBaResult result = optim::localBundleAdjustment(input.problem, input.camera);
  ASSERT_FALSE(result.stopped);
  ASSERT_EQ(result.outliers.size(), 1U);

  const LocalBaApplyStats stats = applyLocalBa(world.map, input, result);
  EXPECT_EQ(stats.observationsErased, 1);
  EXPECT_EQ(stats.posesUpdated, 2);  // keyframes 1 and 2
  EXPECT_EQ(stats.pointsUpdated, static_cast<int>(kKeypoints));
  EXPECT_LT(poseError(world.map, world.keyFrames.at(2), world.truePoses.at(2)), kRecoveryFactor * before);
  const auto* fixedAfter = world.map.keyFrame(world.keyFrames.at(3));
  const auto* firstKf = world.map.keyFrame(world.keyFrames.at(0));
  const auto* victimPoint = world.map.mapPoint(victim);
  ASSERT_NE(fixedAfter, nullptr);
  ASSERT_NE(firstKf, nullptr);
  ASSERT_NE(victimPoint, nullptr);
  ASSERT_FALSE(firstKf->points.empty());
  EXPECT_EQ(fixedAfter->tcw.matrix(), fixedBefore.matrix());
  EXPECT_FALSE(firstKf->points.front().valid());
  EXPECT_EQ(victimPoint->observations.size(), 2U);
  EXPECT_TRUE(world.map.invariantViolations().empty());
}

// gtest macros expand to branches and inflate the complexity count.
// NOLINTNEXTLINE(readability-function-cognitive-complexity)
TEST(LocalBaAdapter, StoppedResultAndStaleIdsChangeNothing) {
  World world = makeWorld();
  const std::optional<LocalBaInput> maybeInput = buildLocalBaInput(world.map, world.keyFrames.at(1));
  if (!maybeInput.has_value()) {
    FAIL() << "no local BA input";
  }
  const LocalBaInput& input = *maybeInput;
  const std::uint64_t revision = world.map.revision();
  optim::LocalBaResult stopped;
  stopped.stopped = true;
  EXPECT_EQ(applyLocalBa(world.map, input, stopped).posesUpdated, 0);
  EXPECT_EQ(world.map.revision(), revision);

  const optim::LocalBaResult result = optim::localBundleAdjustment(input.problem, input.camera);
  ASSERT_TRUE(world.map.eraseMapPoint(world.points.front()));  // goes stale between read and apply
  EXPECT_EQ(applyLocalBa(world.map, input, result).pointsUpdated, static_cast<int>(kKeypoints) - 1);
  EXPECT_TRUE(world.map.invariantViolations().empty());
}

}  // namespace orb

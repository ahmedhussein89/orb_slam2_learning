// Local BA tests on synthetic data: noisy poses and points converge, fixed keyframes stay, outliers are flagged,
// a stop token aborts.
#include "optim/local_ba.hpp"

#include "optim/pose_optimizer.hpp"

#include <gtest/gtest.h>
#include <sophus/se3.hpp>

#include <Eigen/Core>
#include <cstddef>
#include <cstdint>
#include <random>
#include <stop_token>
#include <vector>

namespace orb::optim {
namespace {

constexpr PinholeStereo kCam{.fx = 435.0, .fy = 435.0, .cx = 367.0, .cy = 252.0, .bf = 47.9};
constexpr int kNumKeyFrames = 5;
constexpr int kNumPoints = 80;
constexpr double kPixelNoise = 0.2;
constexpr double kKeyFrameSpacing = 0.4;
constexpr int kFirstFreeKeyFrame = 2;
constexpr int kMonoEvery = 3;
constexpr double kRotNoise = 0.04;
constexpr double kTransNoise = 0.01;
constexpr double kPointNoiseXy = 0.05;
constexpr double kPointNoiseZ = 0.1;
constexpr double kXMin = -1.5;
constexpr double kXMax = 3.0;
constexpr double kYHalf = 1.5;
constexpr double kZMin = 3.0;
constexpr double kZMax = 9.0;
constexpr double kShrinkFactor = 0.2;
constexpr double kPoseTolerance = 0.01;
constexpr double kPointTolerance = 0.03;
constexpr int kPoseDof = 6;
constexpr int kStopIteration = 1;
constexpr int kSeedConverge = 1;
constexpr int kSeedFixed = 2;
constexpr int kSeedOutlier = 3;
constexpr int kSeedBehind = 4;
constexpr int kSeedStop = 5;
constexpr int kSeedAllFixed = 6;
constexpr std::size_t kStereoPoint = 10;
constexpr std::size_t kStereoKeyFrame = 3;
constexpr std::size_t kMonoPoint = 12;
constexpr std::size_t kMonoKeyFrame = 4;
constexpr double kStereoShiftU = 40.0;
constexpr double kStereoShiftV = -30.0;
constexpr double kMonoShiftU = -35.0;
constexpr double kMonoShiftV = 25.0;
constexpr int kBehindPoint = 5;
constexpr double kBehindDepth = -4.0;
constexpr std::uint32_t kBadKeyFrame = 99;

struct Scene final {
  LocalBaProblem problem;               // noisy start state
  std::vector<Sophus::SE3d> truePoses;  // ground truth
  std::vector<Eigen::Vector3d> truePoints;
};

Sophus::SE3d cameraAt(double offsetX) { return {Sophus::SO3d(), Eigen::Vector3d(-offsetX, 0.0, 0.0)}; }

// Keyframe 0 and 1 fixed, the others and all points perturbed. Observations carry pixel noise.
Scene makeScene(unsigned seed) {
  std::mt19937 rng(seed);  // NOLINT(bugprone-random-generator-seed): deterministic tests
  std::uniform_real_distribution<double> distX(kXMin, kXMax);
  std::uniform_real_distribution<double> distY(-kYHalf, kYHalf);
  std::uniform_real_distribution<double> distZ(kZMin, kZMax);
  std::normal_distribution<double> unit(0.0, 1.0);

  Scene scene;
  scene.problem.observations.reserve(static_cast<std::size_t>(kNumKeyFrames) * kNumPoints);
  for (int k = 0; k < kNumKeyFrames; ++k) {
    const Sophus::SE3d truth = cameraAt(kKeyFrameSpacing * k);
    scene.truePoses.push_back(truth);
    Sophus::SE3d start = truth;
    if (k >= kFirstFreeKeyFrame) {  // free keyframes start off
      Eigen::Matrix<double, kPoseDof, 1> perturbation;
      perturbation << kRotNoise * unit(rng), kRotNoise * unit(rng), kRotNoise * unit(rng), kTransNoise * unit(rng),
          kTransNoise * unit(rng), kTransNoise * unit(rng);
      start = Sophus::SE3d::exp(perturbation) * truth;
    }
    scene.problem.keyFrames.push_back({.tcw = start, .fixed = k < kFirstFreeKeyFrame});
  }
  for (int i = 0; i < kNumPoints; ++i) {
    const Eigen::Vector3d pointW(distX(rng), distY(rng), distZ(rng));
    scene.truePoints.push_back(pointW);
    scene.problem.points.emplace_back(
        pointW + Eigen::Vector3d(kPointNoiseXy * unit(rng), kPointNoiseXy * unit(rng), kPointNoiseZ * unit(rng)));
    for (int k = 0; k < kNumKeyFrames; ++k) {
      const Eigen::Vector3d pointCam = scene.truePoses.at(static_cast<std::size_t>(k)) * pointW;
      BaObservation obs;
      obs.keyFrame = static_cast<std::uint32_t>(k);
      obs.point = static_cast<std::uint32_t>(i);
      const double pixelU = ((kCam.fx * pointCam.x()) / pointCam.z()) + kCam.cx;
      const double pixelV = ((kCam.fy * pointCam.y()) / pointCam.z()) + kCam.cy;
      obs.uv = {pixelU + (kPixelNoise * unit(rng)), pixelV + (kPixelNoise * unit(rng))};
      // Every third observation is mono.
      obs.uRight = (i % kMonoEvery == 0) ? -1.0 : pixelU - (kCam.bf / pointCam.z()) + (kPixelNoise * unit(rng));
      scene.problem.observations.push_back(obs);
    }
  }
  return scene;
}

double meanPoseError(const std::vector<Sophus::SE3d>& poses, const std::vector<Sophus::SE3d>& truth) {
  double sum = 0.0;
  for (std::size_t i = 0; i < poses.size(); ++i) {
    sum += (poses.at(i).translation() - truth.at(i).translation()).norm();
  }
  return sum / static_cast<double>(poses.size());
}

double meanPointError(const std::vector<Eigen::Vector3d>& points, const std::vector<Eigen::Vector3d>& truth) {
  double sum = 0.0;
  for (std::size_t i = 0; i < points.size(); ++i) {
    sum += (points.at(i) - truth.at(i)).norm();
  }
  return sum / static_cast<double>(points.size());
}

}  // namespace

// gtest macros expand to branches and inflate the complexity count.
// NOLINTNEXTLINE(readability-function-cognitive-complexity)
TEST(LocalBa, NoisyPosesAndPointsConvergeToGroundTruth) {
  const Scene scene = makeScene(kSeedConverge);
  std::vector<Sophus::SE3d> startPoses;
  startPoses.reserve(scene.problem.keyFrames.size());
  for (const BaKeyFrame& keyFrame : scene.problem.keyFrames) {
    startPoses.push_back(keyFrame.tcw);
  }
  const double poseBefore = meanPoseError(startPoses, scene.truePoses);
  const double pointBefore = meanPointError(scene.problem.points, scene.truePoints);

  const LocalBaResult result = localBundleAdjustment(scene.problem, kCam);

  EXPECT_FALSE(result.stopped);
  EXPECT_TRUE(result.outliers.empty());
  EXPECT_EQ(result.numInliers, kNumKeyFrames * kNumPoints);
  const double poseAfter = meanPoseError(result.poses, scene.truePoses);
  const double pointAfter = meanPointError(result.points, scene.truePoints);
  EXPECT_LT(poseAfter, kShrinkFactor * poseBefore);
  EXPECT_LT(pointAfter, kShrinkFactor * pointBefore);
  EXPECT_LT(poseAfter, kPoseTolerance);
  EXPECT_LT(pointAfter, kPointTolerance);
}

TEST(LocalBa, FixedKeyFramesDoNotMove) {
  const Scene scene = makeScene(kSeedFixed);
  const LocalBaResult result = localBundleAdjustment(scene.problem, kCam);
  for (std::size_t k = 0; k < scene.problem.keyFrames.size(); ++k) {
    if (scene.problem.keyFrames.at(k).fixed) {
      EXPECT_EQ(result.poses.at(k).matrix(), scene.problem.keyFrames.at(k).tcw.matrix()) << "keyframe " << k;
    } else {
      EXPECT_NE(result.poses.at(k).matrix(), scene.problem.keyFrames.at(k).tcw.matrix()) << "keyframe " << k;
    }
  }
}

TEST(LocalBa, GrossOutlierObservationIsFlagged) {
  Scene scene = makeScene(kSeedOutlier);
  // Observation of point 10 in keyframe 3 (stereo) and of point 12 in keyframe 4 (mono) are off by tens of pixels.
  const auto indexOf = [](std::size_t point, std::size_t keyFrame) {
    return (point * static_cast<std::size_t>(kNumKeyFrames)) + keyFrame;
  };
  scene.problem.observations.at(indexOf(kStereoPoint, kStereoKeyFrame)).uv +=
      Eigen::Vector2d(kStereoShiftU, kStereoShiftV);
  scene.problem.observations.at(indexOf(kMonoPoint, kMonoKeyFrame)).uv += Eigen::Vector2d(kMonoShiftU, kMonoShiftV);

  const LocalBaResult result = localBundleAdjustment(scene.problem, kCam);

  const std::vector<std::uint32_t> expected{static_cast<std::uint32_t>(indexOf(kStereoPoint, kStereoKeyFrame)),
                                            static_cast<std::uint32_t>(indexOf(kMonoPoint, kMonoKeyFrame))};
  EXPECT_EQ(result.outliers, expected);
  EXPECT_EQ(result.numInliers, (kNumKeyFrames * kNumPoints) - 2);
  EXPECT_LT(meanPointError(result.points, scene.truePoints), kPointTolerance);
}

TEST(LocalBa, ObservationBehindTheCameraAndBadIndexAreOutliers) {
  Scene scene = makeScene(kSeedBehind);
  scene.problem.points.at(kBehindPoint) =
      scene.truePoses.front().inverse() * Eigen::Vector3d(0.0, 0.0, kBehindDepth);  // behind all cameras
  scene.problem.observations.push_back({.keyFrame = kBadKeyFrame, .point = 0});
  const LocalBaResult result = localBundleAdjustment(scene.problem, kCam);
  // All five observations of point 5 (behind every camera at the start) and the bad-index one are outliers.
  std::vector<std::uint32_t> expected;
  expected.reserve(kNumKeyFrames + 1);
  for (std::uint32_t k = 0; k < kNumKeyFrames; ++k) {
    expected.push_back((kBehindPoint * kNumKeyFrames) + k);
  }
  expected.push_back(static_cast<std::uint32_t>(scene.problem.observations.size() - 1));
  EXPECT_EQ(result.outliers, expected);
}

TEST(LocalBa, StopTokenSetBeforeTheCallAbortsWithoutChange) {
  const Scene scene = makeScene(kSeedStop);
  std::stop_source const source;
  source.request_stop();
  const LocalBaResult result = localBundleAdjustment(scene.problem, kCam, {}, source.get_token());
  EXPECT_TRUE(result.stopped);
  EXPECT_TRUE(result.outliers.empty());
  ASSERT_EQ(result.points.size(), scene.problem.points.size());
  EXPECT_EQ(result.points, scene.problem.points);
  for (std::size_t k = 0; k < result.poses.size(); ++k) {
    EXPECT_EQ(result.poses.at(k).matrix(), scene.problem.keyFrames.at(k).tcw.matrix());
  }
}

// Stopping mid-solve keeps the iterate Ceres reached (the original writes the partial result back) and skips round 2.
// NOLINTNEXTLINE(readability-function-cognitive-complexity)
TEST(LocalBa, StopMidSolveKeepsTheIterateAndSkipsRoundTwo) {
  const Scene scene = makeScene(kSeedStop);
  std::vector<Sophus::SE3d> startPoses;
  startPoses.reserve(scene.problem.keyFrames.size());
  for (const BaKeyFrame& keyFrame : scene.problem.keyFrames) {
    startPoses.push_back(keyFrame.tcw);
  }
  std::stop_source source;
  int calls = 0;
  LocalBaParams params;
  params.onIteration = [&](int iteration) {
    ++calls;
    if (iteration >= kStopIteration) {
      source.request_stop();
    }
  };
  const LocalBaResult result = localBundleAdjustment(scene.problem, kCam, params, source.get_token());
  EXPECT_TRUE(result.stopped);
  EXPECT_EQ(calls, kStopIteration + 1);  // round 1 only: round 2 would call the hook again
  EXPECT_LT(meanPoseError(result.poses, scene.truePoses), meanPoseError(startPoses, scene.truePoses));
  EXPECT_LT(meanPointError(result.points, scene.truePoints), meanPointError(scene.problem.points, scene.truePoints));
  EXPECT_EQ(result.numInliers + static_cast<int>(result.outliers.size()),
            static_cast<int>(scene.problem.observations.size()));  // classified from the partial iterate
}

TEST(LocalBa, NothingToOptimizeWhenAllKeyFramesAreFixed) {
  Scene scene = makeScene(kSeedAllFixed);
  for (BaKeyFrame& keyFrame : scene.problem.keyFrames) {
    keyFrame.fixed = true;
  }
  const LocalBaResult result = localBundleAdjustment(scene.problem, kCam);
  EXPECT_FALSE(result.stopped);
  EXPECT_EQ(result.points, scene.problem.points);
}

}  // namespace orb::optim

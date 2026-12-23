// Global BA tests on a synthetic stereo scene: perturbed poses and points converge, the first keyframe is the only
// fixed one, a stop token aborts.
#include "optim/global_ba.hpp"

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
constexpr int kNumKeyFrames = 8;
constexpr int kNumPoints = 120;
constexpr double kPixelNoise = 0.2;
constexpr double kKeyFrameSpacing = 0.3;
constexpr double kRotNoise = 0.03;
constexpr double kTransNoise = 0.03;
constexpr double kPointNoise = 0.05;
constexpr double kPoseTolerance = 0.02;
constexpr double kPointTolerance = 0.04;
constexpr double kShrinkFactor = 0.3;
constexpr int kPoseDof = 6;

struct Scene final {
  LocalBaProblem problem;
  std::vector<Sophus::SE3d> truePoses;
  std::vector<Eigen::Vector3d> truePoints;
};

Scene makeScene(unsigned seed) {
  std::mt19937 rng(seed);  // NOLINT(bugprone-random-generator-seed): deterministic tests
  std::uniform_real_distribution<double> distX(-1.5, 3.0);
  std::uniform_real_distribution<double> distY(-1.5, 1.5);
  std::uniform_real_distribution<double> distZ(3.0, 9.0);
  std::normal_distribution<double> unit(0.0, 1.0);

  Scene scene;
  for (int k = 0; k < kNumKeyFrames; ++k) {
    const Sophus::SE3d truth(Sophus::SO3d(), Eigen::Vector3d(-kKeyFrameSpacing * k, 0.0, 0.0));
    scene.truePoses.push_back(truth);
    Sophus::SE3d start = truth;
    if (k > 0) {  // keyframe 0 is the anchor: exact
      Eigen::Matrix<double, kPoseDof, 1> noise;
      noise << kTransNoise * unit(rng), kTransNoise * unit(rng), kTransNoise * unit(rng), kRotNoise * unit(rng),
          kRotNoise * unit(rng), kRotNoise * unit(rng);
      start = Sophus::SE3d::exp(noise) * truth;
    }
    // `fixed` flags are ignored by the global BA: mark them all free to prove it.
    scene.problem.keyFrames.push_back({.tcw = start, .fixed = false});
  }
  for (int i = 0; i < kNumPoints; ++i) {
    const Eigen::Vector3d pointW(distX(rng), distY(rng), distZ(rng));
    scene.truePoints.push_back(pointW);
    scene.problem.points.emplace_back(
        pointW + Eigen::Vector3d(kPointNoise * unit(rng), kPointNoise * unit(rng), kPointNoise * unit(rng)));
    for (int k = 0; k < kNumKeyFrames; ++k) {
      const Eigen::Vector3d pointCam = scene.truePoses.at(static_cast<std::size_t>(k)) * pointW;
      BaObservation obs;
      obs.keyFrame = static_cast<std::uint32_t>(k);
      obs.point = static_cast<std::uint32_t>(i);
      const double pixelU = ((kCam.fx * pointCam.x()) / pointCam.z()) + kCam.cx;
      const double pixelV = ((kCam.fy * pointCam.y()) / pointCam.z()) + kCam.cy;
      obs.uv = {pixelU + (kPixelNoise * unit(rng)), pixelV + (kPixelNoise * unit(rng))};
      obs.uRight = pixelU - (kCam.bf / pointCam.z()) + (kPixelNoise * unit(rng));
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

std::vector<Sophus::SE3d> startPoses(const LocalBaProblem& problem) {
  std::vector<Sophus::SE3d> poses;
  for (const BaKeyFrame& keyFrame : problem.keyFrames) {
    poses.push_back(keyFrame.tcw);
  }
  return poses;
}

}  // namespace

// NOLINTNEXTLINE(readability-function-cognitive-complexity): gtest macros expand to branches.
TEST(GlobalBa, PerturbedPosesAndPointsConverge) {
  const Scene scene = makeScene(1);
  const double poseBefore = meanPoseError(startPoses(scene.problem), scene.truePoses);
  const double pointBefore = meanPointError(scene.problem.points, scene.truePoints);

  const LocalBaResult result = globalBundleAdjustment(scene.problem, kCam, {.iterations = 20});

  EXPECT_FALSE(result.stopped);
  EXPECT_TRUE(result.outliers.empty());
  EXPECT_EQ(result.numInliers, kNumKeyFrames * kNumPoints);
  const double poseAfter = meanPoseError(result.poses, scene.truePoses);
  const double pointAfter = meanPointError(result.points, scene.truePoints);
  EXPECT_LT(poseAfter, kShrinkFactor * poseBefore);
  EXPECT_LT(pointAfter, kShrinkFactor * pointBefore);
  EXPECT_LT(poseAfter, kPoseTolerance);
  EXPECT_LT(pointAfter, kPointTolerance);
  // Only the first keyframe is fixed.
  EXPECT_LT((result.poses.front() * scene.problem.keyFrames.front().tcw.inverse()).log().norm(), 1e-12);
  EXPECT_GT((result.poses.at(1) * scene.problem.keyFrames.at(1).tcw.inverse()).log().norm(), 1e-6);
}

TEST(GlobalBa, RefineInliersRunsSecondRound) {
  const Scene scene = makeScene(2);
  const LocalBaResult result = globalBundleAdjustment(scene.problem, kCam, {.iterations = 10, .refineInliers = true});
  EXPECT_FALSE(result.stopped);
  EXPECT_LT(meanPoseError(result.poses, scene.truePoses), kPoseTolerance);
}

TEST(GlobalBa, StopTokenAborts) {
  const Scene scene = makeScene(3);
  std::stop_source source;
  source.request_stop();
  const LocalBaResult result = globalBundleAdjustment(scene.problem, kCam, {}, source.get_token());
  EXPECT_TRUE(result.stopped);
  EXPECT_TRUE(result.outliers.empty());
  EXPECT_EQ(result.poses.size(), scene.problem.keyFrames.size());
}

TEST(GlobalBa, EmptyProblemIsHarmless) {
  const LocalBaResult result = globalBundleAdjustment({}, kCam);
  EXPECT_TRUE(result.poses.empty());
  EXPECT_FALSE(result.stopped);
}

}  // namespace orb::optim

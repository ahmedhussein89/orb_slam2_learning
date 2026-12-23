// Fixed-scale refinement of the relative pose of two cameras from matched points (the original's OptimizeSim3).
#include "optim/relative_pose.hpp"

#include <gtest/gtest.h>
#include <sophus/se3.hpp>

#include <Eigen/Core>
#include <algorithm>
#include <cstddef>
#include <random>
#include <vector>

namespace orb::optim {
namespace {

constexpr double kFocal = 435.0;
constexpr double kCenterU = 367.0;
constexpr double kCenterV = 252.0;
constexpr int kNumMatches = 60;
constexpr std::size_t kNumOutliers = 6;

Eigen::Vector2d project(const Eigen::Vector3d& p) {
  return {(kFocal * p.x() / p.z()) + kCenterU, (kFocal * p.y() / p.z()) + kCenterV};
}

struct Scene final {
  Sophus::SE3d t12;  // p1 = t12 * p2
  std::vector<RelativePoseMatch> matches;
  PinholeStereo camera{.fx = kFocal, .fy = kFocal, .cx = kCenterU, .cy = kCenterV, .bf = 47.9};
};

Scene makeScene(bool withOutliers) {
  std::mt19937 rng(3);  // NOLINT(bugprone-random-generator-seed): deterministic test
  std::uniform_real_distribution<double> x(-2.0, 2.0);
  std::uniform_real_distribution<double> y(-1.5, 1.5);
  std::uniform_real_distribution<double> z(4.0, 9.0);
  Scene scene;
  scene.t12 = Sophus::SE3d::exp((Eigen::Matrix<double, 6, 1>() << 0.4, -0.2, 0.3, 0.05, -0.08, 0.1).finished());
  for (int i = 0; i < kNumMatches; ++i) {
    RelativePoseMatch match;
    match.p1 = {x(rng), y(rng), z(rng)};
    match.p2 = scene.t12.inverse() * match.p1;
    match.uv1 = project(match.p1);
    match.uv2 = project(match.p2);
    scene.matches.push_back(match);
  }
  if (withOutliers) {
    for (std::size_t i = 0; i < kNumOutliers; ++i) {
      scene.matches.at(i).uv1 += Eigen::Vector2d(40.0, -30.0);  // wrong keypoint in image 1
    }
  }
  return scene;
}

double poseError(const Sophus::SE3d& a, const Sophus::SE3d& b) { return (a.inverse() * b).log().norm(); }

TEST(RelativePose, RecoversThePoseFromAPerturbedStart) {
  const Scene scene = makeScene(false);
  const Sophus::SE3d start =
      scene.t12 * Sophus::SE3d::exp((Eigen::Matrix<double, 6, 1>() << 0.1, 0.05, -0.08, 0.02, -0.02, 0.03).finished());
  const RelativePoseResult result = optimizeRelativePose(scene.matches, scene.camera, start, {.iterations = 20});
  EXPECT_EQ(result.numInliers, kNumMatches);
  EXPECT_LT(poseError(result.t12, scene.t12), 1e-6);
}

TEST(RelativePose, DropsOutliersAndStillRecoversThePose) {
  const Scene scene = makeScene(true);
  const Sophus::SE3d start =
      scene.t12 * Sophus::SE3d::exp((Eigen::Matrix<double, 6, 1>() << 0.05, 0.02, -0.04, 0.01, -0.01, 0.02).finished());
  const RelativePoseResult result = optimizeRelativePose(scene.matches, scene.camera, start, {.iterations = 20});
  EXPECT_EQ(result.numInliers, kNumMatches - static_cast<int>(kNumOutliers));
  for (std::size_t i = 0; i < kNumOutliers; ++i) {
    EXPECT_FALSE(result.inliers.at(i));
  }
  EXPECT_LT(poseError(result.t12, scene.t12), 1e-3);
}

// The count and the flags describe the final pose (a recount after round 2), not the set that round 2 started from:
// matches that the start pose explains badly but the converged pose explains well are counted again.
TEST(RelativePose, CountsTheInliersOfTheFinalPose) {
  Scene scene = makeScene(false);
  for (std::size_t i = 0; i < kNumOutliers; ++i) {
    scene.matches.at(i).uv2 += Eigen::Vector2d(8.0, 6.0);  // 10 px: far outside the gate of the converged pose
  }
  const Sophus::SE3d start =
      scene.t12 * Sophus::SE3d::exp((Eigen::Matrix<double, 6, 1>() << 0.2, 0.1, -0.1, 0.03, -0.03, 0.04).finished());
  const RelativePoseResult result = optimizeRelativePose(scene.matches, scene.camera, start, {.iterations = 30});
  const auto flagged = static_cast<int>(std::ranges::count(result.inliers, true));
  EXPECT_EQ(result.numInliers, flagged);
  EXPECT_EQ(result.numInliers, kNumMatches - static_cast<int>(kNumOutliers));
  for (std::size_t i = 0; i < kNumOutliers; ++i) {
    EXPECT_FALSE(result.inliers.at(i));
  }
}

// A match rejected in round 1 stays rejected, even when the final pose would explain it (the original never revives
// its edges). One short iteration from a poor start rejects some true matches; round 2 then converges on the rest.
TEST(RelativePose, MatchesRejectedInRoundOneStayRejected) {
  const Scene scene = makeScene(false);
  const Sophus::SE3d start =
      scene.t12 * Sophus::SE3d::exp((Eigen::Matrix<double, 6, 1>() << 0.5, 0.3, -0.4, 0.08, -0.08, 0.1).finished());
  const RelativePoseResult result = optimizeRelativePose(scene.matches, scene.camera, start, {.iterations = 1});
  const auto flagged = static_cast<int>(std::ranges::count(result.inliers, true));
  EXPECT_EQ(result.numInliers, flagged);
  EXPECT_GE(result.numInliers, 10);
  EXPECT_LT(result.numInliers, kNumMatches);
}

TEST(RelativePose, TooFewInliersGivesZero) {
  const Scene scene = makeScene(false);
  const RelativePoseResult result =
      optimizeRelativePose(scene.matches, scene.camera, scene.t12, {.iterations = 5, .minInliers = kNumMatches + 1});
  EXPECT_EQ(result.numInliers, 0);
}

}  // namespace
}  // namespace orb::optim

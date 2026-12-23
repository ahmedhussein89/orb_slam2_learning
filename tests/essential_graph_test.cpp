// Essential graph tests on a synthetic loop: 30 keyframes on a circle whose odometry drifts; the loop edge between the
// last and the first keyframe pulls the end back.
#include "optim/essential_graph.hpp"

#include <gtest/gtest.h>
#include <sophus/se3.hpp>

#include <Eigen/Core>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <numbers>
#include <stop_token>
#include <vector>

namespace orb::optim {
namespace {

constexpr int kNumKeyFrames = 30;
constexpr double kRadius = 10.0;
constexpr double kDriftYaw = 0.01;     // rad per step
constexpr double kDriftScale = 0.005;  // relative translation error per step
constexpr double kGapTolerance = 0.05;
constexpr double kShrinkFactor = 0.2;
constexpr double kMinInitialGap = 1.0;

// Camera i sits on the circle and looks along the direction of travel (z = tangent, x = towards the centre).
Sophus::SE3d truePose(int index) {
  const double angle = 2.0 * std::numbers::pi * index / kNumKeyFrames;
  Eigen::Matrix3d rotationCw;  // columns: camera axes in the world
  const Eigen::Vector3d tangent(-std::sin(angle), std::cos(angle), 0.0);
  const Eigen::Vector3d inward(-std::cos(angle), -std::sin(angle), 0.0);
  rotationCw.col(0) = inward;
  rotationCw.col(1) = tangent.cross(inward);
  rotationCw.col(2) = tangent;
  const Eigen::Vector3d centre(kRadius * std::cos(angle), kRadius * std::sin(angle), 0.0);
  const Sophus::SE3d twc(Sophus::SO3d(Eigen::Quaterniond(rotationCw)), centre);
  return twc.inverse();
}

struct Loop final {
  EssentialGraphProblem problem;
  std::vector<Sophus::SE3d> truth;
};

// Poses are integrated from drifted odometry steps; the sequential edges carry the drifted relative poses (what the
// map has), the loop edge carries the true relative pose of the last and the first keyframe.
Loop makeLoop(double driftYaw, double driftScale) {
  Loop loop;
  Sophus::SE3d drifted = truePose(0);
  for (int k = 0; k < kNumKeyFrames; ++k) {
    loop.truth.push_back(truePose(k));
    if (k > 0) {
      const Sophus::SE3d step = relativePose(truePose(k - 1), truePose(k));
      Eigen::Matrix<double, 6, 1> noise = Eigen::Matrix<double, 6, 1>::Zero();
      noise.head<3>() = driftScale * step.translation();
      noise(5) = driftYaw;
      drifted = Sophus::SE3d::exp(noise) * step * drifted;
    }
    loop.problem.keyFrames.push_back({.tcw = drifted, .fixed = (k == 0)});
  }
  for (int k = 1; k < kNumKeyFrames; ++k) {
    const auto prev = static_cast<std::size_t>(k - 1);
    const auto cur = static_cast<std::size_t>(k);
    loop.problem.edges.push_back(
        {.i = static_cast<std::uint32_t>(prev),
         .j = static_cast<std::uint32_t>(cur),
         .measured = relativePose(loop.problem.keyFrames.at(prev).tcw, loop.problem.keyFrames.at(cur).tcw)});
  }
  loop.problem.edges.push_back(
      {.i = kNumKeyFrames - 1, .j = 0, .measured = relativePose(truePose(kNumKeyFrames - 1), truePose(0))});
  return loop;
}

// Distance between the estimated relative pose of the loop edge and its measurement.
double closingGap(const std::vector<Sophus::SE3d>& poses, const EgEdge& loopEdge) {
  const Sophus::SE3d estimated = relativePose(poses.at(loopEdge.i), poses.at(loopEdge.j));
  return (loopEdge.measured * estimated.inverse()).log().norm();
}

double meanPositionError(const std::vector<Sophus::SE3d>& poses, const std::vector<Sophus::SE3d>& truth) {
  double sum = 0.0;
  for (std::size_t i = 0; i < poses.size(); ++i) {
    sum += (poses.at(i).inverse().translation() - truth.at(i).inverse().translation()).norm();
  }
  return sum / static_cast<double>(poses.size());
}

std::vector<Sophus::SE3d> startPoses(const EssentialGraphProblem& problem) {
  std::vector<Sophus::SE3d> poses;
  for (const EgKeyFrame& keyFrame : problem.keyFrames) {
    poses.push_back(keyFrame.tcw);
  }
  return poses;
}

}  // namespace

// NOLINTNEXTLINE(readability-function-cognitive-complexity): gtest macros expand to branches.
TEST(EssentialGraph, LoopEdgeClosesTheDriftedCircle) {
  const Loop loop = makeLoop(kDriftYaw, kDriftScale);
  const EgEdge& loopEdge = loop.problem.edges.back();
  const std::vector<Sophus::SE3d> before = startPoses(loop.problem);
  const double gapBefore = closingGap(before, loopEdge);
  ASSERT_GT(gapBefore, kMinInitialGap);  // the scene really drifts

  const auto result = optimizeEssentialGraph(loop.problem);

  ASSERT_TRUE(result.has_value());
  EXPECT_FALSE(result->stopped);
  ASSERT_EQ(result->poses.size(), before.size());
  EXPECT_LT(closingGap(result->poses, loopEdge), kGapTolerance);
  EXPECT_LT(result->finalCost, kShrinkFactor * result->initialCost);
  EXPECT_LT(meanPositionError(result->poses, loop.truth), kShrinkFactor * meanPositionError(before, loop.truth));
  // The fixed keyframe does not move.
  EXPECT_LT((result->poses.front() * before.front().inverse()).log().norm(), 1e-12);
}

TEST(EssentialGraph, ConsistentGraphStaysPut) {
  const Loop loop = makeLoop(0.0, 0.0);
  const auto result = optimizeEssentialGraph(loop.problem);
  ASSERT_TRUE(result.has_value());
  EXPECT_LT(result->finalCost, 1e-12);
  EXPECT_LT(meanPositionError(result->poses, loop.truth), 1e-6);
}

TEST(EssentialGraph, UnconnectedKeyFramesKeepTheirPose) {
  Loop loop = makeLoop(kDriftYaw, kDriftScale);
  const Sophus::SE3d lonely = Sophus::SE3d::exp((Eigen::Matrix<double, 6, 1>() << 1, 2, 3, 0.1, 0.2, 0.3).finished());
  loop.problem.keyFrames.push_back({.tcw = lonely, .fixed = false});
  const auto result = optimizeEssentialGraph(loop.problem);
  ASSERT_TRUE(result.has_value());
  EXPECT_LT((result->poses.back() * lonely.inverse()).log().norm(), 1e-12);
}

TEST(EssentialGraph, WithoutFixedKeyFrameTheGaugeIsHeld) {
  Loop loop = makeLoop(kDriftYaw, kDriftScale);
  loop.problem.keyFrames.front().fixed = false;
  const Sophus::SE3d first = loop.problem.keyFrames.front().tcw;
  const auto result = optimizeEssentialGraph(loop.problem);
  ASSERT_TRUE(result.has_value());
  EXPECT_LT((result->poses.front() * first.inverse()).log().norm(), 1e-12);
  EXPECT_LT(closingGap(result->poses, loop.problem.edges.back()), kGapTolerance);
}

TEST(EssentialGraph, InvalidEdgeIsAnError) {
  Loop loop = makeLoop(0.0, 0.0);
  loop.problem.edges.push_back({.i = 0, .j = kNumKeyFrames, .measured = Sophus::SE3d()});
  const auto result = optimizeEssentialGraph(loop.problem);
  ASSERT_FALSE(result.has_value());
  EXPECT_EQ(result.error(), EssentialGraphError::invalidEdgeIndex);
  loop.problem.edges.back() = {.i = 3, .j = 3, .measured = Sophus::SE3d()};
  EXPECT_FALSE(optimizeEssentialGraph(loop.problem).has_value());
}

TEST(EssentialGraph, StopTokenAbortsBeforeSolving) {
  const Loop loop = makeLoop(kDriftYaw, kDriftScale);
  std::stop_source source;
  source.request_stop();
  const auto result = optimizeEssentialGraph(loop.problem, {}, source.get_token());
  ASSERT_TRUE(result.has_value());
  EXPECT_TRUE(result->stopped);
  EXPECT_LT((result->poses.at(10) * loop.problem.keyFrames.at(10).tcw.inverse()).log().norm(), 1e-12);
}

TEST(EssentialGraph, EmptyProblem) {
  const auto result = optimizeEssentialGraph({});
  ASSERT_TRUE(result.has_value());
  EXPECT_TRUE(result->poses.empty());
}

}  // namespace orb::optim

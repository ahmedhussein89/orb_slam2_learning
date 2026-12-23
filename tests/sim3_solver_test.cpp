// Sim3Solver on synthetic data: Horn recovers a known transform, RANSAC copes with noise and outliers, runs are
// deterministic, degenerate input fails cleanly.
#include "loop/sim3_solver.hpp"

#include <gtest/gtest.h>

#include <Eigen/Core>
#include <cstddef>
#include <random>
#include <vector>

namespace orb::loop {
namespace {

constexpr Sim3Intrinsics kCam{.fx = 435.0, .fy = 435.0, .cx = 367.0, .cy = 252.0};
constexpr double kMaxError = kSim3Chi2 * 1.0;  // octave 0, sigma = 1
constexpr double kRotTolerance = 0.01;
constexpr double kTransTolerance = 0.05;

Eigen::Vector2d project(const Eigen::Vector3d& p) {
  return {(kCam.fx * p.x() / p.z()) + kCam.cx, (kCam.fy * p.y() / p.z()) + kCam.cy};
}

Sophus::Sim3d knownT12() {
  const Sophus::SO3d rot = Sophus::SO3d::exp(Eigen::Vector3d(0.05, -0.4, 0.1));
  return Sophus::Sim3d(Sophus::RxSO3d(1.0, rot.unit_quaternion()), Eigen::Vector3d(1.5, -0.3, 0.8));
}

/// `numPoints` points seen from camera 2 (in front of it); camera 1 sees them as t12 * p2. The last `numOutliers` get a
/// wrong keypoint in image 1 and a wrong p1, so they fail the test.
std::vector<Sim3Correspondence> makeData(int numPoints, int numOutliers, double pixelNoise, unsigned seed) {
  std::mt19937 gen(seed);
  std::uniform_real_distribution<double> xy(-2.0, 2.0);
  std::uniform_real_distribution<double> depth(4.0, 12.0);
  std::normal_distribution<double> noise(0.0, pixelNoise > 0.0 ? pixelNoise : 1e-12);
  const Sophus::Sim3d t12 = knownT12();
  const Sophus::Sim3d t21 = t12.inverse();
  std::vector<Sim3Correspondence> out;
  for (int i = 0; i < numPoints; ++i) {
    const Eigen::Vector3d p2(xy(gen), xy(gen), depth(gen));
    Eigen::Vector3d p1 = t12 * p2;
    if (p1.z() < 1.0) {
      p1.z() = 1.0 + depth(gen);  // keep in front of camera 1
    }
    Sim3Correspondence c;
    c.p2 = p2;
    c.p1 = p1;
    c.uv1 = project(p1) + Eigen::Vector2d(noise(gen), noise(gen));
    c.uv2 = project(t21 * p1) + Eigen::Vector2d(noise(gen), noise(gen));
    c.maxError1 = kMaxError;
    c.maxError2 = kMaxError;
    if (i >= numPoints - numOutliers) {
      c.p1 += Eigen::Vector3d(xy(gen), xy(gen), xy(gen)) * 2.0;
      c.uv1 += Eigen::Vector2d(40.0, -30.0);
    }
    out.push_back(c);
  }
  return out;
}

double rotationError(const Sophus::Sim3d& a, const Sophus::Sim3d& b) {
  return (a.rxso3().so3().inverse() * b.rxso3().so3()).log().norm();
}

void expectNear(const Sophus::Sim3d& got, const Sophus::Sim3d& want) {
  EXPECT_NEAR(got.scale(), 1.0, 1e-9);
  EXPECT_LT(rotationError(got, want), kRotTolerance);
  EXPECT_LT((got.translation() - want.translation()).norm(), kTransTolerance);
}

TEST(Sim3Solver, HornRecoversExactTransform) {
  const auto data = makeData(10, 0, 0.0, 1);
  std::vector<Eigen::Vector3d> a;
  std::vector<Eigen::Vector3d> b;
  for (const auto& c : data) {
    a.push_back(c.p2);
    b.push_back(c.p1);
  }
  const Sophus::Sim3d t = Sim3Solver::alignHorn(a, b, true);
  EXPECT_NEAR(t.scale(), 1.0, 1e-12);
  EXPECT_LT(rotationError(t, knownT12()), 1e-9);
  EXPECT_LT((t.translation() - knownT12().translation()).norm(), 1e-9);
}

TEST(Sim3Solver, HornEstimatesScaleWhenNotFixed) {
  auto data = makeData(10, 0, 0.0, 2);
  std::vector<Eigen::Vector3d> a;
  std::vector<Eigen::Vector3d> b;
  for (const auto& c : data) {
    a.push_back(c.p2);
    b.push_back(2.0 * c.p1);
  }
  EXPECT_NEAR(Sim3Solver::alignHorn(a, b, false).scale(), 2.0, 1e-9);
}

TEST(Sim3Solver, RansacRecoversTransformWithNoiseAndOutliers) {
  Sim3Solver solver(makeData(100, 30, 0.5, 3), kCam);
  const auto result = solver.iterate(300);
  ASSERT_TRUE(result.has_value());
  expectNear(result->t12, knownT12());
  EXPECT_GE(result->numInliers, 60);
  ASSERT_EQ(result->inliers.size(), 100U);
  for (std::size_t i = 70; i < 100; ++i) {
    EXPECT_FALSE(result->inliers[i]) << "outlier " << i;
  }
}

TEST(Sim3Solver, IsDeterministic) {
  const auto data = makeData(100, 40, 0.5, 4);
  Sim3Solver first(data, kCam);
  Sim3Solver second(data, kCam);
  const auto a = first.iterate(300);
  const auto b = second.iterate(300);
  ASSERT_TRUE(a.has_value());
  ASSERT_TRUE(b.has_value());
  EXPECT_EQ(a->t12.params(), b->t12.params());
  EXPECT_EQ(a->inliers, b->inliers);
  EXPECT_EQ(first.iterationsDone(), second.iterationsDone());
}

TEST(Sim3Solver, IterativeCallsReportProgressThenExhaust) {
  // All outliers: never reaches minInliers.
  Sim3SolverParams params;
  params.maxIterations = 20;
  Sim3Solver solver(makeData(30, 30, 0.5, 5), kCam, params);
  const auto first = solver.iterate(5);
  ASSERT_FALSE(first.has_value());
  EXPECT_EQ(first.error(), Sim3Failure::notConverged);
  EXPECT_EQ(solver.iterationsDone(), 5);
  const auto last = solver.iterate(100);
  ASSERT_FALSE(last.has_value());
  EXPECT_EQ(last.error(), Sim3Failure::exhausted);
  EXPECT_LE(solver.iterationsDone(), 20);
}

TEST(Sim3Solver, TooFewCorrespondences) {
  Sim3Solver solver(makeData(2, 0, 0.0, 6), kCam);
  const auto result = solver.iterate(10);
  ASSERT_FALSE(result.has_value());
  EXPECT_EQ(result.error(), Sim3Failure::tooFewCorrespondences);
}

TEST(Sim3Solver, FewerPointsThanMinInliersExhausts) {
  Sim3Solver solver(makeData(10, 0, 0.0, 7), kCam);  // default minInliers = 20
  const auto result = solver.iterate(10);
  ASSERT_FALSE(result.has_value());
  EXPECT_EQ(result.error(), Sim3Failure::exhausted);
}

// The original needs MORE than `minInliers` inliers: exactly 20 perfect correspondences do not end the search, 21 do.
TEST(Sim3Solver, NeedsMoreInliersThanTheMinimum) {
  Sim3Solver exact(makeData(20, 0, 0.0, 8), kCam);
  const auto fail = exact.iterate(10);
  ASSERT_FALSE(fail.has_value());
  EXPECT_NE(fail.error(), Sim3Failure::tooFewCorrespondences);
  Sim3Solver more(makeData(21, 0, 0.0, 8), kCam);
  const auto ok = more.iterate(10);
  ASSERT_TRUE(ok.has_value());
  EXPECT_EQ(ok->numInliers, 21);
}

// The Jacobi tolerance follows the size of the matrix: points a few nanometers apart still give the right rotation.
TEST(Sim3Solver, HornIsScaleIndependent) {
  const auto data = makeData(10, 0, 0.0, 9);
  const Sophus::SO3d rot = knownT12().rxso3().so3();
  constexpr double kTiny = 1e-8;
  std::vector<Eigen::Vector3d> a;
  std::vector<Eigen::Vector3d> b;
  for (const auto& c : data) {
    a.push_back(kTiny * c.p2);
    b.push_back(rot * (kTiny * c.p2));
  }
  const Sophus::Sim3d t = Sim3Solver::alignHorn(a, b, true);
  EXPECT_LT((t.rxso3().so3().inverse() * rot).log().norm(), 1e-6);
}

}  // namespace
}  // namespace orb::loop

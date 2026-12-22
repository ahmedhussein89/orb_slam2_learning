// Local BA benchmark: time per localBundleAdjustment call for K keyframes x N points (stereo observations, noisy
// poses and points, 2% gross outliers). Args: {keyframes, points}.
#include "optim/local_ba.hpp"

#include <benchmark/benchmark.h>
#include <sophus/se3.hpp>

#include <Eigen/Core>
#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <random>
#include <vector>

namespace {

using orb::optim::BaObservation;
using orb::optim::LocalBaProblem;
using orb::optim::PinholeStereo;

constexpr PinholeStereo kCam{.fx = 435.0, .fy = 435.0, .cx = 367.0, .cy = 252.0, .bf = 47.9};
constexpr std::uint32_t kSeed = 1;
constexpr int kWindow = 5;  // keyframes that see each point
constexpr double kSpacing = 0.2;
constexpr double kXRange = 1.5;
constexpr double kYRange = 1.0;
constexpr double kZMin = 3.0;
constexpr double kZMax = 10.0;
constexpr double kPixelNoise = 0.5;
constexpr double kPoseNoise = 0.01;
constexpr double kPointNoise = 0.05;
constexpr double kOutlierRate = 0.02;
constexpr double kOutlierShiftU = 40.0;
constexpr double kOutlierShiftV = -30.0;

LocalBaProblem makeProblem(int numKeyFrames, int numPoints) {
  std::mt19937 rng(kSeed);
  std::uniform_real_distribution<double> ux(0.0, kXRange);
  std::uniform_real_distribution<double> uy(-kYRange, kYRange);
  std::uniform_real_distribution<double> uz(kZMin, kZMax);
  std::uniform_real_distribution<double> u01(0.0, 1.0);
  std::normal_distribution<double> pixel(0.0, kPixelNoise);
  std::normal_distribution<double> unit(0.0, 1.0);

  std::vector<Sophus::SE3d> truth;
  LocalBaProblem problem;
  for (int k = 0; k < numKeyFrames; ++k) {
    truth.emplace_back(Sophus::SO3d(), Eigen::Vector3d(-kSpacing * k, 0.0, 0.0));
    Eigen::Matrix<double, 6, 1> noise;
    for (int i = 0; i < 6; ++i) noise[i] = k == 0 ? 0.0 : kPoseNoise * unit(rng);
    problem.keyFrames.push_back({.tcw = Sophus::SE3d::exp(noise) * truth.back(), .fixed = k == 0});
  }
  const int lastStart = std::max(0, numKeyFrames - kWindow);
  for (int p = 0; p < numPoints; ++p) {
    const int start = p % (lastStart + 1);
    const Eigen::Vector3d pointW(kSpacing * start + ux(rng), uy(rng), uz(rng));
    problem.points.push_back(pointW + kPointNoise * Eigen::Vector3d(unit(rng), unit(rng), unit(rng)));
    for (int k = start; k < std::min(numKeyFrames, start + kWindow); ++k) {
      const Eigen::Vector3d pc = truth[static_cast<std::size_t>(k)] * pointW;
      BaObservation o;
      o.keyFrame = static_cast<std::uint32_t>(k);
      o.point = static_cast<std::uint32_t>(p);
      const double u = kCam.fx * pc.x() / pc.z() + kCam.cx;
      const double v = kCam.fy * pc.y() / pc.z() + kCam.cy;
      o.uv = {u + pixel(rng), v + pixel(rng)};
      o.uRight = u - kCam.bf / pc.z() + pixel(rng);
      if (u01(rng) < kOutlierRate) o.uv += Eigen::Vector2d(kOutlierShiftU, kOutlierShiftV);
      problem.observations.push_back(o);
    }
  }
  return problem;
}

void bmLocalBundleAdjustment(benchmark::State& state) {
  const LocalBaProblem problem = makeProblem(static_cast<int>(state.range(0)), static_cast<int>(state.range(1)));
  for ([[maybe_unused]] auto _ : state) {
    auto result = orb::optim::localBundleAdjustment(problem, kCam);
    benchmark::DoNotOptimize(result);
  }
  state.SetItemsProcessed(state.iterations() * static_cast<std::int64_t>(problem.observations.size()));
}
BENCHMARK(bmLocalBundleAdjustment)->ArgsProduct({{5, 10, 20}, {500, 1000, 2000}})->Unit(benchmark::kMillisecond);

}  // namespace

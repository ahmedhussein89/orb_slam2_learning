// Motion-only BA benchmark: time per optimizePose call for 100 / 500 / 1000 synthetic observations (10% outliers).
#include "optim/pose_optimizer.hpp"

#include <benchmark/benchmark.h>
#include <sophus/se3.hpp>

#include <Eigen/Core>
#include <random>
#include <vector>

namespace {

using orb::optim::PinholeStereo;
using orb::optim::PoseObservation;

constexpr PinholeStereo kCam{.fx = 435.0, .fy = 435.0, .cx = 367.0, .cy = 252.0, .bf = 47.9};

std::vector<PoseObservation> makeObservations(const Sophus::SE3d& tcw, int n) {
  std::mt19937 rng(1);  // NOLINT(bugprone-random-generator-seed): fixed seed, same input every run
  std::uniform_real_distribution<double> ux(-3.0, 3.0);
  std::uniform_real_distribution<double> uy(-2.0, 2.0);
  std::uniform_real_distribution<double> uz(2.0, 15.0);
  std::uniform_real_distribution<double> u01(0.0, 1.0);
  std::normal_distribution<double> noise(0.0, 0.5);
  const Sophus::SE3d twc = tcw.inverse();
  std::vector<PoseObservation> obs;
  obs.reserve(static_cast<std::size_t>(n));
  for (int i = 0; i < n; ++i) {
    const Eigen::Vector3d pc(ux(rng), uy(rng), uz(rng));
    PoseObservation o;
    o.pointW = twc * pc;
    const double u = kCam.fx * pc.x() / pc.z() + kCam.cx;
    const double v = kCam.fy * pc.y() / pc.z() + kCam.cy;
    o.uv = {u + noise(rng), v + noise(rng)};
    o.uRight = u - kCam.bf / pc.z() + noise(rng);
    if (u01(rng) < 0.1) o.uv += Eigen::Vector2d(40.0, -30.0);  // 10% gross outliers
    obs.push_back(o);
  }
  return obs;
}

void bmOptimizePose(benchmark::State& state) {
  Eigen::Matrix<double, 6, 1> xi;
  xi << 0.4, -0.2, 0.3, 0.05, -0.08, 0.1;
  const Sophus::SE3d truth = Sophus::SE3d::exp(xi);
  Eigen::Matrix<double, 6, 1> d;
  d << 0.05, -0.03, 0.04, 0.01, -0.01, 0.008;  // typical constant-velocity prediction error
  const Sophus::SE3d initial = Sophus::SE3d::exp(d) * truth;
  const auto obs = makeObservations(truth, static_cast<int>(state.range(0)));
  for ([[maybe_unused]] auto _ : state) {
    auto result = orb::optim::optimizePose(initial, obs, kCam);
    benchmark::DoNotOptimize(result);
  }
  state.SetItemsProcessed(state.iterations() * state.range(0));
}
BENCHMARK(bmOptimizePose)->Arg(100)->Arg(500)->Arg(1000);

}  // namespace

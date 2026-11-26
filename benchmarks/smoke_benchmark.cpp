// Placeholder benchmark that proves the Google Benchmark wiring. Replace with real ones from Phase 2 on.

#include <benchmark/benchmark.h>
#include <sophus/se3.hpp>

static void BM_Se3Compose(benchmark::State& state) {
  Eigen::Matrix<double, 6, 1> xi;
  xi << 0.1, -0.2, 0.3, 0.05, -0.1, 0.15;
  const Sophus::SE3d a = Sophus::SE3d::exp(xi);
  Sophus::SE3d b = Sophus::SE3d::exp(-xi * 0.5);
  for ([[maybe_unused]] auto _ : state) {
    b = a * b;
    benchmark::DoNotOptimize(b);
  }
}
BENCHMARK(BM_Se3Compose);

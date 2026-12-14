#include "features/orb_extractor.hpp"
#include "test_images.hpp"

#include <benchmark/benchmark.h>
#include <opencv2/core.hpp>

#include <cstddef>
#include <vector>

namespace {

// Whole extractor on an EuRoC-sized (752 x 480) synthetic image, with the original settings.
void bmOrbExtract(benchmark::State& state) {
  const cv::Mat image = orbtest::texturedImage(480, 752, 42);
  const orb::OrbExtractor extractor;
  std::vector<cv::KeyPoint> keypoints;
  cv::Mat descriptors;
  for (auto _ : state) {
    extractor.extract(image, keypoints, descriptors);
    benchmark::DoNotOptimize(keypoints.data());
    benchmark::DoNotOptimize(descriptors.data);
  }
  state.counters["keypoints"] = static_cast<double>(keypoints.size());
}
BENCHMARK(bmOrbExtract)->Unit(benchmark::kMillisecond);

}  // namespace

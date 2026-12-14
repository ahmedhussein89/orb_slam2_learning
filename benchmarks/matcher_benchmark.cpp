#include "features/projection_matching.hpp"

#include <benchmark/benchmark.h>
#include <opencv2/core.hpp>
#include <sophus/se3.hpp>

#include <Eigen/Core>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <vector>

namespace {

constexpr int kWidth = 752;
constexpr int kHeight = 480;
constexpr int kKeypoints = 1200;  // what the extractor makes with the EuRoC settings

// A synthetic frame with 1200 random keypoints and `nPoints` map points that project 1..3 px next to a keypoint with
// a descriptor that differs by a few bits (a realistic frame to frame match). The rest of the keypoints are clutter.
struct MatcherScene {
  explicit MatcherScene(int nPoints) {
    camera = {.fx = 435.2047, .fy = 435.2047, .cx = 367.4517, .cy = 252.2009, .bf = 47.9064};
    cv::RNG rng(42);
    for (int level = 0; level < 8; ++level) scales.push_back(static_cast<float>(std::pow(1.2, level)));

    descriptors = cv::Mat(kKeypoints, orb::kDescriptorBytes, CV_8UC1);
    rng.fill(descriptors, cv::RNG::UNIFORM, 0, 256);
    for (int i = 0; i < kKeypoints; ++i) {
      cv::KeyPoint kp;
      kp.pt = {static_cast<float>(rng.uniform(20.0, kWidth - 20.0)),
               static_cast<float>(rng.uniform(20.0, kHeight - 20.0))};
      kp.octave = rng.uniform(0, 4);
      keypoints.push_back(kp);
      uRight.push_back(-1.0F);
    }
    grid = orb::buildKeypointGrid(
        keypoints,
        {.minX = 0.0F, .maxX = static_cast<float>(kWidth), .minY = 0.0F, .maxY = static_cast<float>(kHeight)});

    for (int i = 0; i < nPoints; ++i) {
      const cv::KeyPoint& kp = keypoints[static_cast<std::size_t>(i)];
      const double depth = rng.uniform(1.0, 8.0);
      pointsW.push_back(tcw.inverse() * camera.unproject(static_cast<double>(kp.pt.x) + rng.uniform(-3.0, 3.0),
                                                         static_cast<double>(kp.pt.y) + rng.uniform(-3.0, 3.0), depth));
      levels.push_back(kp.octave);
      angles.push_back(kp.angle);
      const cv::Mat row = descriptors.row(i).clone();
      for (int flip = 0; flip < 8; ++flip)
        row.data[rng.uniform(0, orb::kDescriptorBytes)] ^= static_cast<std::uint8_t>(1U << rng.uniform(0, 8));
      pointDescriptors.insert(pointDescriptors.end(), row.data, row.data + orb::kDescriptorBytes);
    }
  }

  orb::StereoCamera camera;
  Sophus::SE3d tcw;
  std::vector<float> scales;
  cv::Mat descriptors;
  std::vector<cv::KeyPoint> keypoints;
  std::vector<float> uRight;
  orb::KeypointGrid grid;
  std::vector<Eigen::Vector3d> pointsW;
  std::vector<std::uint8_t> pointDescriptors;
  std::vector<int> levels;
  std::vector<float> angles;
};

// searchByProjection of `range(0)` map points into a 1200-keypoint frame, radius 7 (the motion model search).
void bmSearchByProjection(benchmark::State& state) {
  const MatcherScene scene(static_cast<int>(state.range(0)));
  const orb::ProjectionCandidates candidates{.pointsW = scene.pointsW,
                                             .descriptors = scene.pointDescriptors,
                                             .levels = scene.levels,
                                             .angles = scene.angles,
                                             .normals = {}};
  const orb::ProjectionTarget target{.keypoints = scene.keypoints,
                                     .descriptors = scene.descriptors,
                                     .grid = scene.grid,
                                     .uRight = scene.uRight,
                                     .scaleFactors = scene.scales,
                                     .camera = scene.camera,
                                     .tcw = scene.tcw};
  std::size_t nMatches = 0;
  for ([[maybe_unused]] auto _ : state) {
    const auto matches = orb::searchByProjection(candidates, target);
    nMatches = matches.size();
    benchmark::DoNotOptimize(matches.data());
  }
  state.counters["matches"] = static_cast<double>(nMatches);
}
BENCHMARK(bmSearchByProjection)->Arg(500)->Arg(1000)->Unit(benchmark::kMicrosecond);

}  // namespace

// Local BA integration: Map -> buildLocalBaInput -> localBundleAdjustment -> applyLocalBa on a larger synthetic map
// (15 keyframes, a few hundred points, noisy poses and points, a few gross outlier observations).
#include "core/stereo_camera.hpp"
#include "features/brief_pattern.hpp"
#include "map/keyframe.hpp"
#include "map/map.hpp"
#include "mapping/local_ba_adapter.hpp"
#include "optim/local_ba.hpp"

#include <gtest/gtest.h>
#include <opencv2/core/hal/interface.h>
#include <opencv2/core/mat.hpp>
#include <opencv2/core/types.hpp>
#include <sophus/se3.hpp>

#include <Eigen/Core>
#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <map>
#include <optional>
#include <random>
#include <utility>
#include <vector>

namespace orb {
namespace {

constexpr int kNumKeyFrames = 15;
constexpr std::uint32_t kNumPoints = 300;
constexpr int kWindow = 5;  // keyframes that see each point
constexpr int kCurrentKeyFrame = 7;
constexpr int kNumOctaves = 3;
constexpr int kSeed = 11;
constexpr int kPoseDof = 6;
constexpr double kFocal = 435.0;
constexpr double kCenterU = 367.0;
constexpr double kCenterV = 252.0;
constexpr double kBaselineFocal = 47.9;
constexpr double kSpacing = 0.2;
constexpr double kXRange = 1.5;
constexpr double kZMin = 3.0;
constexpr double kZMax = 8.0;
constexpr float kScaleStep = 1.2F;
constexpr float kScaleStep2 = 1.44F;
constexpr double kPoseNoise = 0.01;
constexpr double kPointNoise = 0.05;
constexpr float kOutlierShiftPx = 60.0F;
constexpr std::uint32_t kOutlierPointStride = 37;  // every 37th point has one corrupted observation
constexpr int kOutlierKeyFrame = 6;                // observed by points whose window covers it

struct Outlier final {
  int keyFrame = 0;
  std::uint32_t keypoint = 0;
};

struct World final {
  Map map;
  std::vector<KeyFrameId> keyFrames;
  std::vector<Outlier> outliers;
};

Sophus::SE3d truePose(int k) { return {Sophus::SO3d(), Eigen::Vector3d(-kSpacing * k, 0.0, 0.0)}; }

World makeWorld() {
  std::mt19937 rng(kSeed);  // NOLINT(bugprone-random-generator-seed): deterministic tests
  std::uniform_real_distribution<double> distX(0.0, kXRange);
  std::uniform_real_distribution<double> distY(-1.0, 1.0);
  std::uniform_real_distribution<double> distZ(kZMin, kZMax);
  std::normal_distribution<double> unit(0.0, 1.0);

  std::vector<KeyFrame> frames(kNumKeyFrames);
  for (int k = 0; k < kNumKeyFrames; ++k) {
    KeyFrame& frame = frames.at(static_cast<std::size_t>(k));
    frame.tcw = truePose(k);
    frame.camera = {.fx = kFocal, .fy = kFocal, .cx = kCenterU, .cy = kCenterV, .bf = kBaselineFocal};
    frame.scaleFactors = {1.0F, kScaleStep, kScaleStep2};
    frame.descriptors = cv::Mat::zeros(static_cast<int>(kNumPoints), static_cast<int>(kDescriptorBytes), CV_8UC1);
    frame.keypoints.resize(kNumPoints);
    frame.uRight.assign(kNumPoints, -1.0F);
    frame.depth.assign(kNumPoints, -1.0F);
  }
  World world;
  std::vector<Eigen::Vector3d> trueXyz;
  std::vector<std::pair<int, int>> windows;  // [first, last] keyframe per point
  const int numStarts = kNumKeyFrames - kWindow + 1;
  for (std::uint32_t i = 0; i < kNumPoints; ++i) {
    const int first = static_cast<int>(i) % numStarts;
    const int last = first + kWindow - 1;
    const Eigen::Vector3d pointW(kSpacing * first + distX(rng), distY(rng), distZ(rng));
    trueXyz.push_back(pointW);
    windows.emplace_back(first, last);
    for (int k = first; k <= last; ++k) {
      KeyFrame& frame = frames.at(static_cast<std::size_t>(k));
      const Eigen::Vector3d pc = truePose(k) * pointW;
      const double pixelU = (kFocal * pc.x() / pc.z()) + kCenterU;
      const double pixelV = (kFocal * pc.y() / pc.z()) + kCenterV;
      cv::KeyPoint& keypoint = frame.keypoints.at(i);
      keypoint.pt = {static_cast<float>(pixelU), static_cast<float>(pixelV)};
      keypoint.octave = static_cast<int>(i % kNumOctaves);
      frame.uRight.at(i) = static_cast<float>(pixelU - (kBaselineFocal / pc.z()));
      if (i % kOutlierPointStride == 0 && k == std::clamp(kOutlierKeyFrame, first, last)) {
        keypoint.pt.x += kOutlierShiftPx;
        world.outliers.push_back({.keyFrame = k, .keypoint = i});
      }
    }
  }
  for (int k = 0; k < kNumKeyFrames; ++k) {
    KeyFrame frame = std::move(frames.at(static_cast<std::size_t>(k)));
    if (k != 0) {  // keyframe 0 is the gauge anchor
      Eigen::Matrix<double, kPoseDof, 1> noise;
      for (int d = 0; d < kPoseDof; ++d) noise[d] = kPoseNoise * unit(rng);
      frame.tcw = Sophus::SE3d::exp(noise) * frame.tcw;
    }
    world.keyFrames.push_back(world.map.addKeyFrame(std::move(frame)));
  }
  for (std::uint32_t i = 0; i < kNumPoints; ++i) {
    const auto [first, last] = windows.at(i);
    const Eigen::Vector3d noisy = trueXyz.at(i) + kPointNoise * Eigen::Vector3d(unit(rng), unit(rng), unit(rng));
    const MapPointId point = world.map.addMapPoint(noisy, world.keyFrames.at(static_cast<std::size_t>(first)), i);
    for (int k = first + 1; k <= last; ++k) {
      world.map.addObservation(point, world.keyFrames.at(static_cast<std::size_t>(k)), i);
    }
  }
  for (const KeyFrameId keyFrame : world.keyFrames) {
    world.map.updateCovisibility(keyFrame);
  }
  return world;
}

// Sum of squared left-image reprojection errors over the observations present in the map.
double reprojectionError(const Map& map, const std::vector<KeyFrameId>& keyFrames) {
  double sum = 0.0;
  for (const KeyFrameId handle : keyFrames) {
    const KeyFrame* frame = map.keyFrame(handle);
    if (frame == nullptr) continue;
    for (std::size_t i = 0; i < frame->points.size(); ++i) {
      if (!frame->points.at(i).valid()) continue;
      const MapPoint* point = map.mapPoint(frame->points.at(i));
      if (point == nullptr) continue;
      const Eigen::Vector3d pc = frame->tcw * point->positionW;
      const Eigen::Vector2d proj(kFocal * pc.x() / pc.z() + kCenterU, kFocal * pc.y() / pc.z() + kCenterV);
      const cv::Point2f pt = frame->keypoints.at(i).pt;
      sum += (proj - Eigen::Vector2d(pt.x, pt.y)).squaredNorm();
    }
  }
  return sum;
}

// Number of map points shared by each pair of keyframes, from the keyframes' point tables.
std::map<std::pair<std::uint64_t, std::uint64_t>, int> sharedCounts(const Map& map,
                                                                    const std::vector<KeyFrameId>& keyFrames) {
  std::map<MapPointId, std::vector<std::uint64_t>> seenBy;
  for (const KeyFrameId handle : keyFrames) {
    const KeyFrame* frame = map.keyFrame(handle);
    if (frame == nullptr) continue;
    for (const MapPointId point : frame->points) {
      if (point.valid()) seenBy[point].push_back(frame->serial);
    }
  }
  std::map<std::pair<std::uint64_t, std::uint64_t>, int> counts;
  for (const auto& [point, serials] : seenBy) {
    for (const std::uint64_t a : serials) {
      for (const std::uint64_t b : serials) {
        if (a < b) ++counts[{a, b}];
      }
    }
  }
  return counts;
}

// Number of covisibility edges whose weight differs from the real shared-point count.
int staleEdges(const Map& map, const std::vector<KeyFrameId>& keyFrames) {
  const auto counts = sharedCounts(map, keyFrames);
  int stale = 0;
  for (const KeyFrameId handle : keyFrames) {
    const KeyFrame* frame = map.keyFrame(handle);
    if (frame == nullptr) continue;
    for (const CovisibilityEdge& edge : frame->covisibility) {
      const auto key = std::minmax(frame->serial, edge.serial);
      const auto found = counts.find({key.first, key.second});
      const int real = found == counts.end() ? 0 : found->second;
      if (real != edge.weight) ++stale;
    }
  }
  return stale;
}

}  // namespace

// gtest macros expand to branches and inflate the complexity count.
// NOLINTNEXTLINE(readability-function-cognitive-complexity)
TEST(LocalBaIntegration, ReducesErrorAndKeepsMapConsistent) {
  World world = makeWorld();
  ASSERT_TRUE(world.map.invariantViolations().empty());
  ASSERT_FALSE(world.outliers.empty());
  const double before = reprojectionError(world.map, world.keyFrames);

  const std::optional<LocalBaInput> maybeInput = buildLocalBaInput(world.map, world.keyFrames.at(kCurrentKeyFrame));
  ASSERT_TRUE(maybeInput.has_value());
  const LocalBaInput& input = *maybeInput;
  const optim::LocalBaResult result = optim::localBundleAdjustment(input.problem, input.camera);
  ASSERT_FALSE(result.stopped);
  const LocalBaApplyStats stats = applyLocalBa(world.map, input, result);

  EXPECT_GT(stats.posesUpdated, 0);
  EXPECT_GT(stats.pointsUpdated, 0);
  EXPECT_EQ(stats.observationsErased, static_cast<int>(result.outliers.size()));
  EXPECT_LT(reprojectionError(world.map, world.keyFrames), before);
  EXPECT_TRUE(world.map.invariantViolations().empty());
}

// gtest macros expand to branches and inflate the complexity count.
// NOLINTNEXTLINE(readability-function-cognitive-complexity)
TEST(LocalBaIntegration, RemovesOutlierObservationsAndKeepsFixedKeyFrames) {
  World world = makeWorld();
  std::vector<std::pair<KeyFrameId, Sophus::SE3d>> fixedBefore;
  const std::optional<LocalBaInput> maybeInput = buildLocalBaInput(world.map, world.keyFrames.at(kCurrentKeyFrame));
  ASSERT_TRUE(maybeInput.has_value());
  const LocalBaInput& input = *maybeInput;
  for (std::size_t k = 0; k < input.keyFrames.size(); ++k) {
    if (input.problem.keyFrames.at(k).fixed) {
      const KeyFrame* fixedFrame = world.map.keyFrame(input.keyFrames.at(k));
      ASSERT_NE(fixedFrame, nullptr);
      fixedBefore.emplace_back(input.keyFrames.at(k), fixedFrame->tcw);
    }
  }
  ASSERT_FALSE(fixedBefore.empty());
  const optim::LocalBaResult result = optim::localBundleAdjustment(input.problem, input.camera);
  (void)applyLocalBa(world.map, input, result);

  // Every corrupted observation that was part of the problem is gone from the map.
  int checked = 0;
  for (const Outlier& outlier : world.outliers) {
    const KeyFrameId handle = world.keyFrames.at(static_cast<std::size_t>(outlier.keyFrame));
    const bool inProblem = std::ranges::find(input.keyFrames, handle) != input.keyFrames.end();
    if (!inProblem) continue;
    ++checked;
    const KeyFrame* outlierFrame = world.map.keyFrame(handle);
    ASSERT_NE(outlierFrame, nullptr);
    EXPECT_FALSE(outlierFrame->points.at(outlier.keypoint).valid())
        << "keyframe " << outlier.keyFrame << " keypoint " << outlier.keypoint;
  }
  EXPECT_GT(checked, 0);
  // Fixed keyframes are bit-identical.
  for (const auto& [handle, pose] : fixedBefore) {
    const KeyFrame* fixedFrame = world.map.keyFrame(handle);
    ASSERT_NE(fixedFrame, nullptr);
    EXPECT_EQ(fixedFrame->tcw.matrix(), pose.matrix());
  }
  EXPECT_TRUE(world.map.invariantViolations().empty());
}

// gtest macros expand to branches and inflate the complexity count.
// NOLINTNEXTLINE(readability-function-cognitive-complexity)
TEST(LocalBaIntegration, CovisibilityWeightsMatchSharedPointsAfterApply) {
  World world = makeWorld();
  ASSERT_EQ(staleEdges(world.map, world.keyFrames), 0);
  const std::optional<LocalBaInput> maybeInput = buildLocalBaInput(world.map, world.keyFrames.at(kCurrentKeyFrame));
  ASSERT_TRUE(maybeInput.has_value());
  const optim::LocalBaResult result = optim::localBundleAdjustment(maybeInput->problem, maybeInput->camera);
  const LocalBaApplyStats stats = applyLocalBa(world.map, *maybeInput, result);
  ASSERT_GT(stats.observationsErased, 0);
  ASSERT_TRUE(world.map.invariantViolations().empty());  // mirrored edges stay consistent with each other

  EXPECT_EQ(staleEdges(world.map, world.keyFrames), 0);  // applyLocalBa refreshed the edges
}

}  // namespace orb

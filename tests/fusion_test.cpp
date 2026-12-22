// Fusion of duplicate map points (SearchInNeighbors) on synthetic stereo-camera data. Three keyframes A (current), B, C
// along x see 20 shared seed points (they make the keyframes covisible) and a few special points.
#include "mapping/fusion.hpp"

#include "core/stereo_camera.hpp"
#include "features/brief_pattern.hpp"
#include "map/keyframe.hpp"
#include "map/map.hpp"

#include <gtest/gtest.h>
#include <opencv2/core/hal/interface.h>
#include <opencv2/core/mat.hpp>
#include <opencv2/core/types.hpp>
#include <sophus/se3.hpp>

#include <Eigen/Core>
#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <initializer_list>
#include <random>
#include <utility>
#include <vector>

namespace orb {
namespace {

constexpr std::uint32_t kNumSeeds = 20;
// Special keypoints (the same index in every keyframe):
constexpr std::uint32_t kDuplicate = 20;  // D1: A only; D2: B and C. D2 has more observations and survives.
constexpr std::uint32_t kLoner = 21;      // P: A only; B and C have a keypoint without a point: gets two links.
constexpr std::uint32_t kTie = 22;        // E1: A only (older); E2: B only. Tie on the count: E1 survives.
constexpr std::uint32_t kNumKeypoints = 23;
constexpr std::size_t kNumKeyFrames = 3;
constexpr double kFocal = 435.0;
constexpr double kCenterU = 367.0;
constexpr double kCenterV = 252.0;
constexpr double kBaselineFocal = 47.9;
constexpr double kSpacing = 0.3;
constexpr double kXMax = 2.0;
constexpr double kZMin = 3.0;
constexpr double kZMax = 8.0;
constexpr double kDuplicateShift = 0.005;  // D2 is 5 mm away from D1
constexpr float kScaleStep = 1.2F;
constexpr float kScaleStep2 = 1.44F;
constexpr int kOctave = 1;
constexpr int kSeed = 5;
constexpr std::size_t kFrameA = 0;
constexpr std::size_t kFrameB = 1;
constexpr std::size_t kFrameC = 2;
constexpr int kMaxByte = 255;

Sophus::SE3d cameraAt(double offsetX) { return {Sophus::SO3d(), Eigen::Vector3d(-offsetX, 0.0, 0.0)}; }

struct World final {
  Map map;
  std::array<KeyFrameId, kNumKeyFrames> keyFrames;
  std::vector<Eigen::Vector3d> truePoints;
  // Map points of the special cases (invalid where the case has none).
  MapPointId duplicateA;  // D1
  MapPointId duplicateB;  // D2
  MapPointId loner;       // P
  MapPointId tieA;        // E1
  MapPointId tieB;        // E2
};

KeyFrame emptyKeyFrame(const Sophus::SE3d& tcw) {
  KeyFrame keyFrame;
  keyFrame.tcw = tcw;
  keyFrame.camera = {.fx = kFocal, .fy = kFocal, .cx = kCenterU, .cy = kCenterV, .bf = kBaselineFocal};
  keyFrame.scaleFactors = {1.0F, kScaleStep, kScaleStep2};
  keyFrame.descriptors = cv::Mat::zeros(static_cast<int>(kNumKeypoints), kDescriptorBytes, CV_8UC1);
  keyFrame.keypoints.resize(kNumKeypoints);
  keyFrame.uRight.assign(kNumKeypoints, -1.0F);
  keyFrame.depth.assign(kNumKeypoints, -1.0F);
  return keyFrame;
}

// `withSpecials` = false builds only the seeds.
World buildWorld(bool withSpecials, double backShiftB, int octaveB) {
  std::mt19937 rng(kSeed);  // NOLINT(bugprone-random-generator-seed): deterministic tests
  std::uniform_real_distribution<double> distX(0.0, kXMax);
  std::uniform_real_distribution<double> distY(-1.0, 1.0);
  std::uniform_real_distribution<double> distZ(kZMin, kZMax);
  std::uniform_int_distribution<int> distByte(0, kMaxByte);

  World world;
  std::array<KeyFrame, kNumKeyFrames> frames;
  for (std::size_t k = 0; k < kNumKeyFrames; ++k) {
    frames.at(k) = emptyKeyFrame(cameraAt(kSpacing * static_cast<double>(k)));
  }
  frames.at(kFrameB).tcw.translation().z() += backShiftB;  // camera B moves away from the points
  const std::uint32_t numKeypoints = withSpecials ? kNumKeypoints : kNumSeeds;
  for (std::uint32_t i = 0; i < numKeypoints; ++i) {
    const Eigen::Vector3d pointW(distX(rng), distY(rng), distZ(rng));
    world.truePoints.push_back(pointW);
    std::array<std::uint8_t, kDescriptorBytes> descriptor{};
    for (std::uint8_t& byte : descriptor) {
      byte = static_cast<std::uint8_t>(distByte(rng));
    }
    for (KeyFrame& frame : frames) {
      const Eigen::Vector2d pixel = frame.camera.project(frame.tcw * pointW);
      frame.keypoints.at(i).pt = {static_cast<float>(pixel.x()), static_cast<float>(pixel.y())};
      frame.keypoints.at(i).octave = &frame == &frames.at(kFrameB) ? octaveB : kOctave;
      for (int byte = 0; byte < kDescriptorBytes; ++byte) {
        frame.descriptors.at<std::uint8_t>(static_cast<int>(i), byte) = descriptor.at(static_cast<std::size_t>(byte));
      }
    }
  }
  if (!withSpecials) {
    for (KeyFrame& frame : frames) {
      frame.keypoints.resize(kNumSeeds);
      frame.descriptors = frame.descriptors.rowRange(0, static_cast<int>(kNumSeeds)).clone();
      frame.uRight.resize(kNumSeeds);
      frame.depth.resize(kNumSeeds);
    }
  }
  for (std::size_t k = 0; k < kNumKeyFrames; ++k) {
    world.keyFrames.at(k) = world.map.addKeyFrame(std::move(frames.at(k)));
  }

  const auto addPoint = [&](const Eigen::Vector3d& position, std::initializer_list<std::size_t> seenBy,
                            std::uint32_t keypoint) {
    MapPointId point;
    for (const std::size_t frameIndex : seenBy) {
      if (!point.valid()) {
        point = world.map.addMapPoint(position, world.keyFrames.at(frameIndex), keypoint);
      } else {
        world.map.addObservation(point, world.keyFrames.at(frameIndex), keypoint);
      }
    }
    world.map.updateMapPoint(point);
    return point;
  };
  for (std::uint32_t i = 0; i < kNumSeeds; ++i) {
    addPoint(world.truePoints.at(i), {kFrameA, kFrameB, kFrameC}, i);
  }
  if (withSpecials) {
    const Eigen::Vector3d shift(kDuplicateShift, 0.0, 0.0);
    world.duplicateA = addPoint(world.truePoints.at(kDuplicate), {kFrameA}, kDuplicate);
    world.duplicateB = addPoint(world.truePoints.at(kDuplicate) + shift, {kFrameB, kFrameC}, kDuplicate);
    world.loner = addPoint(world.truePoints.at(kLoner), {kFrameA}, kLoner);
    world.tieA = addPoint(world.truePoints.at(kTie), {kFrameA}, kTie);
    world.tieB = addPoint(world.truePoints.at(kTie) + shift, {kFrameB}, kTie);
  }
  world.map.updateCovisibility(world.keyFrames.at(kFrameA));
  return world;
}

World makeWorld(bool withSpecials = true) { return buildWorld(withSpecials, 0.0, kOctave); }

TEST(Fusion, MergesDuplicateKeepsPointWithMoreObservations) {
  World world = makeWorld();
  const FusionPlan plan = searchInNeighbors(world.map, world.keyFrames.at(kFrameA));
  EXPECT_FALSE(plan.merges.empty());
  const FusionStats stats = applyFusion(world.map, world.keyFrames.at(kFrameA), plan);
  EXPECT_EQ(stats.pointsMerged, 2);  // the duplicate and the tie

  EXPECT_TRUE(world.map.invariantViolations().empty());
  // D1 (1 observation) is gone, D2 (2) took over its observation in A.
  EXPECT_EQ(world.map.mapPoint(world.duplicateA), nullptr);
  const MapPoint* kept = world.map.mapPoint(world.duplicateB);
  ASSERT_NE(kept, nullptr);
  EXPECT_EQ(kept->observations.size(), kNumKeyFrames);
  const KeyFrame* frameA = world.map.keyFrame(world.keyFrames.at(kFrameA));
  ASSERT_NE(frameA, nullptr);
  EXPECT_EQ(frameA->points.at(kDuplicate), world.duplicateB);
}

TEST(Fusion, TieKeepsTheOlderPoint) {
  World world = makeWorld();
  applyFusion(world.map, world.keyFrames.at(kFrameA), searchInNeighbors(world.map, world.keyFrames.at(kFrameA)));
  // E1 (older) survives with A, B and C (C by a link).
  const MapPoint* older = world.map.mapPoint(world.tieA);
  ASSERT_NE(older, nullptr);
  EXPECT_EQ(world.map.mapPoint(world.tieB), nullptr);
  EXPECT_EQ(older->observations.size(), kNumKeyFrames);
}

TEST(Fusion, LinksAddObservationsToPointsSeenByOneKeyFrame) {
  World world = makeWorld();
  applyFusion(world.map, world.keyFrames.at(kFrameA), searchInNeighbors(world.map, world.keyFrames.at(kFrameA)));
  const MapPoint* loner = world.map.mapPoint(world.loner);
  ASSERT_NE(loner, nullptr);
  EXPECT_EQ(loner->observations.size(), kNumKeyFrames);
  // 20 seeds + duplicate + loner + tie.
  EXPECT_EQ(world.map.mapPoints().size(), kNumSeeds + 3U);
}

TEST(Fusion, CovisibilityMatchesSharedPointsAfterwards) {
  World world = makeWorld();
  applyFusion(world.map, world.keyFrames.at(kFrameA), searchInNeighbors(world.map, world.keyFrames.at(kFrameA)));
  const KeyFrame* frameA = world.map.keyFrame(world.keyFrames.at(kFrameA));
  ASSERT_NE(frameA, nullptr);
  ASSERT_EQ(frameA->covisibility.size(), 2U);  // B and C share every point
  EXPECT_EQ(frameA->covisibility.front().weight, static_cast<int>(kNumSeeds) + 3);
  EXPECT_EQ(frameA->covisibility.back().weight, static_cast<int>(kNumSeeds) + 3);
}

TEST(Fusion, ApplyingThePlanTwiceChangesNothingMore) {
  World world = makeWorld();
  const FusionPlan plan = searchInNeighbors(world.map, world.keyFrames.at(kFrameA));
  applyFusion(world.map, world.keyFrames.at(kFrameA), plan);
  const std::size_t numPoints = world.map.mapPoints().size();
  const FusionStats again = applyFusion(world.map, world.keyFrames.at(kFrameA), plan);
  EXPECT_EQ(again.pointsMerged, 0);
  EXPECT_EQ(again.observationsAdded, 0);
  EXPECT_EQ(world.map.mapPoints().size(), numPoints);
  EXPECT_TRUE(world.map.invariantViolations().empty());
  // A new search finds nothing left to do.
  const FusionPlan next = searchInNeighbors(world.map, world.keyFrames.at(kFrameA));
  EXPECT_TRUE(next.merges.empty());
  EXPECT_TRUE(next.links.empty());
}

TEST(Fusion, NothingToFuseWhenAllPointsAreShared) {
  World world = makeWorld(false);
  const FusionPlan plan = searchInNeighbors(world.map, world.keyFrames.at(kFrameA));
  EXPECT_TRUE(plan.merges.empty());
  EXPECT_TRUE(plan.links.empty());
  const FusionStats stats = applyFusion(world.map, world.keyFrames.at(kFrameA), plan);
  EXPECT_EQ(stats.pointsMerged, 0);
  EXPECT_TRUE(world.map.invariantViolations().empty());
}

TEST(Fusion, StaleCurrentGivesAnEmptyPlan) {
  World world = makeWorld();
  const KeyFrameId stale = world.keyFrames.at(kFrameA);
  world.map.clear();
  const FusionPlan plan = searchInNeighbors(world.map, stale);
  EXPECT_TRUE(plan.merges.empty());
  EXPECT_TRUE(plan.links.empty());
}

TEST(Fusion, StalePointsInThePlanAreSkipped) {
  World world = makeWorld();
  const FusionPlan plan = searchInNeighbors(world.map, world.keyFrames.at(kFrameA));
  world.map.eraseMapPoint(world.duplicateB);  // the survivor of the duplicate case vanishes before the apply
  applyFusion(world.map, world.keyFrames.at(kFrameA), plan);
  EXPECT_TRUE(world.map.invariantViolations().empty());
}

TEST(Fusion, MergeAddsTheSearchCountsOfTheDroppedPoint) {
  World world = makeWorld();
  world.map.addPointSearchCounts(world.duplicateA, 9, 3);  // visible 10, found 4
  world.map.addPointSearchCounts(world.duplicateB, 4, 2);  // visible 5, found 3
  applyFusion(world.map, world.keyFrames.at(kFrameA), searchInNeighbors(world.map, world.keyFrames.at(kFrameA)));
  const MapPoint* kept = world.map.mapPoint(world.duplicateB);
  ASSERT_NE(kept, nullptr);
  EXPECT_EQ(kept->visible, 15);
  EXPECT_EQ(kept->found, 7);
}

TEST(Fusion, PointJustBeyondItsMaxDistanceIsStillFused) {
  // Camera B backs off so that the loner is 1.3 times as far as in A. Its max distance is 1.2 times the distance in A
  // (keypoints of level 1), so only the original's 1.2 margin on the max distance lets it through. B's keypoint is on
  // level 0, the level predicted that far out.
  constexpr double kBeyondMax = 1.3;
  World probe = makeWorld();
  const double loneDistance = probe.truePoints.at(kLoner).norm();  // camera A sits at the origin
  World world = buildWorld(true, (kBeyondMax - 1.0) * loneDistance, 0);
  const FusionPlan plan = searchInNeighbors(world.map, world.keyFrames.at(kFrameA));
  const bool linkedToB = std::ranges::any_of(plan.links, [&](const FusionLink& link) {
    return link.point == world.loner && link.keyFrame == world.keyFrames.at(kFrameB);
  });
  EXPECT_TRUE(linkedToB);
}

}  // namespace
}  // namespace orb

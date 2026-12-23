// Local mapping step (`processKeyFrame`) on synthetic stereo data: keyframes on a line, seed points seen by all of them
// (they make the keyframes covisible), new points that only have keypoints (to be triangulated).
#include "mapping/local_mapping.hpp"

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
#include <cstddef>
#include <cstdint>
#include <random>
#include <stop_token>
#include <string>
#include <tuple>
#include <utility>
#include <vector>

// gtest macros expand to branches that inflate the complexity of every TestBody.
// NOLINTBEGIN(readability-function-cognitive-complexity)

namespace orb {
namespace {

constexpr double kFocal = 435.0;
constexpr double kCenterU = 367.0;
constexpr double kCenterV = 252.0;
constexpr double kBaselineFocal = 47.9;  // stereo baseline 0.11 m
constexpr double kThDepth = 35.0;
constexpr double kSpacing = 0.5;  // between keyframes [m]
constexpr double kXMax = 2.0;
constexpr double kZMin = 3.0;
constexpr double kZMax = 8.0;
constexpr float kScaleStep = 1.2F;
constexpr float kScaleStep2 = 1.44F;
constexpr int kOctave = 1;
constexpr int kSeed = 11;
constexpr int kMaxByte = 255;
constexpr std::uint32_t kNumSeeds = 20;  // >= 15 shared points: covisible
constexpr std::uint32_t kNumNew = 25;
constexpr std::size_t kNumKeyFrames = 3;
constexpr std::size_t kCullingKeyFrames = 5;
constexpr std::uint32_t kCullingSeeds = 40;
constexpr double kPositionTolerance = 1e-2;
constexpr double kPoseShift = 0.02;  // [m] error put on one keyframe pose
constexpr int kPointVisible = 99;    // search counts that make a point fail the found-ratio rule

struct World final {
  Map map;
  std::vector<KeyFrameId> keyFrames;  ///< Oldest first; the last one is the "new" keyframe.
  std::vector<Eigen::Vector3d> truePoints;
};

Sophus::SE3d cameraAt(double offsetX) { return {Sophus::SO3d(), Eigen::Vector3d(-offsetX, 0.0, 0.0)}; }

KeyFrame emptyKeyFrame(const Sophus::SE3d& tcw, std::uint32_t numKeypoints) {
  KeyFrame keyFrame;
  keyFrame.tcw = tcw;
  keyFrame.camera = {.fx = kFocal, .fy = kFocal, .cx = kCenterU, .cy = kCenterV, .bf = kBaselineFocal};
  keyFrame.thDepth = kThDepth;
  keyFrame.scaleFactors = {1.0F, kScaleStep, kScaleStep2};
  keyFrame.descriptors = cv::Mat::zeros(static_cast<int>(numKeypoints), kDescriptorBytes, CV_8UC1);
  keyFrame.keypoints.resize(numKeypoints);
  keyFrame.uRight.assign(numKeypoints, -1.0F);
  keyFrame.depth.assign(numKeypoints, -1.0F);
  return keyFrame;
}

void observe(KeyFrame& keyFrame, std::uint32_t slot, const Eigen::Vector3d& pointW,
             const std::vector<std::uint8_t>& descriptor) {
  const Eigen::Vector3d pointCam = keyFrame.tcw * pointW;
  const Eigen::Vector2d pixel = keyFrame.camera.project(pointCam);
  cv::KeyPoint& keypoint = keyFrame.keypoints.at(slot);
  keypoint.pt = {static_cast<float>(pixel.x()), static_cast<float>(pixel.y())};
  keypoint.octave = kOctave;
  for (int byte = 0; byte < kDescriptorBytes; ++byte) {
    keyFrame.descriptors.at<std::uint8_t>(static_cast<int>(slot), byte) = descriptor.at(static_cast<std::size_t>(byte));
  }
  keyFrame.uRight.at(slot) = static_cast<float>(pixel.x() - (kBaselineFocal / pointCam.z()));
  keyFrame.depth.at(slot) = static_cast<float>(pointCam.z());
}

// `numKeyFrames` keyframes `kSpacing` apart, all with the same keypoint slots: slot i < numSeeds is a map point seen by
// every keyframe, the other slots are keypoints without a point.
World makeWorld(std::size_t numKeyFrames, std::uint32_t numSeeds, std::uint32_t numNew) {
  std::mt19937 rng(kSeed);  // NOLINT(bugprone-random-generator-seed): deterministic tests
  std::uniform_real_distribution<double> distX(0.0, kXMax);
  std::uniform_real_distribution<double> distY(-1.0, 1.0);
  std::uniform_real_distribution<double> distZ(kZMin, kZMax);
  std::uniform_int_distribution<int> distByte(0, kMaxByte);

  const std::uint32_t numKeypoints = numSeeds + numNew;
  std::vector<KeyFrame> frames;
  frames.reserve(numKeyFrames);
  for (std::size_t k = 0; k < numKeyFrames; ++k) {
    frames.push_back(emptyKeyFrame(cameraAt(kSpacing * static_cast<double>(k)), numKeypoints));
  }
  World world;
  for (std::uint32_t i = 0; i < numKeypoints; ++i) {
    const Eigen::Vector3d pointW(distX(rng), distY(rng), distZ(rng));
    world.truePoints.push_back(pointW);
    std::vector<std::uint8_t> descriptor(kDescriptorBytes);
    for (std::uint8_t& byte : descriptor) {
      byte = static_cast<std::uint8_t>(distByte(rng));
    }
    for (KeyFrame& frame : frames) {
      observe(frame, i, pointW, descriptor);
    }
  }
  for (KeyFrame& frame : frames) {
    world.keyFrames.push_back(world.map.addKeyFrame(std::move(frame)));
  }
  for (std::uint32_t i = 0; i < numSeeds; ++i) {
    const MapPointId point = world.map.addMapPoint(world.truePoints.at(i), world.keyFrames.front(), i);
    for (std::size_t k = 1; k < numKeyFrames; ++k) {
      world.map.addObservation(point, world.keyFrames.at(k), i);
    }
    world.map.updateMapPoint(point);
  }
  for (const KeyFrameId keyFrame : world.keyFrames) {
    world.map.updateCovisibility(keyFrame);
  }
  return world;
}

// The map as the tracker holds it: behind a SharedMap (moved in through a write, the way tracking fills it).
struct SharedWorld final {
  SharedMap map;
  std::vector<KeyFrameId> keyFrames;
  std::vector<Eigen::Vector3d> truePoints;
};

void load(SharedWorld& shared, World world) {
  shared.keyFrames = world.keyFrames;
  shared.truePoints = world.truePoints;
  shared.map.write([&](Map& live) { live = std::move(world.map); });
}

std::string firstViolation(const SharedMap& map) {
  return map.read([](const Map& view) {
    const std::vector<std::string> violations = view.invariantViolations();
    return violations.empty() ? std::string{} : violations.front();
  });
}

Sophus::SE3d poseOf(const SharedMap& map, KeyFrameId keyFrame) {
  return map.read([&](const Map& view) {
    const KeyFrame* found = view.keyFrame(keyFrame);
    return found != nullptr ? found->tcw : Sophus::SE3d();
  });
}

std::size_t pointCount(const SharedMap& map) {
  return map.read([](const Map& view) { return view.mapPoints().size(); });
}

LocalMappingParams noStages() {
  LocalMappingParams params;
  params.processNewKeyFrame = false;
  params.cullPoints = false;
  params.triangulate = false;
  params.fuse = false;
  params.localBa = false;
  params.cullKeyFrames = false;
  return params;
}

LocalMappingParams only(bool LocalMappingParams::* stage) {
  LocalMappingParams params = noStages();
  params.*stage = true;
  return params;
}

TEST(LocalMapping, FullStepAddsPointsAndKeepsTheMapConsistent) {
  SharedWorld world;
  load(world, makeWorld(kNumKeyFrames, kNumSeeds, kNumNew));
  const KeyFrameId current = world.keyFrames.back();
  ASSERT_EQ(pointCount(world.map), kNumSeeds);

  const LocalMappingStats stats = processKeyFrame(world.map, current);
  EXPECT_EQ(firstViolation(world.map), "");
  EXPECT_EQ(stats.pointsTriangulated, static_cast<int>(kNumNew));
  EXPECT_EQ(pointCount(world.map), kNumSeeds + kNumNew);
  EXPECT_GT(stats.pointsRefreshed, 0);
  EXPECT_GT(stats.observationsFused, 0);  // the third keyframe gets the new points as links
  EXPECT_TRUE(stats.baRan);
  EXPECT_EQ(stats.pointsCulled, 0);
  EXPECT_EQ(stats.keyFramesCulled, 0);

  // The new points sit where the truth is (the geometry is exact, BA keeps them there).
  world.map.read([&](const Map& view) {
    const KeyFrame* frame = view.keyFrame(current);
    ASSERT_NE(frame, nullptr);
    for (std::uint32_t i = kNumSeeds; i < kNumSeeds + kNumNew; ++i) {
      const MapPoint* point = view.mapPoint(frame->points.at(i));
      ASSERT_NE(point, nullptr) << "keypoint " << i;
      EXPECT_LT((point->positionW - world.truePoints.at(i)).norm(), kPositionTolerance) << "keypoint " << i;
    }
  });
}

TEST(LocalMapping, StoppedTokenSkipsBundleAdjustmentOnly) {
  // Same map twice, one pose of a middle keyframe is wrong. Without a stop request local BA pulls it back; with one
  // the stage is skipped and the pose stays, while the other stages still run.
  const auto run = [](const std::stop_token& token) {
    SharedWorld world;
    load(world, makeWorld(kNumKeyFrames, kNumSeeds, kNumNew));
    const KeyFrameId middle = world.keyFrames.at(1);
    world.map.write([&](Map& live) { live.setKeyFramePose(middle, cameraAt(kSpacing + kPoseShift)); });
    const Sophus::SE3d before = poseOf(world.map, middle);
    const LocalMappingStats stats = processKeyFrame(world.map, world.keyFrames.back(), {}, token);
    EXPECT_EQ(firstViolation(world.map), "");
    return std::tuple{stats, before, poseOf(world.map, middle)};
  };

  const auto [freeStats, freeBefore, freeAfter] = run({});
  EXPECT_TRUE(freeStats.baRan);
  EXPECT_GT((freeAfter.translation() - freeBefore.translation()).norm(), 1e-6);

  std::stop_source const source;
  source.request_stop();
  const auto [stoppedStats, stoppedBefore, stoppedAfter] = run(source.get_token());
  EXPECT_FALSE(stoppedStats.baRan);
  EXPECT_EQ(stoppedStats.baPosesUpdated, 0);
  EXPECT_EQ(stoppedAfter.translation(), stoppedBefore.translation());
  EXPECT_EQ(stoppedStats.pointsTriangulated, static_cast<int>(kNumNew));  // the other stages ran
}

TEST(LocalMapping, AllStagesOffChangesNothing) {
  SharedWorld world;
  load(world, makeWorld(kNumKeyFrames, kNumSeeds, kNumNew));
  const std::uint64_t revision = world.map.read([](const Map& view) { return view.revision(); });
  const LocalMappingStats stats = processKeyFrame(world.map, world.keyFrames.back(), noStages());
  EXPECT_EQ(stats.pointsRefreshed + stats.pointsCulled + stats.pointsTriangulated + stats.pointsMerged +
                stats.observationsFused + stats.keyFramesCulled,
            0);
  EXPECT_FALSE(stats.baRan);
  EXPECT_EQ(world.map.read([](const Map& view) { return view.revision(); }), revision);
}

TEST(LocalMapping, StaleKeyFrameDoesNothing) {
  SharedWorld world;
  load(world, makeWorld(kNumKeyFrames, kNumSeeds, kNumNew));
  const KeyFrameId stale = world.keyFrames.back();
  world.map.write([&](Map& live) { live.eraseKeyFrame(stale); });
  const std::uint64_t revision = world.map.read([](const Map& view) { return view.revision(); });
  const LocalMappingStats stats = processKeyFrame(world.map, stale);
  EXPECT_FALSE(stats.baRan);
  EXPECT_EQ(stats.pointsTriangulated, 0);
  EXPECT_EQ(world.map.read([](const Map& view) { return view.revision(); }), revision);
}

TEST(LocalMapping, TriangulationStageAloneCreatesThePoints) {
  SharedWorld world;
  load(world, makeWorld(kNumKeyFrames, kNumSeeds, kNumNew));
  const LocalMappingStats stats =
      processKeyFrame(world.map, world.keyFrames.back(), only(&LocalMappingParams::triangulate));
  EXPECT_EQ(stats.pointsTriangulated, static_cast<int>(kNumNew));
  EXPECT_FALSE(stats.baRan);
  EXPECT_EQ(stats.pointsMerged + stats.observationsFused, 0);
  EXPECT_EQ(firstViolation(world.map), "");
}

TEST(LocalMapping, BundleAdjustmentOnlyPresetRunsJustBa) {
  SharedWorld world;
  load(world, makeWorld(kNumKeyFrames, kNumSeeds, kNumNew));
  const LocalMappingStats stats =
      processKeyFrame(world.map, world.keyFrames.back(), LocalMappingParams::bundleAdjustmentOnly());
  EXPECT_TRUE(stats.baRan);
  EXPECT_EQ(stats.pointsTriangulated, 0);
  EXPECT_EQ(pointCount(world.map), kNumSeeds);
  EXPECT_EQ(firstViolation(world.map), "");
}

TEST(LocalMapping, CullingStageDropsAPointThatWasVisibleButNeverFound) {
  SharedWorld world;
  load(world, makeWorld(kNumKeyFrames, kNumSeeds, 0));
  const MapPointId doomed = world.map.read([&](const Map& view) {
    const KeyFrame* frame = view.keyFrame(world.keyFrames.back());
    return frame != nullptr ? frame->points.at(0) : MapPointId{};
  });
  ASSERT_TRUE(doomed.valid());
  world.map.write([&](Map& live) { live.addPointSearchCounts(doomed, kPointVisible, 0); });  // found 1 of 100
  const LocalMappingStats stats =
      processKeyFrame(world.map, world.keyFrames.back(), only(&LocalMappingParams::cullPoints));
  EXPECT_EQ(stats.pointsCulled, 1);
  EXPECT_EQ(pointCount(world.map), kNumSeeds - 1);
  EXPECT_EQ(world.map.read([&](const Map& view) { return view.mapPoint(doomed) == nullptr; }), true);
  EXPECT_EQ(firstViolation(world.map), "");
}

TEST(LocalMapping, KeyFrameCullingStageDropsRedundantKeyFramesAndKeepsTheOrigin) {
  // Five keyframes that all see the same 40 close points: the middle ones carry nothing the others lack.
  SharedWorld world;
  load(world, makeWorld(kCullingKeyFrames, kCullingSeeds, 0));
  const LocalMappingStats stats =
      processKeyFrame(world.map, world.keyFrames.back(), only(&LocalMappingParams::cullKeyFrames));
  EXPECT_GE(stats.keyFramesCulled, 1);
  EXPECT_EQ(firstViolation(world.map), "");
  world.map.read([&](const Map& view) {
    EXPECT_NE(view.keyFrame(world.keyFrames.front()), nullptr);  // the origin stays
    EXPECT_NE(view.keyFrame(world.keyFrames.back()), nullptr);   // so does the one being processed
    EXPECT_EQ(view.keyFrames().size(), kCullingKeyFrames - static_cast<std::size_t>(stats.keyFramesCulled));
  });
}

// A BA that stops mid-solve still writes back what it reached (the original does too).
TEST(LocalMapping, BaStoppedMidSolveAppliesThePartialResult) {
  SharedWorld world;
  load(world, makeWorld(kNumKeyFrames, kNumSeeds, kNumNew));
  const KeyFrameId middle = world.keyFrames.at(1);
  world.map.write([&](Map& live) { live.setKeyFramePose(middle, cameraAt(kSpacing + kPoseShift)); });
  const double errorBefore = (poseOf(world.map, middle).translation() - cameraAt(kSpacing).translation()).norm();

  std::stop_source source;
  LocalMappingParams params = only(&LocalMappingParams::localBa);
  params.ba.onIteration = [&source](int iteration) {
    if (iteration >= 1) {
      source.request_stop();
    }
  };
  const LocalMappingStats stats = processKeyFrame(world.map, world.keyFrames.back(), params, source.get_token());
  EXPECT_TRUE(stats.baRan);
  EXPECT_TRUE(stats.baStopped);
  EXPECT_GT(stats.baPosesUpdated, 0);
  const double errorAfter = (poseOf(world.map, middle).translation() - cameraAt(kSpacing).translation()).norm();
  EXPECT_LT(errorAfter, errorBefore);  // progress kept, not discarded
  EXPECT_EQ(firstViolation(world.map), "");
}

// A stopped token (a keyframe waits behind this one) skips fusion and keyframe culling, as the original does.
TEST(LocalMapping, BacklogSkipsFusionAndKeyFrameCulling) {
  SharedWorld fusing;
  load(fusing, makeWorld(kNumKeyFrames, kNumSeeds, kNumNew));
  std::stop_source const source;
  source.request_stop();
  const LocalMappingStats stats = processKeyFrame(fusing.map, fusing.keyFrames.back(), {}, source.get_token());
  EXPECT_EQ(stats.pointsTriangulated, static_cast<int>(kNumNew));  // triangulation always runs
  EXPECT_EQ(stats.pointsMerged + stats.observationsFused, 0);
  EXPECT_FALSE(stats.baRan);

  SharedWorld culling;
  load(culling, makeWorld(kCullingKeyFrames, kCullingSeeds, 0));
  const LocalMappingStats cullStats = processKeyFrame(culling.map, culling.keyFrames.back(),
                                                      only(&LocalMappingParams::cullKeyFrames), source.get_token());
  EXPECT_EQ(cullStats.keyFramesCulled, 0);
  EXPECT_EQ(culling.map.read([](const Map& view) { return view.keyFrames().size(); }), kCullingKeyFrames);
}

// Keyframes created after the processed one (they wait in the queue) are never culled before their turn.
TEST(LocalMapping, KeyFrameCullingLeavesNewerKeyFramesAlone) {
  SharedWorld world;
  load(world, makeWorld(kCullingKeyFrames, kCullingSeeds, 0));
  const LocalMappingStats stats =
      processKeyFrame(world.map, world.keyFrames.at(1), only(&LocalMappingParams::cullKeyFrames));
  EXPECT_EQ(stats.keyFramesCulled, 0);  // 0 is the origin, 2..4 are newer
  EXPECT_EQ(world.map.read([](const Map& view) { return view.keyFrames().size(); }), kCullingKeyFrames);
  EXPECT_EQ(firstViolation(world.map), "");
}

}  // namespace
}  // namespace orb

// NOLINTEND(readability-function-cognitive-complexity)

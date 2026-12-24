#include "map/map_snapshot.hpp"

#include "core/snapshot.hpp"
#include "features/brief_pattern.hpp"
#include "map/keyframe.hpp"
#include "map/map.hpp"

#include <gtest/gtest.h>
#include <opencv2/core/hal/interface.h>
#include <opencv2/core/mat.hpp>
#include <sophus/se3.hpp>
#include <sophus/so3.hpp>

#include <Eigen/Core>
#include <array>
#include <cstddef>
#include <cstdint>
#include <numbers>
#include <vector>

// Test data and assertions: fixture numbers, indices into containers of known size (a wrong one fails the test), and
// gtest macros that inflate the complexity of every TestBody.
// NOLINTBEGIN(cppcoreguidelines-avoid-magic-numbers,readability-magic-numbers,cppcoreguidelines-pro-bounds-avoid-unchecked-container-access,readability-function-cognitive-complexity,cppcoreguidelines-non-private-member-variables-in-classes,misc-non-private-member-variables-in-classes)

namespace {

constexpr int kKeypoints = 60;

orb::KeyFrame keyFrameAt(const Sophus::SE3d& tcw) {
  orb::KeyFrame keyFrame;
  keyFrame.tcw = tcw;
  keyFrame.scaleFactors = {1.0F};
  keyFrame.keypoints.resize(kKeypoints);
  keyFrame.uRight.assign(kKeypoints, -1.0F);
  keyFrame.depth.assign(kKeypoints, -1.0F);
  keyFrame.descriptors = cv::Mat::zeros(kKeypoints, orb::kDescriptorBytes, CV_8UC1);
  return keyFrame;
}

/// Adds `count` points on keypoints `first` ... seen by both keyframes, all at `position`.
void addShared(orb::Map& map, orb::KeyFrameId from, orb::KeyFrameId other, std::uint32_t first, std::uint32_t count,
               const Eigen::Vector3d& position) {
  for (std::uint32_t keypoint = first; keypoint < first + count; ++keypoint) {
    ASSERT_TRUE(map.addObservation(map.addMapPoint(position, from, keypoint), other, keypoint));
  }
}

}  // namespace

TEST(MakeMapSnapshot, EmptyMapGivesNoCameraAndNoEdges) {
  const orb::MapSnapshot snapshot = orb::makeMapSnapshot(orb::Map{});
  EXPECT_TRUE(snapshot.keyFramePoses.empty());
  EXPECT_TRUE(snapshot.points.empty());
  EXPECT_TRUE(snapshot.covisEdges.empty());
  EXPECT_TRUE(snapshot.treeEdges.empty());
  EXPECT_EQ(snapshot.currentPose, (std::array<float, 12>{}));
}

TEST(MakeMapSnapshot, PosesAreCameraToWorldRowMajor) {
  orb::Map map;
  // The camera sits at (1, 2, 3), rotated by 90 degrees about z.
  const Sophus::SE3d twc(Sophus::SO3d::rotZ(std::numbers::pi / 2), Eigen::Vector3d(1, 2, 3));
  map.addKeyFrame(keyFrameAt(twc.inverse()));
  const orb::MapSnapshot snapshot = orb::makeMapSnapshot(map, twc.inverse());
  const std::array<float, 12> expected{0, -1, 0, 1, 1, 0, 0, 2, 0, 0, 1, 3};
  ASSERT_EQ(snapshot.keyFramePoses.size(), 1U);
  for (std::size_t i = 0; i < expected.size(); ++i) {
    EXPECT_NEAR(snapshot.keyFramePoses.at(0).at(i), expected.at(i), 1e-6F) << i;
    EXPECT_NEAR(snapshot.currentPose.at(i), expected.at(i), 1e-6F) << i;
  }
}

TEST(MakeMapSnapshot, EdgesUseSnapshotIndicesWhenSlotsHaveHoles) {
  orb::Map map;
  std::array<orb::KeyFrameId, 4> ids{};
  for (std::size_t i = 0; i < ids.size(); ++i) {
    ids.at(i) = map.addKeyFrame(keyFrameAt({Sophus::SO3d(), Eigen::Vector3d(-static_cast<double>(i), 0, 0)}));
  }
  const Eigen::Vector3d position(0.5, -1, 4);
  addShared(map, ids.at(0), ids.at(2), 0, 20, position);
  addShared(map, ids.at(2), ids.at(3), 20, 16, position);
  for (const orb::KeyFrameId keyFrame : ids) {
    map.updateCovisibility(keyFrame);
  }
  ASSERT_TRUE(map.eraseKeyFrame(ids.at(1)));  // slot 1 is empty: ids.at(2) and ids.at(3) move to positions 1 and 2

  const orb::MapSnapshot snapshot = orb::makeMapSnapshot(map);
  ASSERT_EQ(snapshot.keyFramePoses.size(), 3U);
  EXPECT_FLOAT_EQ(snapshot.keyFramePoses.at(1).at(3), 2.0F);
  EXPECT_FLOAT_EQ(snapshot.keyFramePoses.at(2).at(3), 3.0F);
  using Edges = std::vector<std::array<std::uint32_t, 2>>;
  EXPECT_EQ(snapshot.covisEdges, (Edges{{0, 1}, {1, 2}}));  // each pair once
  EXPECT_EQ(snapshot.covisWeights, (std::vector<float>{20.0F, 16.0F}));
  EXPECT_EQ(snapshot.treeEdges, (Edges{{0, 1}, {1, 2}}));  // parent, child
  ASSERT_EQ(snapshot.points.size(), 3U * 36U);
  EXPECT_EQ(snapshot.pointFlags.size(), 36U);
  EXPECT_FLOAT_EQ(snapshot.points.at(0), 0.5F);
  EXPECT_FLOAT_EQ(snapshot.points.at(1), -1.0F);
  EXPECT_FLOAT_EQ(snapshot.points.at(2), 4.0F);
}

TEST(MakeMapSnapshot, IsACopyThatLaterMapChangesDoNotTouch) {
  orb::SharedMap shared;
  const orb::KeyFrameId keyFrame = shared.write([](orb::Map& map) { return map.addKeyFrame(keyFrameAt({})); });
  const orb::MapSnapshot snapshot = shared.read([](const orb::Map& map) { return orb::makeMapSnapshot(map); });
  shared.write([&](orb::Map& map) {
    map.setKeyFramePose(keyFrame, {Sophus::SO3d(), Eigen::Vector3d(5, 5, 5)});
    map.clear();
  });
  ASSERT_EQ(snapshot.keyFramePoses.size(), 1U);
  EXPECT_FLOAT_EQ(snapshot.keyFramePoses.at(0).at(3), 0.0F);
}

// NOLINTEND(cppcoreguidelines-avoid-magic-numbers,readability-magic-numbers,cppcoreguidelines-pro-bounds-avoid-unchecked-container-access,readability-function-cognitive-complexity,cppcoreguidelines-non-private-member-variables-in-classes,misc-non-private-member-variables-in-classes)

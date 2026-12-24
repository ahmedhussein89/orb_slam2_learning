#include "io/map_file.hpp"

#include "features/brief_pattern.hpp"
#include "io/io_error.hpp"
#include "map/keyframe.hpp"
#include "map/map.hpp"
#include "map/map_point.hpp"

#include <gtest/gtest.h>
#include <opencv2/core.hpp>
#include <opencv2/core/base.hpp>
#include <opencv2/core/hal/interface.h>
#include <opencv2/core/mat.hpp>
#include <opencv2/core/types.hpp>
#include <sophus/se3.hpp>
#include <sophus/so3.hpp>

#include <Eigen/Core>
#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <ios>
#include <iterator>
#include <stdexcept>
#include <string>
#include <vector>

namespace fs = std::filesystem;

// Test data and assertions: fixture numbers, indices into containers of known size (a wrong one fails the test), and
// gtest macros that inflate the complexity of every TestBody.
// NOLINTBEGIN(cppcoreguidelines-avoid-magic-numbers,readability-magic-numbers,cppcoreguidelines-pro-bounds-avoid-unchecked-container-access,readability-function-cognitive-complexity,cppcoreguidelines-non-private-member-variables-in-classes,misc-non-private-member-variables-in-classes)

namespace {

constexpr int kKeypoints = 60;

orb::KeyFrame makeKeyFrame(int seed) {
  orb::KeyFrame keyFrame;
  keyFrame.timestampNs = 1403636579763555584 + seed;
  keyFrame.tcw = {Sophus::SO3d::exp(Eigen::Vector3d(0.1 * seed, -0.2, 0.3)), Eigen::Vector3d(seed, 1.0 / 3, -2)};
  keyFrame.camera = {.fx = 435.2, .fy = 435.3, .cx = 367.4, .cy = 252.2, .bf = 47.9};
  keyFrame.thDepth = 3.85;
  keyFrame.scaleFactors = {1.0F, 1.2F, 1.44F};
  keyFrame.descriptors = cv::Mat(kKeypoints, orb::kDescriptorBytes, CV_8UC1);
  for (int i = 0; i < kKeypoints; ++i) {
    const auto offset = static_cast<float>(i);
    keyFrame.keypoints.emplace_back(offset + 0.25F, offset * 2.0F, 31.0F, 45.0F + offset, 7.5F, i % 3, i);
    keyFrame.uRight.push_back(i % 2 == 0 ? offset - 1.5F : -1.0F);
    keyFrame.depth.push_back(i % 2 == 0 ? offset + 0.5F : -1.0F);
    keyFrame.descriptors.row(i).setTo(cv::Scalar(static_cast<double>((seed * 50) + i)));
  }
  return keyFrame;
}

/// Four keyframes, points shared between neighbours, and holes in both arenas (an erased keyframe and points), so that
/// slot IDs and file positions differ. Keyframe 2 and 0 have a bag of words, added in this order.
orb::Map makeMap() {
  orb::Map map;
  std::array<orb::KeyFrameId, 5> ids{};
  for (std::size_t i = 0; i < ids.size(); ++i) {
    ids.at(i) = map.addKeyFrame(makeKeyFrame(static_cast<int>(i)));
  }
  std::uint32_t keypoint = 0;
  for (const auto& [from, other, count] :
       {std::array<std::size_t, 3>{0, 1, 5}, {0, 2, 20}, {2, 3, 17}, {3, 4, 3}}) {  // the last pair: one weak edge
    for (std::size_t i = 0; i < count; ++i, ++keypoint) {
      const orb::MapPointId point =
          map.addMapPoint(Eigen::Vector3d(0.1 * keypoint, 1.0 / 7, 5), ids.at(from), keypoint);
      map.addObservation(point, ids.at(other), keypoint);
      map.updateMapPoint(point);
      map.addPointSearchCounts(point, static_cast<int>(i), 1);
    }
  }
  for (const orb::KeyFrameId keyFrame : ids) {
    map.updateCovisibility(keyFrame);
  }
  map.setKeyFrameBow(ids.at(0), {{7, 0.25}, {9, 0.75}}, {{3, {0, 5}}, {4, {59}}});
  map.setKeyFrameBow(ids.at(2), {{9, 1.0}}, {{3, {1}}});
  map.eraseKeyFrame(ids.at(1));
  map.eraseMapPoint(map.mapPoints().ids().at(6));
  return map;
}

/// Dereferences a lookup; throws (a test failure) for a stale ID, so the tests never dereference null.
template <class T>
const T& checked(const T* object) {
  if (object == nullptr) {
    throw std::runtime_error("stale ID");
  }
  return *object;
}

void expectSameKeyFrame(const orb::KeyFrame& lhs, const orb::KeyFrame& rhs) {
  EXPECT_EQ(lhs.serial, rhs.serial);
  EXPECT_EQ(lhs.timestampNs, rhs.timestampNs);
  EXPECT_EQ(lhs.tcw.params(), rhs.tcw.params());  // bit for bit
  EXPECT_EQ(lhs.camera.fx, rhs.camera.fx);
  EXPECT_EQ(lhs.camera.bf, rhs.camera.bf);
  EXPECT_EQ(lhs.thDepth, rhs.thDepth);
  EXPECT_EQ(lhs.scaleFactors, rhs.scaleFactors);
  EXPECT_EQ(lhs.uRight, rhs.uRight);
  EXPECT_EQ(lhs.depth, rhs.depth);
  EXPECT_EQ(cv::norm(lhs.descriptors, rhs.descriptors, cv::NORM_INF), 0.0);
  ASSERT_EQ(lhs.keypoints.size(), rhs.keypoints.size());
  for (std::size_t i = 0; i < lhs.keypoints.size(); ++i) {
    EXPECT_EQ(lhs.keypoints.at(i).pt, rhs.keypoints.at(i).pt);
    EXPECT_EQ(lhs.keypoints.at(i).angle, rhs.keypoints.at(i).angle);
    EXPECT_EQ(lhs.keypoints.at(i).octave, rhs.keypoints.at(i).octave);
    EXPECT_EQ(lhs.keypoints.at(i).class_id, rhs.keypoints.at(i).class_id);
    EXPECT_EQ(lhs.points.at(i).valid(), rhs.points.at(i).valid());
  }
  EXPECT_EQ(lhs.bow, rhs.bow);
  EXPECT_EQ(lhs.bowFeatures, rhs.bowFeatures);
  EXPECT_EQ(lhs.children.size(), rhs.children.size());
  ASSERT_EQ(lhs.covisibility.size(), rhs.covisibility.size());
  for (std::size_t i = 0; i < lhs.covisibility.size(); ++i) {
    EXPECT_EQ(lhs.covisibility.at(i).serial, rhs.covisibility.at(i).serial);
    EXPECT_EQ(lhs.covisibility.at(i).weight, rhs.covisibility.at(i).weight);
  }
}

void expectSamePoint(const orb::MapPoint& lhs, const orb::MapPoint& rhs) {
  EXPECT_EQ(lhs.serial, rhs.serial);
  EXPECT_EQ(lhs.positionW, rhs.positionW);
  EXPECT_EQ(lhs.descriptor, rhs.descriptor);
  EXPECT_EQ(lhs.normal, rhs.normal);
  EXPECT_EQ(lhs.minDistance, rhs.minDistance);
  EXPECT_EQ(lhs.maxDistance, rhs.maxDistance);
  EXPECT_EQ(lhs.observations.size(), rhs.observations.size());
  EXPECT_EQ(lhs.visible, rhs.visible);
  EXPECT_EQ(lhs.found, rhs.found);
}

std::string slurp(const fs::path& path) {
  std::ifstream input(path, std::ios::binary);
  return {std::istreambuf_iterator<char>(input), std::istreambuf_iterator<char>()};
}

void spill(const fs::path& path, const std::string& bytes) {
  std::ofstream(path, std::ios::binary | std::ios::trunc) << bytes;
}

class MapFileTest : public ::testing::Test {
 protected:
  void SetUp() override {
    dir = fs::temp_directory_path() /
          ("orb_map_file_" + std::string(::testing::UnitTest::GetInstance()->current_test_info()->name()));
    fs::create_directories(dir);
  }
  void TearDown() override { fs::remove_all(dir); }
  fs::path dir;
};

}  // namespace

TEST_F(MapFileTest, RoundTripKeepsEverything) {
  const orb::Map map = makeMap();
  ASSERT_TRUE(map.invariantViolations().empty());
  ASSERT_TRUE(orb::saveMap(dir / "a.map", map));
  auto loaded = orb::loadMap(dir / "a.map");
  ASSERT_TRUE(loaded) << loaded.error().message;
  EXPECT_TRUE(loaded->invariantViolations().empty());

  const auto keyFrames = map.keyFrames().ids();
  const auto loadedKeyFrames = loaded->keyFrames().ids();
  ASSERT_EQ(keyFrames.size(), 4U);
  ASSERT_EQ(loadedKeyFrames.size(), keyFrames.size());
  for (std::size_t i = 0; i < keyFrames.size(); ++i) {
    const orb::KeyFrame& original = checked(map.keyFrame(keyFrames.at(i)));
    const orb::KeyFrame& copy = checked(loaded->keyFrame(loadedKeyFrames.at(i)));
    expectSameKeyFrame(original, copy);
    const orb::KeyFrame* parent = map.keyFrame(original.parent);
    const orb::KeyFrame* copyParent = loaded->keyFrame(copy.parent);
    ASSERT_EQ(parent == nullptr, copyParent == nullptr);
    if (parent != nullptr && copyParent != nullptr) {
      EXPECT_EQ(parent->serial, copyParent->serial);
    }
  }
  const auto points = map.mapPoints().ids();
  const auto loadedPoints = loaded->mapPoints().ids();
  ASSERT_GT(points.size(), 30U);
  ASSERT_EQ(loadedPoints.size(), points.size());
  for (std::size_t i = 0; i < points.size(); ++i) {
    expectSamePoint(checked(map.mapPoint(points.at(i))), checked(loaded->mapPoint(loadedPoints.at(i))));
  }
  EXPECT_EQ(checked(loaded->keyFrame(loaded->spanningTreeRoot())).serial,
            checked(map.keyFrame(map.spanningTreeRoot())).serial);
  EXPECT_EQ(loaded->keyFrameDatabase().size(), 2U);
  EXPECT_EQ(loaded->keyFrameDatabase().keyFramesWithWord(9).size(), 2U);

  // Saving the loaded map gives the same bytes.
  ASSERT_TRUE(orb::saveMap(dir / "b.map", *loaded));
  EXPECT_EQ(slurp(dir / "a.map"), slurp(dir / "b.map"));
}

TEST_F(MapFileTest, LoadedMapKeepsWorking) {
  ASSERT_TRUE(orb::saveMap(dir / "a.map", makeMap()));
  auto loaded = orb::loadMap(dir / "a.map");
  ASSERT_TRUE(loaded);
  std::uint64_t newest = 0;
  loaded->keyFrames().forEach(
      [&](orb::KeyFrameId, const orb::KeyFrame& object) { newest = std::max(newest, object.serial); });
  loaded->mapPoints().forEach(
      [&](orb::MapPointId, const orb::MapPoint& object) { newest = std::max(newest, object.serial); });
  const orb::KeyFrameId added = loaded->addKeyFrame(makeKeyFrame(9));
  EXPECT_GT(checked(loaded->keyFrame(added)).serial, newest);
  EXPECT_TRUE(loaded->eraseKeyFrame(loaded->spanningTreeRoot()));
  EXPECT_TRUE(loaded->invariantViolations().empty());
}

TEST_F(MapFileTest, EmptyMapRoundTrips) {
  ASSERT_TRUE(orb::saveMap(dir / "a.map", orb::Map{}));
  const auto loaded = orb::loadMap(dir / "a.map");
  ASSERT_TRUE(loaded) << loaded.error().message;
  EXPECT_TRUE(loaded->keyFrames().empty());
  EXPECT_FALSE(loaded->spanningTreeRoot().valid());
}

TEST_F(MapFileTest, MissingFileAndUnwritablePathAreErrors) {
  const auto missing = orb::loadMap(dir / "none.map");
  ASSERT_FALSE(missing);
  EXPECT_EQ(missing.error().code, orb::IoErrc::NotFound);
  const auto unwritable = orb::saveMap(dir / "no_such_dir" / "a.map", orb::Map{});
  ASSERT_FALSE(unwritable);
  EXPECT_EQ(unwritable.error().code, orb::IoErrc::OpenFailed);
}

TEST_F(MapFileTest, TruncatedAndForeignFilesAreMalformed) {
  ASSERT_TRUE(orb::saveMap(dir / "a.map", makeMap()));
  const std::string bytes = slurp(dir / "a.map");
  for (std::size_t size = 0; size < bytes.size(); size += 97) {
    spill(dir / "cut.map", bytes.substr(0, size));
    const auto loaded = orb::loadMap(dir / "cut.map");
    ASSERT_FALSE(loaded) << size;
    EXPECT_EQ(loaded.error().code, orb::IoErrc::Malformed);
  }
  spill(dir / "long.map", bytes + "x");
  EXPECT_FALSE(orb::loadMap(dir / "long.map"));
}

// Any single damaged byte either is refused or gives a map that still holds its invariants; it never crashes.
TEST_F(MapFileTest, DamagedBytesNeverGiveAnInconsistentMap) {
  ASSERT_TRUE(orb::saveMap(dir / "a.map", makeMap()));
  const std::string bytes = slurp(dir / "a.map");
  for (std::size_t i = 0; i < bytes.size(); i += 101) {
    std::string damaged = bytes;
    damaged.at(i) = static_cast<char>(~damaged.at(i));
    spill(dir / "bad.map", damaged);
    if (const auto loaded = orb::loadMap(dir / "bad.map"); loaded) {
      EXPECT_TRUE(loaded->invariantViolations().empty()) << i;
    }
  }
}

// NOLINTEND(cppcoreguidelines-avoid-magic-numbers,readability-magic-numbers,cppcoreguidelines-pro-bounds-avoid-unchecked-container-access,readability-function-cognitive-complexity,cppcoreguidelines-non-private-member-variables-in-classes,misc-non-private-member-variables-in-classes)

#include "map/frame.hpp"

#include "features/orb_extractor.hpp"
#include "test_images.hpp"

#include <gtest/gtest.h>
#include <opencv2/core.hpp>

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <vector>

namespace {

constexpr int kWidth = 752;
constexpr int kHeight = 480;

orb::ImageBounds imageBounds() {
  return {.minX = 0.0F, .maxX = static_cast<float>(kWidth), .minY = 0.0F, .maxY = static_cast<float>(kHeight)};
}

// Rectified EuRoC intrinsics.
orb::StereoCamera euroc() { return {.fx = 435.2047, .fy = 435.2047, .cx = 367.4517, .cy = 252.2009, .bf = 47.9064}; }

/// A frame with random keypoints (some slightly outside the image), levels 0..7. Only the fields that the grid needs.
orb::Frame randomFrame(int nKeypoints, std::uint64_t seed) {
  cv::RNG rng(seed);
  orb::Frame frame;
  for (int i = 0; i < nKeypoints; ++i) {
    cv::KeyPoint kp;
    kp.pt = {static_cast<float>(rng.uniform(-5.0, kWidth + 5.0)), static_cast<float>(rng.uniform(-5.0, kHeight + 5.0))};
    kp.octave = rng.uniform(0, 8);
    frame.keypoints.push_back(kp);
  }
  frame.grid = orb::buildKeypointGrid(frame.keypoints, imageBounds());
  return frame;
}

bool insideImage(const cv::Point2f& p) { return p.x >= 0.0F && p.x < kWidth && p.y >= 0.0F && p.y < kHeight; }

}  // namespace

TEST(KeypointGrid, HasFixedSizeAndKeepsEveryInsideKeypointExactlyOnce) {
  const orb::Frame frame = randomFrame(2000, 1);
  const orb::KeypointGrid& grid = frame.grid;
  ASSERT_EQ(grid.cellStart.size(), static_cast<std::size_t>(64 * 48 + 1));
  EXPECT_EQ(grid.cellStart.front(), 0U);
  EXPECT_EQ(grid.cellStart.back(), grid.indices.size());
  EXPECT_TRUE(std::ranges::is_sorted(grid.cellStart));

  std::vector<int> seen(frame.keypoints.size(), 0);
  for (const std::uint32_t index : grid.indices) ++seen[index];
  for (std::size_t i = 0; i < frame.keypoints.size(); ++i) {
    EXPECT_EQ(seen[i], insideImage(frame.keypoints[i].pt) ? 1 : 0) << "keypoint " << i;
  }
}

TEST(KeypointGrid, CellMembershipFollowsPosition) {
  const orb::Frame frame = randomFrame(2000, 2);
  const orb::KeypointGrid& grid = frame.grid;
  const float cellWidth = static_cast<float>(kWidth) / 64.0F;
  const float cellHeight = static_cast<float>(kHeight) / 48.0F;

  for (int cellY = 0; cellY < 48; ++cellY) {
    for (int cellX = 0; cellX < 64; ++cellX) {
      for (const std::uint32_t index : grid.cell(cellX, cellY)) {
        const cv::Point2f p = frame.keypoints[index].pt;
        EXPECT_GE(p.x, static_cast<float>(cellX) * cellWidth - 1e-3F);
        EXPECT_LT(p.x, static_cast<float>(cellX + 1) * cellWidth + 1e-3F);
        EXPECT_GE(p.y, static_cast<float>(cellY) * cellHeight - 1e-3F);
        EXPECT_LT(p.y, static_cast<float>(cellY + 1) * cellHeight + 1e-3F);
      }
    }
  }
}

TEST(KeypointGrid, CellsListIndicesInIncreasingOrder) {
  const orb::Frame frame = randomFrame(2000, 3);
  for (int cellY = 0; cellY < 48; ++cellY) {
    for (int cellX = 0; cellX < 64; ++cellX) {
      const auto cell = frame.grid.cell(cellX, cellY);
      EXPECT_TRUE(std::ranges::is_sorted(cell));
    }
  }
}

TEST(KeypointGrid, IsDeterministicAndEmptyForNoKeypoints) {
  const orb::Frame a = randomFrame(500, 8);
  const orb::Frame b = randomFrame(500, 8);
  EXPECT_EQ(a.grid.cellStart, b.grid.cellStart);
  EXPECT_EQ(a.grid.indices, b.grid.indices);

  const orb::KeypointGrid none = orb::buildKeypointGrid({}, imageBounds());
  EXPECT_FALSE(none.empty());
  EXPECT_TRUE(none.indices.empty());
  EXPECT_TRUE(orb::featuresInArea(none, {}, 100.0F, 100.0F, 50.0F).empty());
  EXPECT_TRUE(orb::KeypointGrid().empty());
}

TEST(KeypointGrid, KeypointOnTheBoundsEdgesIsAssignedToTheCorrectCell) {
  std::vector<cv::KeyPoint> kps(4);
  kps[0].pt = {0.0F, 0.0F};                                 // first cell
  kps[1].pt = {static_cast<float>(kWidth) - 0.01F, 0.0F};   // last column
  kps[2].pt = {0.0F, static_cast<float>(kHeight) - 0.01F};  // last row
  kps[3].pt = {static_cast<float>(kWidth) + 0.5F, 10.0F};   // right of maxX: [minX, maxX) excludes it
  const orb::KeypointGrid grid = orb::buildKeypointGrid(kps, imageBounds());
  EXPECT_EQ(grid.cell(0, 0).size(), 1U);
  EXPECT_EQ(grid.cell(63, 0).size(), 1U);
  EXPECT_EQ(grid.cell(0, 47).size(), 1U);
  EXPECT_EQ(grid.indices.size(), 3U);
}

TEST(KeypointGrid, NanAndHugeCoordinatesAreSkippedWithoutUndefinedBehaviour) {
  constexpr float kNan = std::numeric_limits<float>::quiet_NaN();
  constexpr float kInf = std::numeric_limits<float>::infinity();
  std::vector<cv::KeyPoint> kps(6);
  kps[0].pt = {kNan, 10.0F};
  kps[1].pt = {10.0F, kNan};
  kps[2].pt = {kInf, 10.0F};
  kps[3].pt = {-kInf, 10.0F};
  kps[4].pt = {1e30F, -1e30F};
  kps[5].pt = {100.0F, 100.0F};  // the only valid one
  const orb::KeypointGrid grid = orb::buildKeypointGrid(kps, imageBounds());
  ASSERT_EQ(grid.indices.size(), 1U);
  EXPECT_EQ(grid.indices[0], 5U);

  // Queries with NaN / infinite / huge values find nothing or the valid keypoint, but never crash.
  EXPECT_TRUE(orb::featuresInArea(grid, kps, kNan, 100.0F, 20.0F).empty());
  EXPECT_TRUE(orb::featuresInArea(grid, kps, 100.0F, 100.0F, kNan).empty());
  EXPECT_TRUE(orb::featuresInArea(grid, kps, kInf, 100.0F, 20.0F).empty());
  EXPECT_TRUE(orb::featuresInArea(grid, kps, -kInf, -kInf, 20.0F).empty());
  EXPECT_TRUE(orb::featuresInArea(grid, kps, 1e30F, 1e30F, 20.0F).empty());
  EXPECT_EQ(orb::featuresInArea(grid, kps, 100.0F, 100.0F, kInf), std::vector<std::uint32_t>{5});
  EXPECT_EQ(orb::featuresInArea(grid, kps, 100.0F, 100.0F, 1e30F), std::vector<std::uint32_t>{5});
}

TEST(FeaturesInArea, MatchesBruteForce) {
  const orb::Frame frame = randomFrame(3000, 4);
  cv::RNG rng(99);

  for (int trial = 0; trial < 300; ++trial) {
    const auto x = static_cast<float>(rng.uniform(-30.0, kWidth + 30.0));  // includes queries partly outside
    const auto y = static_cast<float>(rng.uniform(-30.0, kHeight + 30.0));
    const auto radius = static_cast<float>(rng.uniform(1.0, 80.0));
    const int minLevel = rng.uniform(0, 4);
    const int maxLevel = trial % 3 == 0 ? -1 : rng.uniform(minLevel, 8);

    std::vector<std::uint32_t> expected;
    for (std::size_t i = 0; i < frame.keypoints.size(); ++i) {
      const cv::KeyPoint& kp = frame.keypoints[i];
      if (!insideImage(kp.pt)) continue;  // not in the grid
      if (kp.octave < minLevel || (maxLevel >= 0 && kp.octave > maxLevel)) continue;
      if (std::abs(kp.pt.x - x) < radius && std::abs(kp.pt.y - y) < radius) {
        expected.push_back(static_cast<std::uint32_t>(i));
      }
    }

    std::vector<std::uint32_t> found = orb::featuresInArea(frame, x, y, radius, minLevel, maxLevel);
    std::ranges::sort(found);
    EXPECT_EQ(found, expected) << "query (" << x << ", " << y << ") r=" << radius << " levels " << minLevel << ".."
                               << maxLevel;
  }
}

TEST(FeaturesInArea, QueryFarOutsideTheImageFindsNothing) {
  const orb::Frame frame = randomFrame(500, 5);
  EXPECT_TRUE(orb::featuresInArea(frame, -500.0F, 100.0F, 20.0F).empty());
  EXPECT_TRUE(orb::featuresInArea(frame, 100.0F, 5000.0F, 20.0F).empty());
  EXPECT_TRUE(orb::featuresInArea(frame, 5000.0F, 5000.0F, 20.0F).empty());
}

TEST(FeaturesInArea, LevelRangeFiltersKeypoints) {
  orb::Frame frame;
  for (int level = 0; level < 4; ++level) {
    cv::KeyPoint kp;
    kp.pt = {100.0F, 100.0F};
    kp.octave = level;
    frame.keypoints.push_back(kp);
  }
  frame.grid = orb::buildKeypointGrid(frame.keypoints, imageBounds());

  EXPECT_EQ(orb::featuresInArea(frame, 100.0F, 100.0F, 5.0F, 0, -1).size(), 4U);
  EXPECT_EQ(orb::featuresInArea(frame, 100.0F, 100.0F, 5.0F, 2, -1).size(), 2U);
  EXPECT_EQ(orb::featuresInArea(frame, 100.0F, 100.0F, 5.0F, 1, 2).size(), 2U);
  EXPECT_EQ(orb::featuresInArea(frame, 100.0F, 100.0F, 5.0F, 3, 3).size(), 1U);
  EXPECT_TRUE(orb::featuresInArea(frame, 100.0F, 100.0F, 5.0F, 5, -1).empty());
}

TEST(FeaturesInArea, IsDeterministic) {
  const orb::Frame frame = randomFrame(1000, 6);
  EXPECT_EQ(orb::featuresInArea(frame, 300.0F, 200.0F, 60.0F), orb::featuresInArea(frame, 300.0F, 200.0F, 60.0F));
}

TEST(FeaturesInArea, GridOverloadsAndOutputVectorGiveTheFrameResult) {
  const orb::Frame frame = randomFrame(1500, 7);
  const std::vector<std::uint32_t> expected = orb::featuresInArea(frame, 250.0F, 180.0F, 40.0F, 1, 5);
  ASSERT_FALSE(expected.empty());
  EXPECT_EQ(orb::featuresInArea(frame.grid, frame.keypoints, 250.0F, 180.0F, 40.0F, 1, 5), expected);

  // The output vector is cleared on each call (no stale results from the previous query) and keeps its capacity.
  std::vector<std::uint32_t> found = {1234567U};
  orb::featuresInArea(frame.grid, frame.keypoints, 250.0F, 180.0F, 40.0F, 1, 5, found);
  EXPECT_EQ(found, expected);
  const auto* storage = found.data();
  orb::featuresInArea(frame.grid, frame.keypoints, -500.0F, 0.0F, 10.0F, 0, -1, found);
  EXPECT_TRUE(found.empty());
  orb::featuresInArea(frame.grid, frame.keypoints, 250.0F, 180.0F, 40.0F, 1, 5, found);
  EXPECT_EQ(found, expected);
  EXPECT_EQ(found.data(), storage);
}

TEST(FeaturesInArea, ResultOrderIsRowByRowThenIndexOrderInTheCell) {
  std::vector<cv::KeyPoint> kps(4);
  // Cells are 11.75 px wide and 10 px high: x 94..105.75 is cell column 8, x 82.25..94 column 7.
  kps[0].pt = {105.0F, 105.0F};  // cell (8, 10)
  kps[1].pt = {100.5F, 95.0F};   // cell (8, 9): the row above is visited first
  kps[2].pt = {105.5F, 105.5F};  // cell (8, 10), higher index than 0
  kps[3].pt = {90.0F, 105.0F};   // cell (7, 10): same row as 0, the cell to the left comes first
  const orb::KeypointGrid grid = orb::buildKeypointGrid(kps, imageBounds());
  EXPECT_EQ(orb::featuresInArea(grid, kps, 100.0F, 100.0F, 20.0F), (std::vector<std::uint32_t>{1, 3, 0, 2}));
}

TEST(Frame, UnprojectKeypointFromGivenDepth) {
  const orb::StereoCamera camera = euroc();
  orb::Frame frame;
  frame.camera = camera;

  // A keypoint at (400, 250) with disparity 20 px: depth = bf / disparity = 47.9064 / 20.
  cv::KeyPoint kp;
  kp.pt = {400.0F, 250.0F};
  frame.keypoints.push_back(kp);
  const double disparity = 20.0;
  frame.uRight.push_back(400.0F - static_cast<float>(disparity));
  frame.depth.push_back(static_cast<float>(camera.depth(disparity).value_or(-1.0)));
  EXPECT_NEAR(frame.depth[0], 47.9064 / 20.0, 1e-5);

  // Unprojecting gives a point at that depth, and projecting it back gives the keypoint and the right x.
  const auto point = orb::unprojectKeypoint(frame, 0);
  if (!point) {
    FAIL() << "keypoint with a stereo depth must unproject";
  }
  const Eigen::Vector3d p = *point;
  EXPECT_NEAR(p.z(), frame.depth[0], 1e-6);
  const Eigen::Vector3d obs = camera.projectStereo(p);
  EXPECT_NEAR(obs.x(), 400.0, 1e-4);
  EXPECT_NEAR(obs.y(), 250.0, 1e-4);
  EXPECT_NEAR(obs.z(), frame.uRight[0], 1e-3);
}

TEST(Frame, DepthFromKnownDisparity) {
  // The whole path: a right image shifted by a known disparity, ORB features, stereo matching, unprojection.
  constexpr double kDisparity = 20.0;
  const orb::StereoCamera camera = euroc();
  const cv::Mat left = orbtest::smoothScene(kHeight, kWidth, 42);
  const cv::Mat right = orbtest::shiftedRight(left, kDisparity);
  const orb::OrbExtractor extractor;
  const orb::Frame frame = orb::buildFrame(left, right, 123, camera, extractor);

  EXPECT_EQ(frame.timestampNs, 123);
  ASSERT_GT(frame.keypoints.size(), 900U);
  ASSERT_EQ(frame.depth.size(), frame.keypoints.size());
  const double expectedDepth = camera.bf / kDisparity;

  std::size_t nMatched = 0;
  std::size_t nDepthOk = 0;
  for (std::size_t i = 0; i < frame.keypoints.size(); ++i) {
    const auto point = orb::unprojectKeypoint(frame, i);
    ASSERT_EQ(point.has_value(), frame.depth[i] > 0.0F) << "keypoint " << i;
    if (!point.has_value()) continue;
    ++nMatched;
    const Eigen::Vector3d p = *point;
    // Exact consistency: the point reprojects to the keypoint and to its right x.
    const Eigen::Vector3d obs = camera.projectStereo(p);
    EXPECT_NEAR(obs.x(), static_cast<double>(frame.keypoints[i].pt.x), 1e-3);
    EXPECT_NEAR(obs.y(), static_cast<double>(frame.keypoints[i].pt.y), 1e-3);
    EXPECT_NEAR(obs.z(), static_cast<double>(frame.uRight[i]), 1e-2);
    // The recovered depth is the true one: bf / 20 = 2.395 m (disparity error 0.5 px = 2.5 %).
    if (std::abs(p.z() - expectedDepth) < 0.05 * expectedDepth) ++nDepthOk;
  }
  EXPECT_GE(nMatched, frame.keypoints.size() / 2);
  EXPECT_GE(static_cast<double>(nDepthOk), 0.9 * static_cast<double>(nMatched));
}

TEST(Frame, ThDepthIsThirtyFiveBaselines) {
  const cv::Mat left = orbtest::smoothScene(kHeight, kWidth, 42);
  const orb::OrbExtractor extractor;
  const orb::Frame frame = orb::buildFrame(left, orbtest::shiftedRight(left, 12.0), 0, euroc(), extractor);
  EXPECT_NEAR(frame.thDepth, 35.0 * euroc().baseline(), 1e-9);
  EXPECT_EQ(frame.scaleFactors, extractor.scaleFactors());

  // The factor is a parameter (config ThDepth).
  const orb::Frame other =
      orb::buildFrame(left, orbtest::shiftedRight(left, 12.0), 0, euroc(), extractor, {.thDepthFactor = 40.0});
  EXPECT_NEAR(other.thDepth, 40.0 * euroc().baseline(), 1e-9);
}

TEST(Frame, KeypointWithoutStereoMatchHasNoPoint) {
  orb::Frame frame;
  frame.camera = euroc();
  frame.keypoints.resize(1);
  frame.depth = {-1.0F};
  EXPECT_FALSE(orb::unprojectKeypoint(frame, 0).has_value());
}

TEST(Frame, DefaultPoseIsIdentity) {
  const orb::Frame frame;
  EXPECT_TRUE(frame.tcw.matrix().isApprox(Sophus::SE3d().matrix()));
}

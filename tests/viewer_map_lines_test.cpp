#include "viewer/map_lines.hpp"

#include <gtest/gtest.h>

#include <cmath>
#include <vector>

namespace {

using orb::viewer::edgeLines;
using orb::viewer::frustumLines;
using orb::viewer::MapEdge;
using orb::viewer::Pose3x4;

constexpr orb::viewer::Rgba kColour = {1, 2, 3, 4};
constexpr Pose3x4 kIdentity = {1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0};
// 90 degrees about z (x -> y, y -> -x), translated by (1, 2, 3).
constexpr Pose3x4 kRotated = {0, -1, 0, 1, 1, 0, 0, 2, 0, 0, 1, 3};

TEST(MapLinesFrustum, IdentityHasExactVertices) {
  const auto v = frustumLines(kIdentity, 2.0F, kColour);
  ASSERT_EQ(v.size(), 16U);
  // Corners: (+-1, +-0.75, 2).
  for (std::size_t i = 0; i < 4; ++i) {
    EXPECT_EQ(v[2 * i].x, 0.0F);
    EXPECT_EQ(v[2 * i].y, 0.0F);
    EXPECT_EQ(v[2 * i].z, 0.0F);
  }
  EXPECT_FLOAT_EQ(v[1].x, -1.0F);
  EXPECT_FLOAT_EQ(v[1].y, -0.75F);
  EXPECT_FLOAT_EQ(v[1].z, 2.0F);
  EXPECT_FLOAT_EQ(v[3].x, 1.0F);
  EXPECT_FLOAT_EQ(v[3].y, -0.75F);
  EXPECT_FLOAT_EQ(v[5].x, 1.0F);
  EXPECT_FLOAT_EQ(v[5].y, 0.75F);
  EXPECT_FLOAT_EQ(v[7].x, -1.0F);
  EXPECT_FLOAT_EQ(v[7].y, 0.75F);
  // Rectangle: corner i to corner i+1.
  EXPECT_FLOAT_EQ(v[8].x, -1.0F);
  EXPECT_FLOAT_EQ(v[9].x, 1.0F);
  EXPECT_FLOAT_EQ(v[14].x, -1.0F);
  EXPECT_FLOAT_EQ(v[14].y, 0.75F);
  EXPECT_FLOAT_EQ(v[15].x, -1.0F);
  EXPECT_FLOAT_EQ(v[15].y, -0.75F);
  EXPECT_EQ(v[0].r, 1);
  EXPECT_EQ(v[15].a, 4);
}

TEST(MapLinesFrustum, RotatedTranslatedApexAndCorner) {
  const auto v = frustumLines(kRotated, 2.0F, kColour);
  for (std::size_t i = 0; i < 4; ++i) {
    EXPECT_FLOAT_EQ(v[2 * i].x, 1.0F);
    EXPECT_FLOAT_EQ(v[2 * i].y, 2.0F);
    EXPECT_FLOAT_EQ(v[2 * i].z, 3.0F);
  }
  // Corner (-1, -0.75, 2): x' = -(-0.75) + 1, y' = -1 + 2, z' = 5.
  EXPECT_FLOAT_EQ(v[1].x, 1.75F);
  EXPECT_FLOAT_EQ(v[1].y, 1.0F);
  EXPECT_FLOAT_EQ(v[1].z, 5.0F);
}

TEST(MapLinesFrustum, AppendAddsSixteenPerPose) {
  std::vector<glviz::ColorVertex> out;
  const std::vector<Pose3x4> poses = {kIdentity, kRotated};
  orb::viewer::appendFrustums(poses, 1.0F, kColour, out);
  EXPECT_EQ(out.size(), 32U);
}

TEST(MapLinesEdge, WeightThresholdHidesBelowOnly) {
  const std::vector<Pose3x4> poses = {kIdentity, kRotated};
  const std::vector<MapEdge> edges = {{0, 1, 10.0F}, {1, 0, 5.0F}};
  EXPECT_EQ(edgeLines(poses, edges, 5.0F, kColour).size(), 4U);
  const auto v = edgeLines(poses, edges, 6.0F, kColour);
  ASSERT_EQ(v.size(), 2U);
  EXPECT_FLOAT_EQ(v[0].x, 0.0F);
  EXPECT_FLOAT_EQ(v[1].x, 1.0F);
  EXPECT_FLOAT_EQ(v[1].y, 2.0F);
  EXPECT_FLOAT_EQ(v[1].z, 3.0F);
}

TEST(MapLinesEdge, OutOfRangeSkippedAndEmptyInput) {
  const std::vector<Pose3x4> poses = {kIdentity};
  const std::vector<MapEdge> edges = {{0, 1, 1.0F}, {7, 0, 1.0F}, {0, 0, 1.0F}};
  EXPECT_EQ(edgeLines(poses, edges, 0.0F, kColour).size(), 2U);
  EXPECT_TRUE(edgeLines({}, {}, 0.0F, kColour).empty());
  EXPECT_TRUE(edgeLines({}, edges, 0.0F, kColour).empty());
}

orb::MapSnapshot makeSnapshot() {
  orb::MapSnapshot s;
  s.keyFramePoses = {kIdentity, kRotated, kIdentity};
  s.covisEdges = {{0, 1}, {1, 2}, {0, 2}};
  s.covisWeights = {30.0F, 10.0F, 20.0F};
  s.treeEdges = {{0, 1}, {1, 2}};
  s.currentPose = kRotated;
  return s;
}

TEST(MapSnapshotLines, NullSnapshotDrawsNothing) {
  EXPECT_TRUE(orb::viewer::snapshotLines(nullptr, {}).empty());
  const orb::MapSnapshot empty;  // default: no keyframes, currentPose all zeros
  EXPECT_TRUE(orb::viewer::snapshotLines(&empty, {.tree = true}).empty());
}

TEST(MapSnapshotLines, KeyframeFrustumsUseTheEstimateColour) {
  const auto s = makeSnapshot();
  const auto v = orb::viewer::snapshotLines(&s, {.frustums = true, .covisibility = false});
  ASSERT_EQ(v.size(), 3 * 16U);  // the 3 keyframes; the current camera is drawn separately
  EXPECT_EQ(v[0].r, orb::viewer::theme::kEstimate[0]);
  EXPECT_EQ(v[0].g, orb::viewer::theme::kEstimate[1]);
  EXPECT_EQ(v[0].b, orb::viewer::theme::kEstimate[2]);
  EXPECT_TRUE(orb::viewer::snapshotLines(&s, {.frustums = false, .covisibility = false}).empty());
}

TEST(MapSnapshotLines, CurrentCameraIsLargerAndRed) {
  const auto pose = kRotated;
  const auto keyframe = orb::viewer::frustumLines(pose, 0.1F, orb::viewer::kKeyframeColour);
  const auto current = orb::viewer::currentCameraLines(pose, 0.1F);
  EXPECT_EQ(current[1].r, orb::viewer::theme::kCurrentPose[0]);
  EXPECT_EQ(current[1].g, orb::viewer::theme::kCurrentPose[1]);
  // The apex is shared; the far corner is kCurrentCameraScaleFactor times further from it.
  const auto dist = [](const glviz::ColorVertex& a, const glviz::ColorVertex& b) {
    return std::hypot(a.x - b.x, a.y - b.y, a.z - b.z);
  };
  EXPECT_NEAR(dist(current[0], current[1]), orb::viewer::kCurrentCameraScaleFactor * dist(keyframe[0], keyframe[1]),
              1e-4F);
}

TEST(MapSnapshotLines, FrustumScaleIsApplied) {
  const auto s = makeSnapshot();
  const auto small = orb::viewer::snapshotLines(&s, {.frustumScale = 1.0F, .covisibility = false});
  const auto big = orb::viewer::snapshotLines(&s, {.frustumScale = 2.0F, .covisibility = false});
  ASSERT_EQ(small.size(), big.size());
  EXPECT_FLOAT_EQ(big[1].z, 2.0F);  // identity keyframe, corner at z = scale
  EXPECT_FLOAT_EQ(small[1].z, 1.0F);
}

TEST(MapSnapshotLines, CovisibilityMinWeightSlider) {
  const auto s = makeSnapshot();
  const auto count = [&](float minWeight, bool tree) {
    return orb::viewer::snapshotLines(&s, {.frustums = false, .tree = tree, .minWeight = minWeight}).size();
  };
  EXPECT_EQ(count(0.0F, false), 6U);   // 3 edges
  EXPECT_EQ(count(15.0F, false), 4U);  // weight 10 hidden
  EXPECT_EQ(count(25.0F, false), 2U);
  EXPECT_EQ(count(31.0F, false), 0U);
  EXPECT_EQ(count(31.0F, true), 4U);  // tree edges ignore minWeight
  EXPECT_EQ(count(0.0F, true), 10U);
}

TEST(MapSnapshotLines, MissingWeightsNeverHideEdges) {
  auto s = makeSnapshot();
  s.covisWeights.clear();
  EXPECT_EQ(orb::viewer::snapshotLines(&s, {.frustums = false, .minWeight = 1000.0F}).size(), 6U);
  const auto edges = orb::viewer::covisibilityEdges(s);
  ASSERT_EQ(edges.size(), 3U);
  EXPECT_EQ(edges[1].a, 1U);
  EXPECT_EQ(edges[1].b, 2U);
}

TEST(MapSnapshotLines, OutOfRangeEdgeIndicesAreSkipped) {
  auto s = makeSnapshot();
  s.treeEdges = {{0, 9}, {1, 2}};
  EXPECT_EQ(orb::viewer::snapshotLines(&s, {.frustums = false, .covisibility = false, .tree = true}).size(), 2U);
}

}  // namespace

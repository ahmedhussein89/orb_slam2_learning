#include "viewer/map_lines.hpp"

#include <gtest/gtest.h>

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

}  // namespace

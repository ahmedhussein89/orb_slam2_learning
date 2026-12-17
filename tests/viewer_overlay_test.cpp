#include "viewer/overlay.hpp"

#include <gtest/gtest.h>

#include <algorithm>
#include <vector>

namespace orb::viewer {
namespace {

TEST(ViewerOverlay, DepthColorEnds) {
  EXPECT_EQ(depthColor(-1.0F, 40.0F), (Rgb{255, 0, 0}));   // no stereo match
  EXPECT_EQ(depthColor(0.001F, 40.0F).g, 255);             // near: green
  EXPECT_EQ(depthColor(40.0F, 40.0F), (Rgb{0, 0, 255}));   // at the limit: blue
  EXPECT_EQ(depthColor(400.0F, 40.0F), (Rgb{0, 0, 255}));  // clamped
}

TEST(ViewerOverlay, KeypointDisparity) {
  EXPECT_FLOAT_EQ(keypointDisparity({.u = 100.0F, .v = 5.0F, .uRight = 92.5F, .depth = 3.0F}).value(), 7.5F);
  EXPECT_FALSE(keypointDisparity({.u = 100.0F, .v = 5.0F}).has_value());  // no match
  const auto zero = keypointDisparity({.u = 50.0F, .v = 5.0F, .uRight = 50.0F, .depth = 99.0F});
  ASSERT_TRUE(zero.has_value());
  EXPECT_FLOAT_EQ(*zero, 0.0F);
}

TEST(ViewerOverlay, DepthColorScalesWithTheLimit) {
  // The viewer passes 2 x thDepth (70 m on EuRoC): the close/far limit lands in the middle of the colour ramp.
  const Rgb mid = depthColor(35.0F, 70.0F);
  EXPECT_NEAR(mid.g, 128, 1);
  EXPECT_NEAR(mid.b, 128, 1);
  EXPECT_EQ(depthColor(10.0F, 0.0F), (Rgb{0, 0, 255}));  // no scale known: everything is "far"
}

TEST(ViewerOverlay, ProjectToImage) {
  const auto p = projectToImage(0.1, -0.2, 2.0, 400.0, 400.0, 320.0, 240.0, 640, 480);
  ASSERT_TRUE(p.has_value());
  EXPECT_FLOAT_EQ(p->u, 340.0F);
  EXPECT_FLOAT_EQ(p->v, 200.0F);
  EXPECT_FALSE(projectToImage(0.0, 0.0, -1.0, 400.0, 400.0, 320.0, 240.0, 640, 480));  // behind the camera
  EXPECT_FALSE(projectToImage(10.0, 0.0, 1.0, 400.0, 400.0, 320.0, 240.0, 640, 480));  // outside the image
}

TEST(ViewerOverlay, FitTopDownKeepsPointsInsideAndZUp) {
  // 200 x 180 px free: x allows 200 / 4 m = 50 px/m, z allows 180 / 2 m = 90 px/m. The smaller one (x) must win.
  const std::vector<TopDownPoint> points{{0.0, 0.0}, {4.0, 1.0}, {2.0, 2.0}};
  const TopDownFit fit = fitTopDown(points, 220.0F, 200.0F, 10.0F);
  EXPECT_DOUBLE_EQ(fit.scale, 50.0);
  for (const TopDownPoint& p : points) {
    EXPECT_GE(fit.screenX(p.x), 10.0F - 1e-3F);
    EXPECT_LE(fit.screenX(p.x), 210.0F + 1e-3F);
    EXPECT_GE(fit.screenY(p.z), 10.0F - 1e-3F);
    EXPECT_LE(fit.screenY(p.z), 190.0F + 1e-3F);
  }
  EXPECT_LT(fit.screenY(2.0), fit.screenY(0.0));  // larger z is higher on the screen
  EXPECT_FLOAT_EQ(fit.screenX(0.0), 10.0F);       // x is the limiting axis
  EXPECT_FLOAT_EQ(fit.screenX(4.0), 210.0F);
}

TEST(ViewerOverlay, FitTopDownDegenerate) {
  const TopDownFit empty = fitTopDown({}, 100.0F, 100.0F, 5.0F);
  EXPECT_FLOAT_EQ(empty.screenX(0.0), 50.0F);
  const TopDownFit single = fitTopDown({{3.0, -2.0}}, 100.0F, 80.0F, 5.0F);
  EXPECT_FLOAT_EQ(single.screenX(3.0), 50.0F);
  EXPECT_FLOAT_EQ(single.screenY(-2.0), 40.0F);
  const TopDownFit line = fitTopDown({{0.0, 0.0}, {0.0, 1.0}}, 100.0F, 100.0F, 10.0F);  // straight ahead
  EXPECT_FLOAT_EQ(line.screenX(0.0), 50.0F);
  EXPECT_FLOAT_EQ(line.screenY(1.0), 10.0F);
}

TEST(ViewerOverlay, FitTopDownBoundsSharesOneScaleForSeveralPaths) {
  TopDownBounds bounds;
  EXPECT_FALSE(bounds.valid);
  bounds.extend(std::vector<TopDownPoint>{{0.0, 0.0}, {1.0, 1.0}});
  bounds.extend(-3.0, 0.5);  // a second path reaching further left
  ASSERT_TRUE(bounds.valid);
  const TopDownFit fit = fitTopDownBounds(bounds, 220.0F, 200.0F, 10.0F);
  EXPECT_DOUBLE_EQ(fit.scale, 50.0);  // x spans 4 m over 200 px, z spans 1 m over 180 px
  EXPECT_FLOAT_EQ(fit.screenX(-3.0), 10.0F);
  EXPECT_FLOAT_EQ(fit.screenX(1.0), 210.0F);
  EXPECT_FLOAT_EQ(fit.screenX(0.0) - fit.screenX(-1.0), static_cast<float>(fit.scale));  // equal scale ...
  EXPECT_FLOAT_EQ(fit.screenY(0.0) - fit.screenY(1.0), static_cast<float>(fit.scale));   // ... on both axes
  EXPECT_FLOAT_EQ(fitTopDownBounds({}, 100.0F, 100.0F, 5.0F).screenX(0.0), 50.0F);
}

TEST(ViewerOverlay, PaddingToAMinimumSpanKeepsTheCentre) {
  TopDownBounds bounds;
  bounds.padToMinSpan(2.0);  // invalid: nothing happens
  EXPECT_FALSE(bounds.valid);
  bounds.extend(1.0, 5.0);
  bounds.extend(1.004, 5.002);  // millimetre jitter
  bounds.padToMinSpan(2.0);
  EXPECT_NEAR(bounds.maxX - bounds.minX, 2.0, 1e-12);
  EXPECT_NEAR(bounds.maxZ - bounds.minZ, 2.0, 1e-12);
  EXPECT_NEAR((bounds.minX + bounds.maxX) / 2.0, 1.002, 1e-12);
  bounds.extend(10.0, 5.0);  // already wider than the minimum on x
  const double width = bounds.maxX - bounds.minX;
  bounds.padToMinSpan(2.0);
  EXPECT_DOUBLE_EQ(bounds.maxX - bounds.minX, width);
}

TEST(ViewerOverlay, ScaleBarUsesOneTwoFive) {
  EXPECT_DOUBLE_EQ(scaleBarMetres(50.0, 100.0), 2.0);  // 100 px = 2 m
  EXPECT_DOUBLE_EQ(scaleBarMetres(30.0, 100.0), 2.0);  // 3.33 m available -> 2
  EXPECT_DOUBLE_EQ(scaleBarMetres(10.0, 100.0), 10.0);
  EXPECT_DOUBLE_EQ(scaleBarMetres(200.0, 100.0), 0.5);
  EXPECT_DOUBLE_EQ(scaleBarMetres(1000.0, 100.0), 0.1);
  EXPECT_DOUBLE_EQ(scaleBarMetres(0.0, 100.0), 0.0);
  EXPECT_DOUBLE_EQ(scaleBarMetres(-1.0, 100.0), 0.0);
}

TEST(ViewerOverlay, KeepUniformThinsOutEvenly) {
  EXPECT_TRUE(keepUniform(0, 10, 300));  // few matches: all are kept
  EXPECT_TRUE(keepUniform(9, 10, 300));
  for (const std::size_t total : {301U, 450U, 1000U, 2999U}) {
    std::size_t kept = 0;
    std::size_t longestGap = 0;
    std::size_t gap = 0;
    for (std::size_t i = 0; i < total; ++i) {
      if (keepUniform(i, total, 300)) {
        ++kept;
        longestGap = std::max(longestGap, gap);
        gap = 0;
      } else {
        ++gap;
      }
    }
    EXPECT_EQ(kept, 300U) << total;
    EXPECT_LE(longestGap, total / 300U + 1U) << total;  // spread over the whole list, not just its start
  }
}

TEST(MapPointColor, AllIgnoresVisibilityLocalHighlightsInView) {
  EXPECT_EQ(mapPointColor(MapColorMode::all, true), mapPointColor(MapColorMode::all, false));
  EXPECT_NE(mapPointColor(MapColorMode::local, true), mapPointColor(MapColorMode::local, false));
  EXPECT_NE(mapPointColor(MapColorMode::local, true), (Rgb{0, 200, 255}));  // cyan means ground truth
  EXPECT_NE(mapPointColor(MapColorMode::local, false), (Rgb{0, 200, 255}));
}

}  // namespace
}  // namespace orb::viewer

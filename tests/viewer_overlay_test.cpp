#include "viewer/overlay.hpp"

#include <gtest/gtest.h>

#include <vector>

namespace orb::viewer {
namespace {

TEST(ViewerOverlay, DepthColorEnds) {
  EXPECT_EQ(depthColor(-1.0F, 40.0F), (Rgb{255, 0, 0}));   // no stereo match
  EXPECT_EQ(depthColor(0.001F, 40.0F).g, 255);             // near: green
  EXPECT_EQ(depthColor(40.0F, 40.0F), (Rgb{0, 0, 255}));   // at the limit: blue
  EXPECT_EQ(depthColor(400.0F, 40.0F), (Rgb{0, 0, 255}));  // clamped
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

TEST(MapPointColor, AllIgnoresVisibilityLocalHighlightsInView) {
  EXPECT_EQ(mapPointColor(MapColorMode::all, true), mapPointColor(MapColorMode::all, false));
  EXPECT_NE(mapPointColor(MapColorMode::local, true), mapPointColor(MapColorMode::local, false));
  EXPECT_EQ(mapPointColor(MapColorMode::local, true), (Rgb{0, 220, 255}));
}

}  // namespace
}  // namespace orb::viewer

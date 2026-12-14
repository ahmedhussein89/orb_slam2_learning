// Fit math is pure. The frame smoke test needs a display (xvfb-run) and skips without one.
#include <glviz/image_widget.hpp>
#include <glviz/texture.hpp>
#include <glviz/window.hpp>
#include <gtest/gtest.h>

#include <cstdint>
#include <vector>

namespace {

TEST(GlvizFit, WideImageLimitedByWidth) {
  const auto fit = glviz::fitImage(200, 100, 100.0F, 100.0F);
  EXPECT_FLOAT_EQ(fit.scale, 0.5F);
  EXPECT_FLOAT_EQ(fit.width, 100.0F);
  EXPECT_FLOAT_EQ(fit.height, 50.0F);
  EXPECT_FLOAT_EQ(fit.offsetX, 0.0F);
  EXPECT_FLOAT_EQ(fit.offsetY, 25.0F);
}

TEST(GlvizFit, TallImageLimitedByHeight) {
  const auto fit = glviz::fitImage(100, 200, 100.0F, 100.0F);
  EXPECT_FLOAT_EQ(fit.scale, 0.5F);
  EXPECT_FLOAT_EQ(fit.width, 50.0F);
  EXPECT_FLOAT_EQ(fit.offsetX, 25.0F);
  EXPECT_FLOAT_EQ(fit.offsetY, 0.0F);
}

TEST(GlvizFit, ExactAspectFillsRegion) {
  const auto fit = glviz::fitImage(100, 50, 400.0F, 200.0F);
  EXPECT_FLOAT_EQ(fit.scale, 4.0F);
  EXPECT_FLOAT_EQ(fit.width, 400.0F);
  EXPECT_FLOAT_EQ(fit.height, 200.0F);
  EXPECT_FLOAT_EQ(fit.offsetX, 0.0F);
  EXPECT_FLOAT_EQ(fit.offsetY, 0.0F);
}

TEST(GlvizFit, ZeroRegionClampsScale) {
  const auto fit = glviz::fitImage(100, 50, 0.0F, 0.0F);
  EXPECT_FLOAT_EQ(fit.scale, 0.01F);
  EXPECT_FLOAT_EQ(fit.offsetX, 0.0F);
  EXPECT_FLOAT_EQ(fit.offsetY, 0.0F);
}

TEST(GlvizFit, RowGuides) {
  EXPECT_TRUE(glviz::rowGuideRows(100, 0).empty());
  EXPECT_TRUE(glviz::rowGuideRows(100, -5).empty());
  EXPECT_EQ(glviz::rowGuideRows(100, 25), (std::vector<int>{25, 50, 75}));
  EXPECT_EQ(glviz::rowGuideRows(101, 50), (std::vector<int>{50, 100}));
  EXPECT_TRUE(glviz::rowGuideRows(10, 10).empty());
}

TEST(GlvizFit, RowToScreenUsesPixelCenter) {
  EXPECT_FLOAT_EQ(glviz::rowToScreenY(10.0F, 0, 2.0F), 11.0F);
  EXPECT_FLOAT_EQ(glviz::rowToScreenY(10.0F, 5, 2.0F), 21.0F);
}

TEST(GlvizFit, HoverPixelCornersAndClamp) {
  // 100x50 image drawn at (10, 20) with scale 2.
  auto p = glviz::hoverPixel(10.0F, 20.0F, 10.0F, 20.0F, 2.0F, 100, 50);
  EXPECT_EQ(p.u, 0);
  EXPECT_EQ(p.v, 0);
  p = glviz::hoverPixel(209.9F, 119.9F, 10.0F, 20.0F, 2.0F, 100, 50);
  EXPECT_EQ(p.u, 99);
  EXPECT_EQ(p.v, 49);
  p = glviz::hoverPixel(-50.0F, -50.0F, 10.0F, 20.0F, 2.0F, 100, 50);
  EXPECT_EQ(p.u, 0);
  EXPECT_EQ(p.v, 0);
  p = glviz::hoverPixel(900.0F, 900.0F, 10.0F, 20.0F, 2.0F, 100, 50);
  EXPECT_EQ(p.u, 99);
  EXPECT_EQ(p.v, 49);
}

TEST(GlvizImageWidget, OneFrameSmoke) {
  glviz::WindowOptions options;
  options.title = "glviz_image_widget_test";
  options.width = 128;
  options.height = 128;
  options.iniFile = "";
  auto window = glviz::Window::create(options);
  if (!window) GTEST_SKIP() << "no display: " << window.error().message;

  const std::vector<std::uint8_t> pixels(8 * 4, 128);
  glviz::Texture texture;
  ASSERT_TRUE(texture.upload({.data = pixels.data(), .width = 8, .height = 4}));
  EXPECT_FALSE(texture.empty());

  ASSERT_TRUE(window->beginFrame());
  glviz::image(texture, {.rowLineStep = 2});
  window->endFrame();
  window->requestClose();
  EXPECT_FALSE(window->beginFrame());
}

}  // namespace

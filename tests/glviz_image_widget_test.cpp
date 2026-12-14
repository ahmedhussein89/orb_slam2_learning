// Fit math is pure. The frame smoke test needs a display (xvfb-run) and skips without one.
#include "glviz_test_util.hpp"

#include <glviz/image_widget.hpp>
#include <glviz/texture.hpp>
#include <glviz/window.hpp>
#include <gtest/gtest.h>
#include <imgui.h>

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

TEST(GlvizTransform, MapsPixelsThroughLetterboxedFit) {
  const auto fit = glviz::fitImage(200, 100, 100.0F, 100.0F);  // scale 0.5, offsetY 25
  glviz::ImageTransform t;
  t.originX = 10.0F + fit.offsetX;
  t.originY = 20.0F + fit.offsetY;
  t.scale = fit.scale;
  EXPECT_FLOAT_EQ(t.toScreenX(0.0F), 10.25F);
  EXPECT_FLOAT_EQ(t.toScreenY(0.0F), 45.25F);
  EXPECT_FLOAT_EQ(t.toScreenX(100.0F), 60.25F);  // image centre column
  EXPECT_FLOAT_EQ(t.toScreenY(50.0F), 70.25F);
  EXPECT_FLOAT_EQ(t.toImageU(t.toScreenX(37.0F)), 37.0F);
  EXPECT_FLOAT_EQ(t.toImageV(t.toScreenY(12.0F)), 12.0F);
  // The pixel the hover math picks is the one whose center toScreen reports.
  const auto px = glviz::hoverPixel(t.toScreenX(37.0F), t.toScreenY(12.0F), t.originX, t.originY, t.scale, 200, 100);
  EXPECT_EQ(px.u, 37);
  EXPECT_EQ(px.v, 12);
  // Mouse in the letterbox margin clamps to the edge pixel.
  const auto edge = glviz::hoverPixel(0.0F, 0.0F, t.originX, t.originY, t.scale, 200, 100);
  EXPECT_EQ(edge.u, 0);
  EXPECT_EQ(edge.v, 0);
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
  GLVIZ_REQUIRE_WINDOW(window);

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

TEST(GlvizImageWidget, ReturnsTheDrawnTransform) {
  glviz::WindowOptions options;
  options.title = "glviz_image_widget_test";
  options.width = 128;
  options.height = 128;
  options.iniFile = "";
  auto window = glviz::Window::create(options);
  GLVIZ_REQUIRE_WINDOW(window);

  const std::vector<std::uint8_t> pixels(8 * 4, 128);
  glviz::Texture texture;
  ASSERT_TRUE(texture.upload({.data = pixels.data(), .width = 8, .height = 4}));
  const glviz::Texture empty;

  ASSERT_TRUE(window->beginFrame());
  ImGui::SetNextWindowPos({0.0F, 0.0F});
  ImGui::SetNextWindowSize({100.0F, 100.0F});
  ImGui::Begin("image");
  const ImVec2 avail = ImGui::GetContentRegionAvail();
  const glviz::ImageTransform t = glviz::image(texture);
  const ImVec2 itemMin = ImGui::GetItemRectMin();
  const glviz::ImageFit fit = glviz::fitImage(8, 4, avail.x, avail.y);
  EXPECT_TRUE(t.valid);
  EXPECT_FLOAT_EQ(t.originX, itemMin.x);
  EXPECT_FLOAT_EQ(t.originY, itemMin.y);
  EXPECT_FLOAT_EQ(t.scale, fit.scale);
  EXPECT_GT(t.scale, 0.0F);

  const glviz::ImageTransform none = glviz::image(empty);
  EXPECT_FALSE(none.valid);
  EXPECT_FLOAT_EQ(none.scale, 0.0F);
  EXPECT_FALSE(none.hovered);
  ImGui::End();
  window->endFrame();
}

}  // namespace

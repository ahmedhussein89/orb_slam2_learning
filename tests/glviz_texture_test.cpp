#include <glviz/texture.hpp>
#include <gtest/gtest.h>

#include <cstddef>
#include <cstdint>
#include <vector>

namespace {

using Bytes = std::vector<std::uint8_t>;

// Pixel data of a 2x2 image, rows padded to `stride` bytes. Padding bytes are 0xEE so a wrong stride shows up.
Bytes paddedRows(const Bytes& rows, std::size_t rowBytes, std::size_t stride) {
  Bytes out(stride * 2, 0xEE);
  for (std::size_t y = 0; y < 2; ++y) {
    for (std::size_t i = 0; i < rowBytes; ++i) {
      out[y * stride + i] = rows[y * rowBytes + i];
    }
  }
  return out;
}

TEST(GlvizTexture, GrayToRgbaTightAndPadded) {
  const Bytes gray = {10, 20, 30, 40};  // 2x2, one channel
  const Bytes expected = {10, 10, 10, 255, 20, 20, 20, 255, 30, 30, 30, 255, 40, 40, 40, 255};

  Bytes rgba;
  glviz::toRgba({.data = gray.data(), .width = 2, .height = 2, .stride = 0, .format = glviz::PixelFormat::kGray8},
                rgba);
  EXPECT_EQ(rgba, expected);

  const Bytes padded = paddedRows(gray, 2, 4);
  glviz::toRgba({.data = padded.data(), .width = 2, .height = 2, .stride = 4, .format = glviz::PixelFormat::kGray8},
                rgba);
  EXPECT_EQ(rgba, expected);
}

TEST(GlvizTexture, RgbToRgbaTightAndPadded) {
  const Bytes rgb = {1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12};  // 2x2, three channels
  const Bytes expected = {1, 2, 3, 255, 4, 5, 6, 255, 7, 8, 9, 255, 10, 11, 12, 255};

  Bytes rgba;
  glviz::toRgba({.data = rgb.data(), .width = 2, .height = 2, .stride = 0, .format = glviz::PixelFormat::kRgb8}, rgba);
  EXPECT_EQ(rgba, expected);

  const Bytes padded = paddedRows(rgb, 6, 8);
  glviz::toRgba({.data = padded.data(), .width = 2, .height = 2, .stride = 8, .format = glviz::PixelFormat::kRgb8},
                rgba);
  EXPECT_EQ(rgba, expected);
}

TEST(GlvizTexture, BgrToRgbaTightAndPadded) {
  const Bytes bgr = {3, 2, 1, 6, 5, 4, 9, 8, 7, 12, 11, 10};  // 2x2, BGR order
  const Bytes expected = {1, 2, 3, 255, 4, 5, 6, 255, 7, 8, 9, 255, 10, 11, 12, 255};

  Bytes rgba;
  glviz::toRgba({.data = bgr.data(), .width = 2, .height = 2, .stride = 0, .format = glviz::PixelFormat::kBgr8}, rgba);
  EXPECT_EQ(rgba, expected);

  const Bytes padded = paddedRows(bgr, 6, 8);
  glviz::toRgba({.data = padded.data(), .width = 2, .height = 2, .stride = 8, .format = glviz::PixelFormat::kBgr8},
                rgba);
  EXPECT_EQ(rgba, expected);
}

TEST(GlvizTexture, RgbaToRgbaTightAndPadded) {
  const Bytes src = {1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16};  // 2x2, four channels
  const Bytes expected = src;

  Bytes rgba;
  glviz::toRgba({.data = src.data(), .width = 2, .height = 2, .stride = 0, .format = glviz::PixelFormat::kRgba8}, rgba);
  EXPECT_EQ(rgba, expected);

  const Bytes padded = paddedRows(src, 8, 12);
  glviz::toRgba({.data = padded.data(), .width = 2, .height = 2, .stride = 12, .format = glviz::PixelFormat::kRgba8},
                rgba);
  EXPECT_EQ(rgba, expected);
}

TEST(GlvizTexture, StrideValidation) {
  const Bytes data(64, 0);
  const glviz::ImageView tight{
      .data = data.data(), .width = 4, .height = 2, .stride = 0, .format = glviz::PixelFormat::kRgb8};
  EXPECT_TRUE(glviz::isValidStride(tight));

  // One RGB row of 4 pixels needs 12 bytes.
  glviz::ImageView exact = tight;
  exact.stride = 12;
  EXPECT_TRUE(glviz::isValidStride(exact));

  glviz::ImageView padded = tight;
  padded.stride = 16;
  EXPECT_TRUE(glviz::isValidStride(padded));

  glviz::ImageView bad = tight;
  bad.stride = 11;
  EXPECT_FALSE(glviz::isValidStride(bad));

  glviz::ImageView badGray = tight;
  badGray.format = glviz::PixelFormat::kGray8;
  badGray.stride = 3;  // one gray row of 4 pixels needs 4 bytes
  EXPECT_FALSE(glviz::isValidStride(badGray));
}

}  // namespace

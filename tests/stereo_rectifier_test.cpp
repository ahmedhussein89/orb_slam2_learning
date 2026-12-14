#include "io/stereo_rectifier.hpp"

#include <gtest/gtest.h>
#include <opencv2/core.hpp>

#include <cstdint>

namespace {

constexpr int kWidth = 160;
constexpr int kHeight = 120;
constexpr double kFocal = 200.0;

// A pinhole camera without distortion and without rotation. The rectified camera has the same focal length and the
// principal point (cx + shiftX, cy + shiftY), so a raw pixel (x, y) must land at (x + shiftX, y + shiftY).
orb::RectificationConfig camera(double shiftX, double shiftY) {
  orb::RectificationConfig cam;
  cam.width = kWidth;
  cam.height = kHeight;
  cam.D = {0.0, 0.0, 0.0, 0.0};
  cam.K << kFocal, 0.0, 80.0, 0.0, kFocal, 60.0, 0.0, 0.0, 1.0;
  cam.R = Eigen::Matrix3d::Identity();
  cam.P << kFocal, 0.0, 80.0 + shiftX, 0.0, 0.0, kFocal, 60.0 + shiftY, 0.0, 0.0, 0.0, 1.0, 0.0;
  return cam;
}

cv::Mat imageWithDot(int x, int y) {
  cv::Mat image(kHeight, kWidth, CV_8UC1, cv::Scalar(0));
  image.at<std::uint8_t>(y, x) = 255;
  return image;
}

cv::Point brightestPixel(const cv::Mat& image) {
  cv::Point at;
  cv::minMaxLoc(image, nullptr, nullptr, nullptr, &at);
  return at;
}

}  // namespace

TEST(StereoRectifier, IdentityCalibrationReturnsTheSameImages) {
  const auto rectifier = orb::StereoRectifier::create(camera(0.0, 0.0), camera(0.0, 0.0), {kWidth, kHeight});
  ASSERT_TRUE(rectifier.has_value());
  EXPECT_EQ(rectifier->size(), cv::Size(kWidth, kHeight));

  cv::Mat noise(kHeight, kWidth, CV_8UC1);
  cv::RNG rng(1);
  rng.fill(noise, cv::RNG::UNIFORM, 0, 256);
  const auto out = rectifier->rectify({.left = noise, .right = noise});
  ASSERT_TRUE(out.has_value());
  EXPECT_EQ(out->left.size(), cv::Size(kWidth, kHeight));
  EXPECT_EQ(out->right.size(), cv::Size(kWidth, kHeight));
  EXPECT_EQ(out->left.type(), CV_8UC1);
  EXPECT_EQ(cv::norm(out->left, noise, cv::NORM_INF), 0.0);
  EXPECT_EQ(cv::norm(out->right, noise, cv::NORM_INF), 0.0);
}

TEST(StereoRectifier, ShiftedPrincipalPointMovesAKnownPointByTheShift) {
  // The left camera moves the picture 10 px right and 4 px down; the right camera 10 px right and 1 px up.
  const auto rectifier = orb::StereoRectifier::create(camera(10.0, 4.0), camera(10.0, -1.0), {kWidth, kHeight});
  ASSERT_TRUE(rectifier.has_value());

  const auto out = rectifier->rectify({.left = imageWithDot(50, 40), .right = imageWithDot(70, 40)});
  ASSERT_TRUE(out.has_value());
  EXPECT_EQ(brightestPixel(out->left), cv::Point(60, 44));
  EXPECT_EQ(brightestPixel(out->right), cv::Point(80, 39));
}

TEST(StereoRectifier, RejectsADistortionVectorOfTheWrongLength) {
  orb::RectificationConfig bad = camera(0.0, 0.0);
  bad.D = {0.1, 0.2, 0.3};
  const auto rectifier = orb::StereoRectifier::create(bad, camera(0.0, 0.0), {kWidth, kHeight});
  ASSERT_FALSE(rectifier.has_value());
  EXPECT_EQ(rectifier.error().code, orb::IoErrc::Invalid);
}

TEST(StereoRectifier, RejectsANonPositiveSize) {
  const auto rectifier = orb::StereoRectifier::create(camera(0.0, 0.0), camera(0.0, 0.0), {0, kHeight});
  ASSERT_FALSE(rectifier.has_value());
  EXPECT_EQ(rectifier.error().code, orb::IoErrc::Invalid);
}

TEST(StereoRectifier, RejectsEmptyAndWrongSizeImages) {
  const auto rectifier = orb::StereoRectifier::create(camera(0.0, 0.0), camera(0.0, 0.0), {kWidth, kHeight});
  ASSERT_TRUE(rectifier.has_value());

  const auto empty = rectifier->rectify({});
  ASSERT_FALSE(empty.has_value());
  EXPECT_EQ(empty.error().code, orb::IoErrc::Invalid);

  const cv::Mat small(kHeight / 2, kWidth / 2, CV_8UC1, cv::Scalar(0));
  const auto wrong = rectifier->rectify({.left = small, .right = small});
  ASSERT_FALSE(wrong.has_value());
  EXPECT_EQ(wrong.error().code, orb::IoErrc::Invalid);
}

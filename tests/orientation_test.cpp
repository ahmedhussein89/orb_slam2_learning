#include "features/orientation.hpp"

#include <gtest/gtest.h>
#include <opencv2/core.hpp>

#include <array>
#include <cstdint>
#include <vector>

namespace {

// Image where the brightness is base + slopeX * x + slopeY * y, centred on (32, 32).
cv::Mat rampImage(int slopeX, int slopeY) {
  cv::Mat image(64, 64, CV_8UC1);
  for (int y = 0; y < image.rows; ++y) {
    for (int x = 0; x < image.cols; ++x) {
      image.at<std::uint8_t>(y, x) = static_cast<std::uint8_t>(100 + slopeX * (x - 32) + slopeY * (y - 32));
    }
  }
  return image;
}

}  // namespace

TEST(Orientation, UmaxTableMatchesOriginalOrbSlam2) {
  const std::array<int, orb::kHalfPatchSize + 1> expected = {15, 15, 15, 15, 14, 14, 14, 13,
                                                             13, 12, 11, 10, 9,  8,  6,  3};
  EXPECT_EQ(orb::circularPatchUmax(), expected);
}

TEST(Orientation, UniformPatchHasAngleZero) {
  const cv::Mat image(64, 64, CV_8UC1, cv::Scalar(90));
  EXPECT_FLOAT_EQ(orb::intensityCentroidAngle(image, {32.0F, 32.0F}), 0.0F);
}

TEST(Orientation, PixelsOutsideTheCircleDoNotCount) {
  // The corners of the 31 x 31 square, (+-15, +-15), lie outside the circular patch. Three of them are bright and
  // one is not, so if they counted the centroid would move away from angle 0 (four equal ones would cancel).
  cv::Mat image(64, 64, CV_8UC1, cv::Scalar(90));
  image.at<std::uint8_t>(32 - 15, 32 - 15) = 255;
  image.at<std::uint8_t>(32 - 15, 32 + 15) = 255;
  image.at<std::uint8_t>(32 + 15, 32 + 15) = 255;
  EXPECT_FLOAT_EQ(orb::intensityCentroidAngle(image, {32.0F, 32.0F}), 0.0F);
}

TEST(Orientation, BrighterToTheRightIsAngleZero) {
  EXPECT_NEAR(orb::intensityCentroidAngle(rampImage(2, 0), {32.0F, 32.0F}), 0.0F, 1e-3F);
}

TEST(Orientation, BrighterBelowIsAngleNinety) {
  // Image y grows downwards, so brighter at larger y points the centroid down: 90 degrees.
  EXPECT_NEAR(orb::intensityCentroidAngle(rampImage(0, 2), {32.0F, 32.0F}), 90.0F, 1e-3F);
}

TEST(Orientation, BrighterToTheLeftIsAngleOneEighty) {
  EXPECT_NEAR(orb::intensityCentroidAngle(rampImage(-2, 0), {32.0F, 32.0F}), 180.0F, 1e-3F);
}

TEST(Orientation, BrighterAboveIsWrappedIntoZeroToThreeSixty) {
  // Centroid straight up: atan2 gives -90, which must come back as 270.
  EXPECT_NEAR(orb::intensityCentroidAngle(rampImage(0, -2), {32.0F, 32.0F}), 270.0F, 1e-3F);
}

TEST(Orientation, AssignOrientationsSetsEveryKeypoint) {
  const cv::Mat image = rampImage(0, 2);
  std::vector<cv::KeyPoint> kps(2);
  kps[0].pt = {32.0F, 32.0F};
  kps[1].pt = {20.0F, 40.0F};
  orb::assignOrientations(image, kps);
  for (const cv::KeyPoint& kp : kps) {
    EXPECT_NEAR(kp.angle, 90.0F, 1e-3F);
  }
}

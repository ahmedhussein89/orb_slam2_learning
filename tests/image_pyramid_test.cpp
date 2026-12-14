#include "features/image_pyramid.hpp"

#include <gtest/gtest.h>
#include <opencv2/core.hpp>

#include <cmath>
#include <cstddef>
#include <vector>

TEST(ImagePyramid, LevelZeroSharesThePixelsOfTheInput) {
  cv::Mat image(480, 752, CV_8UC1);
  cv::randu(image, 0, 256);
  const std::vector<cv::Mat> pyramid = orb::buildImagePyramid(image, 1.2, 8);
  ASSERT_EQ(pyramid.size(), 8U);
  EXPECT_EQ(cv::norm(pyramid[0], image, cv::NORM_INF), 0.0);
  EXPECT_EQ(pyramid[0].data, image.data);  // a view of the input, not a copy (documented contract)
}

TEST(ImagePyramid, LevelSizesFollowScaleFactorPower) {
  const cv::Mat image(480, 752, CV_8UC1, cv::Scalar(0));
  const std::vector<cv::Mat> pyramid = orb::buildImagePyramid(image, 1.2, 8);
  ASSERT_EQ(pyramid.size(), 8U);
  for (std::size_t level = 0; level < pyramid.size(); ++level) {
    const double invScale = std::pow(1.2, -static_cast<double>(level));
    EXPECT_EQ(pyramid[level].cols, cvRound(752.0 * invScale)) << "level " << level;
    EXPECT_EQ(pyramid[level].rows, cvRound(480.0 * invScale)) << "level " << level;
    EXPECT_EQ(pyramid[level].type(), CV_8UC1);
  }
}

TEST(ImagePyramid, UniformImageStaysUniformAtEveryLevel) {
  const cv::Mat image(120, 160, CV_8UC1, cv::Scalar(77));
  const std::vector<cv::Mat> pyramid = orb::buildImagePyramid(image, 1.2, 8);
  for (const cv::Mat& level : pyramid) {
    const cv::Scalar mean = cv::mean(level);
    EXPECT_NEAR(mean[0], 77.0, 1e-9);
    EXPECT_EQ(cv::countNonZero(level != 77), 0);
  }
}

TEST(ImagePyramid, SingleLevelReturnsOnlyTheInput) {
  const cv::Mat image(64, 64, CV_8UC1, cv::Scalar(5));
  const std::vector<cv::Mat> pyramid = orb::buildImagePyramid(image, 1.2, 1);
  ASSERT_EQ(pyramid.size(), 1U);
  EXPECT_EQ(pyramid[0].size(), image.size());
}

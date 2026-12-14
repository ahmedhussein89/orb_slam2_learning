#include "features/rbrief.hpp"

#include "features/brief_pattern.hpp"
#include "features/orientation.hpp"
#include "test_images.hpp"

#include <gtest/gtest.h>
#include <opencv2/core.hpp>
#include <opencv2/imgproc.hpp>

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <vector>

namespace {

int hammingDistance(const cv::Mat& a, int rowA, const cv::Mat& b, int rowB) {
  return static_cast<int>(cv::norm(a.row(rowA), b.row(rowB), cv::NORM_HAMMING));
}

}  // namespace

TEST(BriefPattern, HasTheOriginalTableShape) {
  EXPECT_EQ(orb::kBitPattern31.size(), 256U * 4U);
  // First test and last test of OpenCV's bit_pattern_31_.
  EXPECT_EQ(orb::kBitPattern31[0], 8);
  EXPECT_EQ(orb::kBitPattern31[1], -3);
  EXPECT_EQ(orb::kBitPattern31[2], 9);
  EXPECT_EQ(orb::kBitPattern31[3], 5);
  EXPECT_EQ(orb::kBitPattern31[1020], -1);
  EXPECT_EQ(orb::kBitPattern31[1021], -6);
  EXPECT_EQ(orb::kBitPattern31[1022], 0);
  EXPECT_EQ(orb::kBitPattern31[1023], -11);
}

TEST(BriefPattern, AllOffsetsStayInsideThePatchAndTheBorder) {
  // Every test point, turned by any angle, must stay inside the border that the keypoint detection leaves free: the
  // distance from the keypoint, rounded to a pixel, is below kDescriptorBorder.
  for (std::size_t i = 0; i < orb::kBitPattern31.size(); i += 2) {
    const int x = orb::kBitPattern31[i];
    const int y = orb::kBitPattern31[i + 1];
    EXPECT_LT(cvRound(std::hypot(x, y)), orb::kDescriptorBorder)
        << "point " << i / 2 << " at (" << x << ", " << y << ")";
    EXPECT_LE(std::abs(x), orb::kHalfPatchSize);
    EXPECT_LE(std::abs(y), orb::kHalfPatchSize);
  }
}

TEST(BlurForDescriptors, KeepsSizeAndSmoothsNoise) {
  const cv::Mat image = orbtest::texturedImage(100, 120, 1);
  const cv::Mat blurred = orb::blurForDescriptors(image);
  EXPECT_EQ(blurred.size(), image.size());
  EXPECT_EQ(blurred.type(), CV_8UC1);
  cv::Scalar meanBefore;
  cv::Scalar stdBefore;
  cv::Scalar meanAfter;
  cv::Scalar stdAfter;
  cv::meanStdDev(image, meanBefore, stdBefore);
  cv::meanStdDev(blurred, meanAfter, stdAfter);
  EXPECT_LT(stdAfter[0], stdBefore[0]);
}

TEST(Descriptor, FlatImageGivesAllZeroBits) {
  const cv::Mat flat(80, 80, CV_8UC1, cv::Scalar(100));
  const std::vector<cv::KeyPoint> kps = {cv::KeyPoint(40.0F, 40.0F, 31.0F, 0.0F)};
  const cv::Mat desc = orb::computeDescriptors(flat, kps);
  ASSERT_EQ(desc.rows, 1);
  ASSERT_EQ(desc.cols, 32);
  EXPECT_EQ(cv::countNonZero(desc), 0);
}

TEST(Descriptor, BitIsOneWhenFirstPointIsDarker) {
  // Test 0 of the pattern is (8, -3) versus (9, 5). With angle 0 there is no rotation.
  cv::Mat image(80, 80, CV_8UC1, cv::Scalar(100));
  image.at<std::uint8_t>(40 - 3, 40 + 8) = 20;  // first point darker than the second
  const std::vector<cv::KeyPoint> kps = {cv::KeyPoint(40.0F, 40.0F, 31.0F, 0.0F)};
  const cv::Mat desc = orb::computeDescriptors(image, kps);
  EXPECT_EQ(desc.at<std::uint8_t>(0, 0) & 1U, 1U);

  // Make the first point brighter instead: the bit must clear.
  image.at<std::uint8_t>(40 - 3, 40 + 8) = 200;
  const cv::Mat desc2 = orb::computeDescriptors(image, kps);
  EXPECT_EQ(desc2.at<std::uint8_t>(0, 0) & 1U, 0U);
}

TEST(Descriptor, IsDeterministic) {
  const cv::Mat image = orb::blurForDescriptors(orbtest::texturedImage(120, 120, 7));
  const std::vector<cv::KeyPoint> kps = {cv::KeyPoint(40.0F, 50.0F, 31.0F, 33.0F),
                                         cv::KeyPoint(70.0F, 60.0F, 31.0F, 200.0F)};
  const cv::Mat a = orb::computeDescriptors(image, kps);
  const cv::Mat b = orb::computeDescriptors(image, kps);
  EXPECT_EQ(cv::norm(a, b, cv::NORM_HAMMING), 0.0);
  EXPECT_GT(cv::countNonZero(a), 0);
}

TEST(Descriptor, DifferentPlacesGiveDifferentDescriptors) {
  const cv::Mat image = orb::blurForDescriptors(orbtest::texturedImage(120, 120, 7));
  const std::vector<cv::KeyPoint> kps = {cv::KeyPoint(40.0F, 50.0F, 31.0F, 0.0F),
                                         cv::KeyPoint(75.0F, 60.0F, 31.0F, 0.0F)};
  const cv::Mat d = orb::computeDescriptors(image, kps);
  EXPECT_GT(hammingDistance(d, 0, d, 1), 60);  // unrelated patches differ in about half of the 256 bits
}

TEST(Descriptor, IsInvariantToRotationBy90Degrees) {
  // Rotating the image by 90 degrees turns every patch. The keypoint angle turns with it, the pattern is rotated by
  // that angle, so the same tests compare the same pixels and the descriptor stays (almost) the same.
  const cv::Mat image = orbtest::texturedImage(160, 160, 11);
  cv::Mat rotated;
  cv::rotate(image, rotated, cv::ROTATE_90_CLOCKWISE);

  std::vector<cv::KeyPoint> original;
  std::vector<cv::KeyPoint> turned;
  for (int y = 40; y <= 120; y += 20) {
    for (int x = 40; x <= 120; x += 20) {
      original.emplace_back(static_cast<float>(x), static_cast<float>(y), 31.0F);
      // Clockwise rotation maps source (x, y) to destination (rows - 1 - y, x).
      turned.emplace_back(static_cast<float>(image.rows - 1 - y), static_cast<float>(x), 31.0F);
    }
  }
  orb::assignOrientations(image, original);
  orb::assignOrientations(rotated, turned);

  const cv::Mat descOriginal = orb::computeDescriptors(orb::blurForDescriptors(image), original);
  const cv::Mat descTurned = orb::computeDescriptors(orb::blurForDescriptors(rotated), turned);

  std::vector<int> distances;
  distances.reserve(static_cast<std::size_t>(descOriginal.rows));
  for (int i = 0; i < descOriginal.rows; ++i) {
    distances.push_back(hammingDistance(descOriginal, i, descTurned, i));
  }
  std::ranges::sort(distances);
  EXPECT_LE(distances[distances.size() / 2], 4) << "median Hamming distance";
}

TEST(Descriptor, WithoutSteeringRotationBreaksTheDescriptor) {
  // Control for the test above: when the angle is ignored (set to 0), the descriptors of the rotated patch are
  // unrelated (about 128 bits apart). This shows the steering is what gives the invariance.
  const cv::Mat image = orbtest::texturedImage(160, 160, 11);
  cv::Mat rotated;
  cv::rotate(image, rotated, cv::ROTATE_90_CLOCKWISE);

  const std::vector<cv::KeyPoint> original = {cv::KeyPoint(80.0F, 80.0F, 31.0F, 0.0F)};
  const std::vector<cv::KeyPoint> turned = {cv::KeyPoint(static_cast<float>(image.rows - 1 - 80), 80.0F, 31.0F, 0.0F)};
  const cv::Mat d0 = orb::computeDescriptors(orb::blurForDescriptors(image), original);
  const cv::Mat d1 = orb::computeDescriptors(orb::blurForDescriptors(rotated), turned);
  EXPECT_GT(hammingDistance(d0, 0, d1, 0), 40);
}

TEST(Descriptor, IsRoughlyInvariantToRotationBy30Degrees) {
  // A turn that is not a multiple of 90 degrees needs interpolation, so pixels, orientations and blur all change a
  // little. The descriptors stay close, but not as close as for the exact 90 degree turn.
  const cv::Mat image = orbtest::texturedImage(220, 220, 11);
  const cv::Point2f center(110.0F, 110.0F);
  const cv::Mat turn = cv::getRotationMatrix2D(center, 30.0, 1.0);  // 2 x 3, CV_64F
  cv::Mat rotated;
  cv::warpAffine(image, rotated, turn, image.size(), cv::INTER_LINEAR);

  std::vector<cv::KeyPoint> original;
  std::vector<cv::KeyPoint> turned;
  for (int dy = -50; dy <= 50; dy += 25) {
    for (int dx = -50; dx <= 50; dx += 25) {
      const double x = 110.0 + dx;
      const double y = 110.0 + dy;
      original.emplace_back(static_cast<float>(x), static_cast<float>(y), 31.0F);
      const double xTurned = turn.at<double>(0, 0) * x + turn.at<double>(0, 1) * y + turn.at<double>(0, 2);
      const double yTurned = turn.at<double>(1, 0) * x + turn.at<double>(1, 1) * y + turn.at<double>(1, 2);
      turned.emplace_back(static_cast<float>(xTurned), static_cast<float>(yTurned), 31.0F);
    }
  }
  orb::assignOrientations(image, original);
  orb::assignOrientations(rotated, turned);

  const cv::Mat descOriginal = orb::computeDescriptors(orb::blurForDescriptors(image), original);
  const cv::Mat descTurned = orb::computeDescriptors(orb::blurForDescriptors(rotated), turned);

  std::vector<int> distances;
  distances.reserve(static_cast<std::size_t>(descOriginal.rows));
  for (int i = 0; i < descOriginal.rows; ++i) {
    distances.push_back(hammingDistance(descOriginal, i, descTurned, i));
  }
  std::ranges::sort(distances);
  EXPECT_LE(distances[distances.size() / 2], 20) << "median Hamming distance";
}

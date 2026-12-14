#include "features/orb_extractor.hpp"

#include "features/brief_pattern.hpp"
#include "test_images.hpp"

#include <gtest/gtest.h>
#include <opencv2/core.hpp>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <numeric>
#include <vector>

namespace {

// EuRoC-sized synthetic image.
cv::Mat euRocLikeImage() { return orbtest::texturedImage(480, 752, 42); }

}  // namespace

TEST(OrbExtractor, BudgetPerLevelSumsToNFeaturesAndShrinks) {
  const orb::OrbExtractor extractor;
  const std::vector<int>& budget = extractor.featuresPerLevel();
  ASSERT_EQ(budget.size(), 8U);
  EXPECT_EQ(std::accumulate(budget.begin(), budget.end(), 0), 1200);
  for (std::size_t i = 1; i < budget.size(); ++i) {
    EXPECT_LE(budget[i], budget[i - 1]);
  }
  EXPECT_NEAR(extractor.scaleFactors()[3], std::pow(1.2F, 3.0F), 1e-4F);
}

TEST(OrbExtractor, KeypointCountIsWithinBudget) {
  const orb::OrbExtractor extractor;
  std::vector<cv::KeyPoint> keypoints;
  cv::Mat descriptors;
  extractor.extract(euRocLikeImage(), keypoints, descriptors);

  EXPECT_LE(keypoints.size(), 1200U);
  EXPECT_GE(keypoints.size(), 900U) << "a textured image should give close to nFeatures keypoints";
  ASSERT_EQ(descriptors.rows, static_cast<int>(keypoints.size()));
  EXPECT_EQ(descriptors.cols, orb::kDescriptorBytes);
  EXPECT_EQ(descriptors.type(), CV_8UC1);
}

TEST(OrbExtractor, KeypointsAreWellFormed) {
  const orb::OrbExtractor extractor;
  const cv::Mat image = euRocLikeImage();
  std::vector<cv::KeyPoint> keypoints;
  cv::Mat descriptors;
  extractor.extract(image, keypoints, descriptors);

  std::array<int, 8> perLevel{};
  for (const cv::KeyPoint& kp : keypoints) {
    ASSERT_GE(kp.octave, 0);
    ASSERT_LT(kp.octave, 8);
    ++perLevel[static_cast<std::size_t>(kp.octave)];
    // Level-0 coordinates lie inside the image, away from the border.
    EXPECT_GE(kp.pt.x, 19.0F);
    EXPECT_GE(kp.pt.y, 19.0F);
    EXPECT_LT(kp.pt.x, static_cast<float>(image.cols) - 19.0F);
    EXPECT_LT(kp.pt.y, static_cast<float>(image.rows) - 19.0F);
    EXPECT_GE(kp.angle, 0.0F);
    EXPECT_LT(kp.angle, 360.0F);
    EXPECT_FLOAT_EQ(kp.size, 31.0F * extractor.scaleFactors()[static_cast<std::size_t>(kp.octave)]);
  }
  // Every level contributes, and no level exceeds its budget.
  for (std::size_t level = 0; level < perLevel.size(); ++level) {
    EXPECT_GT(perLevel[level], 0) << "level " << level;
    EXPECT_LE(perLevel[level], extractor.featuresPerLevel()[level]) << "level " << level;
  }
  // Keypoints are ordered by level, finest first.
  EXPECT_TRUE(std::ranges::is_sorted(keypoints, {}, &cv::KeyPoint::octave));
}

TEST(OrbExtractor, KeypointsAreSpreadOverTheImage) {
  const orb::OrbExtractor extractor;
  const cv::Mat image = euRocLikeImage();
  std::vector<cv::KeyPoint> keypoints;
  cv::Mat descriptors;
  extractor.extract(image, keypoints, descriptors);

  // Level 0 has the most keypoints, so a bias shows most clearly there: both halves of the image must hold about the
  // same share, left / right and top / bottom (within 25%).
  int left = 0;
  int top = 0;
  int level0 = 0;
  for (const cv::KeyPoint& kp : keypoints) {
    if (kp.octave != 0) {
      continue;
    }
    ++level0;
    left += kp.pt.x < static_cast<float>(image.cols) * 0.5F ? 1 : 0;
    top += kp.pt.y < static_cast<float>(image.rows) * 0.5F ? 1 : 0;
  }
  ASSERT_GT(level0, 100);
  const double half = level0 / 2.0;
  EXPECT_GE(left, 0.75 * half) << "left " << left << " of " << level0;
  EXPECT_LE(left, 1.25 * half) << "left " << left << " of " << level0;
  EXPECT_GE(top, 0.75 * half) << "top " << top << " of " << level0;
  EXPECT_LE(top, 1.25 * half) << "top " << top << " of " << level0;

  // Count keypoints in each cell of a 4 x 4 grid. Every cell must have some, and none may hold most of them.
  std::array<int, 16> counts{};
  for (const cv::KeyPoint& kp : keypoints) {
    const int gx = std::min(static_cast<int>(kp.pt.x) * 4 / image.cols, 3);
    const int gy = std::min(static_cast<int>(kp.pt.y) * 4 / image.rows, 3);
    ++counts[static_cast<std::size_t>(gy) * 4U + static_cast<std::size_t>(gx)];
  }
  const int expectedPerCell = static_cast<int>(keypoints.size()) / 16;
  for (std::size_t i = 0; i < counts.size(); ++i) {
    EXPECT_GE(counts[i], expectedPerCell / 3) << "grid cell " << i;
    EXPECT_LE(counts[i], expectedPerCell * 3) << "grid cell " << i;
  }
}

TEST(OrbExtractor, IsDeterministic) {
  const cv::Mat image = euRocLikeImage();
  std::vector<cv::KeyPoint> kpsA;
  std::vector<cv::KeyPoint> kpsB;
  cv::Mat descA;
  cv::Mat descB;
  orb::OrbExtractor{}.extract(image, kpsA, descA);
  orb::OrbExtractor{}.extract(image, kpsB, descB);  // a fresh extractor, to rule out hidden state

  ASSERT_EQ(kpsA.size(), kpsB.size());
  for (std::size_t i = 0; i < kpsA.size(); ++i) {
    EXPECT_EQ(kpsA[i].pt, kpsB[i].pt);
    EXPECT_EQ(kpsA[i].octave, kpsB[i].octave);
    EXPECT_EQ(kpsA[i].angle, kpsB[i].angle);
  }
  EXPECT_EQ(cv::norm(descA, descB, cv::NORM_HAMMING), 0.0);
}

TEST(OrbExtractor, BlankImageGivesNoKeypoints) {
  const orb::OrbExtractor extractor;
  std::vector<cv::KeyPoint> keypoints;
  cv::Mat descriptors;
  extractor.extract(cv::Mat(480, 752, CV_8UC1, cv::Scalar(100)), keypoints, descriptors);
  EXPECT_TRUE(keypoints.empty());
  EXPECT_EQ(descriptors.rows, 0);
  EXPECT_EQ(descriptors.cols, orb::kDescriptorBytes);
}

TEST(OrbExtractor, DescriptorsAreRotationInvariantFor90DegreeTurn) {
  const orb::OrbExtractor extractor;
  const cv::Mat image = euRocLikeImage();
  cv::Mat rotated;
  cv::rotate(image, rotated, cv::ROTATE_90_CLOCKWISE);

  std::vector<cv::KeyPoint> kpsA;
  std::vector<cv::KeyPoint> kpsB;
  cv::Mat descA;
  cv::Mat descB;
  extractor.extract(image, kpsA, descA);
  extractor.extract(rotated, kpsB, descB);

  // Match each keypoint of the original with the keypoint of the rotated image at the mapped position and level.
  // Clockwise rotation maps (x, y) to (rows - 1 - y, x). Some keypoints exist in only one image (the quadtree can pick
  // another one of two near-equal corners, and the pyramid is not exactly rotation symmetric), so only a share needs
  // to match.
  std::vector<int> distances;
  for (std::size_t i = 0; i < kpsA.size(); ++i) {
    const cv::Point2f mapped(static_cast<float>(image.rows - 1) - kpsA[i].pt.y, kpsA[i].pt.x);
    for (std::size_t j = 0; j < kpsB.size(); ++j) {
      if (kpsB[j].octave == kpsA[i].octave && cv::norm(kpsB[j].pt - mapped) < 1.5) {
        distances.push_back(static_cast<int>(
            cv::norm(descA.row(static_cast<int>(i)), descB.row(static_cast<int>(j)), cv::NORM_HAMMING)));
        break;
      }
    }
  }
  ASSERT_GE(distances.size(), kpsA.size() / 3) << "too few keypoints found in both images";
  std::ranges::sort(distances);
  // Unrelated descriptors differ in about 128 bits; matched ones should be far closer.
  EXPECT_LE(distances[distances.size() / 2], 4) << "median Hamming distance of " << distances.size() << " matches";
  EXPECT_LE(distances[distances.size() * 9 / 10], 16) << "90th percentile";
}

TEST(OrbExtractor, PyramidOverloadGivesTheSameFeatures) {
  const orb::OrbExtractor extractor;
  const cv::Mat image = euRocLikeImage();

  std::vector<cv::KeyPoint> direct;
  cv::Mat directDescriptors;
  extractor.extract(image, direct, directDescriptors);

  const std::vector<cv::Mat> pyramid = extractor.buildPyramid(image);
  ASSERT_EQ(pyramid.size(), 8U);
  std::vector<cv::KeyPoint> viaPyramid;
  cv::Mat pyramidDescriptors;
  extractor.extract(pyramid, viaPyramid, pyramidDescriptors);

  ASSERT_EQ(direct.size(), viaPyramid.size());
  for (std::size_t i = 0; i < direct.size(); ++i) {
    EXPECT_EQ(direct[i].pt, viaPyramid[i].pt);
    EXPECT_EQ(direct[i].octave, viaPyramid[i].octave);
  }
  EXPECT_EQ(cv::norm(directDescriptors, pyramidDescriptors, cv::NORM_HAMMING), 0.0);
}

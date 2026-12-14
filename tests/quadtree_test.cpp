#include "features/quadtree.hpp"

#include <gtest/gtest.h>
#include <opencv2/core.hpp>

#include <array>
#include <cstddef>
#include <vector>

namespace {

cv::KeyPoint kp(float x, float y, float response = 1.0F) {
  cv::KeyPoint k;
  k.pt = {x, y};
  k.response = response;
  return k;
}

}  // namespace

TEST(Quadtree, ReturnsExactlyNFeaturesWhenThereAreMany) {
  cv::RNG rng(42);
  std::vector<cv::KeyPoint> input;
  input.reserve(5000U + 64U);
  for (int i = 0; i < 5000; ++i) {
    input.push_back(kp(rng.uniform(0.0F, 752.0F), rng.uniform(0.0F, 480.0F), static_cast<float>(i)));
  }
  const std::vector<cv::KeyPoint> out = orb::distributeQuadtree(input, {0, 0, 752, 480}, 1200);
  EXPECT_LE(out.size(), 1200U);
  EXPECT_GE(out.size(), 1197U);  // splits add 3 nodes at a time, so the count can stop a little short
}

TEST(Quadtree, SpreadsKeypointsOverAllQuadrants) {
  // 2000 keypoints crowded into the top-left corner and a few spread over the rest of the image.
  cv::RNG rng(7);
  std::vector<cv::KeyPoint> input;
  input.reserve(2000U + 64U);
  for (int i = 0; i < 2000; ++i) {
    input.push_back(kp(rng.uniform(0.0F, 100.0F), rng.uniform(0.0F, 100.0F)));
  }
  for (int i = 0; i < 40; ++i) {
    input.push_back(kp(400.0F + static_cast<float>(i) * 8.0F, 300.0F));
  }
  const std::vector<cv::KeyPoint> out = orb::distributeQuadtree(input, {0, 0, 752, 480}, 100);

  std::size_t inCorner = 0;
  for (const cv::KeyPoint& k : out) {
    if (k.pt.x < 100.0F && k.pt.y < 100.0F) {
      ++inCorner;
    }
  }
  // Without distribution the corner would give all 100. With it, the corner keeps only a share and the sparse
  // keypoints still get nodes of their own.
  EXPECT_LT(inCorner, 90U);
  EXPECT_GE(out.size() - inCorner, 15U);
}

TEST(Quadtree, UniformKeypointsGiveABalancedSelectionInEveryQuadrant) {
  // Uniform random keypoints and a budget that does not fill a whole round of splits: the last splits are partial. They
  // must not favour the nodes that come first in the list (the left / top of the image).
  constexpr int kBudget = 300;
  cv::RNG rng(5);
  std::vector<cv::KeyPoint> input;
  input.reserve(6000U + 64U);
  for (int i = 0; i < 6000; ++i) {
    input.push_back(kp(rng.uniform(0.0F, 752.0F), rng.uniform(0.0F, 480.0F), rng.uniform(0.0F, 1.0F)));
  }
  const std::vector<cv::KeyPoint> out = orb::distributeQuadtree(input, {0, 0, 752, 480}, kBudget);
  ASSERT_GE(out.size(), static_cast<std::size_t>(kBudget) - 3U);
  ASSERT_LE(out.size(), static_cast<std::size_t>(kBudget));

  std::array<int, 4> quadrant{};
  for (const cv::KeyPoint& k : out) {
    ++quadrant[(k.pt.x < 376.0F ? 0U : 1U) + (k.pt.y < 240.0F ? 0U : 2U)];
  }
  for (std::size_t q = 0; q < quadrant.size(); ++q) {
    EXPECT_GE(quadrant[q], 0.7 * kBudget / 4.0) << "quadrant " << q;
    EXPECT_LE(quadrant[q], 1.3 * kBudget / 4.0) << "quadrant " << q;
  }
}

TEST(Quadtree, EmptyRootsDoNotUseUpTheBudget) {
  // The region is 3 roots wide, but all keypoints are in the first root. The two empty roots must not count, so the
  // whole budget goes to the one root that has keypoints.
  cv::RNG rng(9);
  std::vector<cv::KeyPoint> input;
  input.reserve(500U + 64U);
  for (int i = 0; i < 500; ++i) {
    input.push_back(kp(rng.uniform(0.0F, 100.0F), rng.uniform(0.0F, 100.0F), rng.uniform(0.0F, 1.0F)));
  }
  const std::vector<cv::KeyPoint> out = orb::distributeQuadtree(input, {0, 0, 300, 100}, 40);
  EXPECT_GE(out.size(), 37U);
  EXPECT_LE(out.size(), 40U);
}

TEST(Quadtree, KeepsTheStrongestKeypointOfASingleNode) {
  // One node covers everything: the keypoint with the highest response is the one kept.
  const std::vector<cv::KeyPoint> input = {kp(10, 10, 1.0F), kp(12, 11, 5.0F), kp(11, 13, 3.0F)};
  const std::vector<cv::KeyPoint> out = orb::distributeQuadtree(input, {0, 0, 20, 20}, 1);
  ASSERT_EQ(out.size(), 1U);
  EXPECT_FLOAT_EQ(out[0].response, 5.0F);
}

TEST(Quadtree, IgnoresKeypointsOutsideTheRegion) {
  const std::vector<cv::KeyPoint> input = {kp(-5, 10, 9.0F), kp(50, 50, 1.0F), kp(500, 500, 9.0F)};
  const std::vector<cv::KeyPoint> out = orb::distributeQuadtree(input, {0, 0, 100, 100}, 10);
  ASSERT_EQ(out.size(), 1U);
  EXPECT_FLOAT_EQ(out[0].pt.x, 50.0F);
}

TEST(Quadtree, IsDeterministic) {
  cv::RNG rng(3);
  std::vector<cv::KeyPoint> input;
  input.reserve(800U + 64U);
  for (int i = 0; i < 800; ++i) {
    input.push_back(kp(rng.uniform(0.0F, 300.0F), rng.uniform(0.0F, 300.0F), rng.uniform(0.0F, 300.0F)));
  }
  const auto a = orb::distributeQuadtree(input, {0, 0, 300, 300}, 150);
  const auto b = orb::distributeQuadtree(input, {0, 0, 300, 300}, 150);
  ASSERT_EQ(a.size(), b.size());
  for (std::size_t i = 0; i < a.size(); ++i) {
    EXPECT_EQ(a[i].pt.x, b[i].pt.x);
    EXPECT_EQ(a[i].pt.y, b[i].pt.y);
  }
}

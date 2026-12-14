#include "features/fast_grid.hpp"

#include "test_images.hpp"

#include <gtest/gtest.h>
#include <opencv2/core.hpp>
#include <opencv2/features2d.hpp>

#include <cstddef>
#include <set>
#include <utility>
#include <vector>

namespace {

// A textured EuRoC-sized image with plenty of FAST corners. (A clean grid of bright squares is a poor test image: its
// corners all have the same score as their neighbours, so the non-maximum suppression of cv::FAST removes them.)
cv::Mat texturedFrame() { return orbtest::texturedImage(480, 752, 3); }

}  // namespace

TEST(FastGrid, FindsCornersOnAStrongPattern) {
  const cv::Mat image = texturedFrame();
  const std::vector<cv::KeyPoint> kps = orb::detectFastPerCell(image, {});
  EXPECT_GT(kps.size(), 1000U);
}

TEST(FastGrid, KeepsKeypointsInsideTheBorderMargin) {
  const cv::Mat image = texturedFrame();
  const orb::FastGridParams params{};
  for (const cv::KeyPoint& kp : orb::detectFastPerCell(image, params)) {
    EXPECT_GE(kp.pt.x, static_cast<float>(params.borderMargin));
    EXPECT_GE(kp.pt.y, static_cast<float>(params.borderMargin));
    EXPECT_LT(kp.pt.x, static_cast<float>(image.cols - params.borderMargin));
    EXPECT_LT(kp.pt.y, static_cast<float>(image.rows - params.borderMargin));
  }
}

TEST(FastGrid, NoKeypointIsReportedTwice) {
  const cv::Mat image = texturedFrame();
  const std::vector<cv::KeyPoint> kps = orb::detectFastPerCell(image, {});
  for (std::size_t i = 0; i < kps.size(); ++i) {
    for (std::size_t j = i + 1; j < kps.size(); ++j) {
      ASSERT_FALSE(kps[i].pt == kps[j].pt) << "duplicate at index " << i << " and " << j;
    }
  }
}

TEST(FastGrid, FlatImageHasNoCorners) {
  const cv::Mat image(480, 752, CV_8UC1, cv::Scalar(90));
  EXPECT_TRUE(orb::detectFastPerCell(image, {}).empty());
}

TEST(FastGrid, FallbackThresholdFindsLowContrastCorners) {
  // The same texture squeezed into +-8 grey levels around 100: every step is below the first threshold (20) and above
  // the fallback (7) for the strongest edges.
  cv::Mat image;
  texturedFrame().convertTo(image, CV_8UC1, 0.06, 100.0 - 128.0 * 0.06);

  orb::FastGridParams noFallback;
  noFallback.minThreshold = noFallback.iniThreshold;  // no second pass
  EXPECT_TRUE(orb::detectFastPerCell(image, noFallback).empty());

  EXPECT_FALSE(orb::detectFastPerCell(image, {}).empty());
}

TEST(FastGrid, FallbackOnlyAddsCornersInCellsThatHadTooFew) {
  // A cell that has enough corners with the first threshold is not searched again, so every corner of the detection
  // without fallback is still there with the fallback.
  const cv::Mat image = texturedFrame();
  orb::FastGridParams noFallback;
  noFallback.minThreshold = noFallback.iniThreshold;
  const std::vector<cv::KeyPoint> withFallback = orb::detectFastPerCell(image, {});
  const std::vector<cv::KeyPoint> without = orb::detectFastPerCell(image, noFallback);

  std::set<std::pair<int, int>> positions;
  for (const cv::KeyPoint& kp : withFallback) {
    positions.emplace(cvRound(kp.pt.x), cvRound(kp.pt.y));
  }
  EXPECT_GE(withFallback.size(), without.size());
  for (const cv::KeyPoint& kp : without) {
    EXPECT_TRUE(positions.contains({cvRound(kp.pt.x), cvRound(kp.pt.y)}));
  }
}

TEST(FastGrid, FindsTheCornersOfAFullImageFastAndHasNoBlindBandInACell) {
  // Without the fallback, the grid detector must find (nearly) every corner that FAST finds on the whole image inside
  // the valid area. A grid that searches each cell as a bare rectangle would lose the 3 px band at the start of every
  // cell (cv::FAST reports nothing within 3 px of the rectangle edge), about 15% of the corners.
  const cv::Mat image = orbtest::texturedImage(480, 752, 21);
  orb::FastGridParams params;
  params.minThreshold = params.iniThreshold;  // no fallback pass

  std::vector<cv::KeyPoint> reference;
  cv::FAST(image, reference, params.iniThreshold, /*nonmaxSuppression=*/true);
  const int margin = params.borderMargin;

  const std::vector<cv::KeyPoint> found = orb::detectFastPerCell(image, params);
  std::set<std::pair<int, int>> foundPositions;
  for (const cv::KeyPoint& kp : found) {
    foundPositions.emplace(cvRound(kp.pt.x), cvRound(kp.pt.y));
  }

  int expected = 0;
  int hits = 0;
  for (const cv::KeyPoint& kp : reference) {
    const int x = cvRound(kp.pt.x);
    const int y = cvRound(kp.pt.y);
    if (x < margin || y < margin || x >= image.cols - margin || y >= image.rows - margin) {
      continue;
    }
    ++expected;
    hits += static_cast<int>(foundPositions.contains({x, y}));
  }
  ASSERT_GT(expected, 1000) << "the test image should have many corners";
  EXPECT_GE(hits, expected * 97 / 100) << hits << " of " << expected << " full-image FAST corners found";

  // No offset inside a cell (measured from the start of the cell) may be empty, in x or in y.
  std::vector<int> perOffsetX(static_cast<std::size_t>(params.cellSize), 0);
  std::vector<int> perOffsetY(static_cast<std::size_t>(params.cellSize), 0);
  for (const cv::KeyPoint& kp : found) {
    ++perOffsetX[static_cast<std::size_t>((cvRound(kp.pt.x) - margin) % params.cellSize)];
    ++perOffsetY[static_cast<std::size_t>((cvRound(kp.pt.y) - margin) % params.cellSize)];
  }
  for (std::size_t offset = 0; offset < perOffsetX.size(); ++offset) {
    EXPECT_GT(perOffsetX[offset], 0) << "no corner at x offset " << offset << " inside a cell";
    EXPECT_GT(perOffsetY[offset], 0) << "no corner at y offset " << offset << " inside a cell";
  }
}

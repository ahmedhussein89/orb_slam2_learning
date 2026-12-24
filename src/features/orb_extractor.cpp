#include "features/orb_extractor.hpp"

#include "core/profiling.hpp"
#include "features/brief_pattern.hpp"
#include "features/fast_grid.hpp"
#include "features/image_pyramid.hpp"
#include "features/orientation.hpp"
#include "features/quadtree.hpp"
#include "features/rbrief.hpp"

#include <algorithm>
#include <cassert>
#include <cmath>
#include <cstddef>
#include <utility>

namespace orb {
namespace {

/// Side of the patch that orientation and descriptor look at, at level 0 [px]. Stored in `KeyPoint::size`.
constexpr float kPatchSize = 31.0F;

/// Splits `nFeatures` over the levels as a geometric series with ratio 1 / scaleFactor: level 0 gets the largest
/// share and each coarser level gets 1 / scaleFactor times the previous one. A level k is about scaleFactor^k times
/// smaller in each dimension, and it gets scaleFactor^k times fewer keypoints. The last level takes whatever is
/// left, so the sum is exactly `nFeatures`.
std::vector<int> splitFeaturesOverLevels(int nFeatures, double scaleFactor, int nLevels) {
  const double ratio = 1.0 / scaleFactor;
  // Sum of a geometric series: first * (1 - ratio^n) / (1 - ratio) = nFeatures.
  double share = static_cast<double>(nFeatures) * (1.0 - ratio) / (1.0 - std::pow(ratio, nLevels));

  std::vector<int> perLevel(static_cast<std::size_t>(nLevels), 0);
  int assigned = 0;
  for (int level = 0; level < nLevels - 1; ++level) {
    perLevel[static_cast<std::size_t>(level)] = static_cast<int>(std::lround(share));
    assigned += perLevel[static_cast<std::size_t>(level)];
    share *= ratio;
  }
  perLevel[static_cast<std::size_t>(nLevels - 1)] = std::max(nFeatures - assigned, 0);
  return perLevel;
}

}  // namespace

OrbExtractor::OrbExtractor(const OrbExtractorParams& params) : settings(params) {
  assert(params.nFeatures > 0 && params.nLevels >= 1 && params.scaleFactor > 1.0);

  levelScales.reserve(static_cast<std::size_t>(settings.nLevels));
  double scale = 1.0;
  for (int level = 0; level < settings.nLevels; ++level) {
    levelScales.push_back(static_cast<float>(scale));
    scale *= settings.scaleFactor;
  }
  levelBudgets = splitFeaturesOverLevels(settings.nFeatures, settings.scaleFactor, settings.nLevels);
}

std::vector<cv::Mat> OrbExtractor::buildPyramid(const cv::Mat& gray) const {
  return buildImagePyramid(gray, settings.scaleFactor, settings.nLevels);
}

void OrbExtractor::extract(const cv::Mat& gray, std::vector<cv::KeyPoint>& keypoints, cv::Mat& descriptors) const {
  assert(!gray.empty() && gray.type() == CV_8UC1);
  extract(buildPyramid(gray), keypoints, descriptors);
}

void OrbExtractor::extract(const std::vector<cv::Mat>& pyramid, std::vector<cv::KeyPoint>& keypoints,
                           cv::Mat& descriptors) const {
  ORB_ZONE("OrbExtractor::extract");
  assert(std::cmp_equal(pyramid.size(), settings.nLevels));

  keypoints.clear();

  FastGridParams fastParams;
  fastParams.cellSize = settings.cellSize;
  fastParams.iniThreshold = settings.iniThFast;
  fastParams.minThreshold = settings.minThFast;
  fastParams.borderMargin = kDescriptorBorder;

  std::vector<cv::Mat> levelDescriptors;
  levelDescriptors.reserve(pyramid.size());

  for (int level = 0; level < settings.nLevels; ++level) {
    const cv::Mat& image = pyramid[static_cast<std::size_t>(level)];
    const float scale = levelScales[static_cast<std::size_t>(level)];

    // Detect on the sharp image, then spread the corners evenly with the quadtree. The region is the area where
    // detection is allowed (inside the border margin).
    const std::vector<cv::KeyPoint> corners = detectFastPerCell(image, fastParams);
    const cv::Rect region(kDescriptorBorder, kDescriptorBorder, image.cols - 2 * kDescriptorBorder,
                          image.rows - 2 * kDescriptorBorder);
    std::vector<cv::KeyPoint> levelKeypoints;
    if (!corners.empty() && !region.empty()) {
      levelKeypoints = distributeQuadtree(corners, region, levelBudgets[static_cast<std::size_t>(level)]);
    }

    // Orientation uses the sharp image; the descriptor uses the blurred one.
    assignOrientations(image, levelKeypoints);
    levelDescriptors.push_back(computeDescriptors(blurForDescriptors(image), levelKeypoints));

    // Convert to level-0 coordinates and tag with the level.
    for (cv::KeyPoint& kp : levelKeypoints) {
      kp.octave = level;
      kp.size = kPatchSize * scale;
      kp.pt *= scale;
      keypoints.push_back(kp);
    }
  }

  if (keypoints.empty()) {
    descriptors = cv::Mat(0, kDescriptorBytes, CV_8UC1);
    return;
  }
  cv::vconcat(levelDescriptors, descriptors);
}

}  // namespace orb

#include "features/fast_grid.hpp"

#include <opencv2/features2d.hpp>

#include <algorithm>
#include <cassert>
#include <cstddef>
#include <utility>

namespace orb {
namespace {

/// cv::FAST needs a full 16-pixel Bresenham circle of radius 3 around a pixel, so on a rectangle it never reports
/// corners closer than this to the rectangle edge. The search rectangle of a cell is grown by this much on every side.
constexpr int kFastRadius = 3;

/// FAST on one rectangle of the image. Keypoints come back in image coordinates.
std::vector<cv::KeyPoint> fastInRect(const cv::Mat& image, const cv::Rect& rect, int threshold) {
  std::vector<cv::KeyPoint> corners;
  cv::FAST(image(rect), corners, threshold, /*nonmaxSuppression=*/true);
  for (cv::KeyPoint& kp : corners) {
    kp.pt.x += static_cast<float>(rect.x);
    kp.pt.y += static_cast<float>(rect.y);
  }
  return corners;
}

}  // namespace

std::vector<cv::KeyPoint> detectFastPerCell(const cv::Mat& image, const FastGridParams& params) {
  assert(!image.empty() && image.type() == CV_8UC1);
  assert(params.cellSize > 0);
  assert(params.borderMargin >= kFastRadius);
  assert(params.minThreshold <= params.iniThreshold);

  std::vector<cv::KeyPoint> keypoints;

  // Only the area that is far enough from every image edge takes part in detection.
  const int minX = params.borderMargin;
  const int minY = params.borderMargin;
  const int maxX = image.cols - params.borderMargin;  // exclusive
  const int maxY = image.rows - params.borderMargin;  // exclusive
  if (maxX <= minX || maxY <= minY) {
    return keypoints;
  }

  for (int cellY = minY; cellY < maxY; cellY += params.cellSize) {
    for (int cellX = minX; cellX < maxX; cellX += params.cellSize) {
      // The cell this loop owns, clipped to the valid area.
      const int ownX1 = std::min(cellX + params.cellSize, maxX);
      const int ownY1 = std::min(cellY + params.cellSize, maxY);

      // The area searched: the cell grown by the FAST radius on every side, so that corners on the cell edge (and in
      // the first and last kFastRadius pixels of the valid area) are reported. The valid area itself is grown by the
      // same radius; borderMargin >= kFastRadius keeps that inside the image.
      const int searchX0 = std::max(cellX - kFastRadius, minX - kFastRadius);
      const int searchY0 = std::max(cellY - kFastRadius, minY - kFastRadius);
      const int searchX1 = std::min(ownX1 + kFastRadius, maxX + kFastRadius);
      const int searchY1 = std::min(ownY1 + kFastRadius, maxY + kFastRadius);
      const cv::Rect searchRect(searchX0, searchY0, searchX1 - searchX0, searchY1 - searchY0);

      std::vector<cv::KeyPoint> corners = fastInRect(image, searchRect, params.iniThreshold);
      if (std::cmp_less(corners.size(), params.minCorners)) {
        corners = fastInRect(image, searchRect, params.minThreshold);
      }

      for (const cv::KeyPoint& kp : corners) {
        const bool inOwnCell = kp.pt.x >= static_cast<float>(cellX) && kp.pt.x < static_cast<float>(ownX1) &&
                               kp.pt.y >= static_cast<float>(cellY) && kp.pt.y < static_cast<float>(ownY1);
        if (inOwnCell) {
          keypoints.push_back(kp);
        }
      }
    }
  }
  return keypoints;
}

}  // namespace orb

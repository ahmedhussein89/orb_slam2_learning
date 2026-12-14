#include "map/frame.hpp"

#include <algorithm>
#include <cassert>
#include <cmath>
#include <utility>

namespace orb {
namespace {

/// Cell index range [first, last] along one axis that a window [low, high] (in pixels from the grid origin) can touch.
/// Returns false if the window lies completely outside the grid (or is NaN). The clamp happens in float, before the
/// conversion to int, so huge or infinite values are well defined.
bool cellRange(float low, float high, float cellsPerPixel, int nCells, int& first, int& last) {
  const float firstCell = std::floor(low * cellsPerPixel);
  const float lastCell = std::floor(high * cellsPerPixel);
  const auto maxCell = static_cast<float>(nCells - 1);
  if (!(lastCell >= 0.0F) || !(firstCell <= maxCell)) {  // negated tests also reject NaN
    return false;
  }
  first = static_cast<int>(std::max(firstCell, 0.0F));
  last = static_cast<int>(std::min(lastCell, maxCell));
  return first <= last;
}

/// Cell index of a coordinate (pixels from the grid origin), or -1 if it is outside [0, nCells) or NaN.
int cellOf(float offset, float cellsPerPixel, int nCells) {
  const float cell = std::floor(offset * cellsPerPixel);
  if (cell < 0.0F || cell >= static_cast<float>(nCells) || std::isnan(cell)) {
    return -1;
  }
  return static_cast<int>(cell);
}

}  // namespace

KeypointGrid buildKeypointGrid(std::span<const cv::KeyPoint> keypoints, const ImageBounds& bounds) {
  assert(bounds.maxX > bounds.minX && bounds.maxY > bounds.minY);

  KeypointGrid grid;
  grid.bounds = bounds;
  grid.cellsPerPixelX = static_cast<float>(KeypointGrid::kCols) / (bounds.maxX - bounds.minX);
  grid.cellsPerPixelY = static_cast<float>(KeypointGrid::kRows) / (bounds.maxY - bounds.minY);

  // Counting sort by cell: pass 1 finds the cell of every keypoint and counts per cell, then prefix sums give the cell
  // offsets, pass 2 places the indices. Keypoints are visited in increasing index order, so each cell is sorted.
  constexpr int kOutside = -1;
  std::vector<int> cellOfKeypoint(keypoints.size(), kOutside);
  grid.cellStart.assign(static_cast<std::size_t>(KeypointGrid::kCells) + 1, 0);
  std::size_t nStored = 0;
  for (std::size_t i = 0; i < keypoints.size(); ++i) {
    const int cellX = cellOf(keypoints[i].pt.x - bounds.minX, grid.cellsPerPixelX, KeypointGrid::kCols);
    const int cellY = cellOf(keypoints[i].pt.y - bounds.minY, grid.cellsPerPixelY, KeypointGrid::kRows);
    if (cellX < 0 || cellY < 0) {
      continue;  // outside the image bounds
    }
    const int cell = cellY * KeypointGrid::kCols + cellX;
    cellOfKeypoint[i] = cell;
    ++grid.cellStart[static_cast<std::size_t>(cell) + 1];
    ++nStored;
  }
  for (std::size_t c = 0; c < static_cast<std::size_t>(KeypointGrid::kCells); ++c) {
    grid.cellStart[c + 1] += grid.cellStart[c];
  }

  grid.indices.resize(nStored);
  std::vector<std::uint32_t> next(grid.cellStart.begin(), grid.cellStart.end() - 1);
  for (std::size_t i = 0; i < keypoints.size(); ++i) {
    if (cellOfKeypoint[i] == kOutside) continue;
    grid.indices[next[static_cast<std::size_t>(cellOfKeypoint[i])]++] = static_cast<std::uint32_t>(i);
  }
  return grid;
}

void featuresInArea(const KeypointGrid& grid, std::span<const cv::KeyPoint> keypoints, float x, float y, float radius,
                    int minLevel, int maxLevel, std::vector<std::uint32_t>& found) {
  found.clear();
  if (grid.empty()) {
    return;
  }

  // Only the cells that overlap the search square can contain a result.
  int firstX = 0;
  int lastX = 0;
  int firstY = 0;
  int lastY = 0;
  if (!cellRange(x - radius - grid.bounds.minX, x + radius - grid.bounds.minX, grid.cellsPerPixelX, KeypointGrid::kCols,
                 firstX, lastX) ||
      !cellRange(y - radius - grid.bounds.minY, y + radius - grid.bounds.minY, grid.cellsPerPixelY, KeypointGrid::kRows,
                 firstY, lastY)) {
    return;
  }

  for (int cellY = firstY; cellY <= lastY; ++cellY) {
    // The cells firstX..lastX of one grid row are consecutive in `indices`: scan them as one range.
    const auto rowStart = static_cast<std::size_t>(cellY) * static_cast<std::size_t>(KeypointGrid::kCols);
    const std::size_t rowFirst = rowStart + static_cast<std::size_t>(firstX);
    const std::size_t rowLast = rowStart + static_cast<std::size_t>(lastX);
    for (std::size_t k = grid.cellStart[rowFirst]; k < grid.cellStart[rowLast + 1]; ++k) {
      const std::uint32_t index = grid.indices[k];
      const cv::KeyPoint& kp = keypoints[index];
      if (kp.octave < minLevel || (maxLevel >= 0 && kp.octave > maxLevel)) continue;
      if (std::abs(kp.pt.x - x) < radius && std::abs(kp.pt.y - y) < radius) {
        found.push_back(index);
      }
    }
  }
}

std::vector<std::uint32_t> featuresInArea(const KeypointGrid& grid, std::span<const cv::KeyPoint> keypoints, float x,
                                          float y, float radius, int minLevel, int maxLevel) {
  std::vector<std::uint32_t> found;
  featuresInArea(grid, keypoints, x, y, radius, minLevel, maxLevel, found);
  return found;
}

std::vector<std::uint32_t> featuresInArea(const Frame& frame, float x, float y, float radius, int minLevel,
                                          int maxLevel) {
  return featuresInArea(frame.grid, frame.keypoints, x, y, radius, minLevel, maxLevel);
}

std::optional<Eigen::Vector3d> unprojectKeypoint(const Frame& frame, std::size_t index) {
  assert(index < frame.keypoints.size());
  const float z = frame.depth[index];
  if (z <= 0.0F) {
    return std::nullopt;
  }
  const cv::Point2f& pt = frame.keypoints[index].pt;
  return frame.camera.unproject(static_cast<double>(pt.x), static_cast<double>(pt.y), static_cast<double>(z));
}

Frame buildFrame(const cv::Mat& left, const cv::Mat& right, std::int64_t timestampNs, const StereoCamera& camera,
                 const OrbExtractor& extractor, const FrameParams& params) {
  assert(left.size() == right.size() && left.type() == CV_8UC1 && right.type() == CV_8UC1);

  Frame frame;
  frame.timestampNs = timestampNs;
  frame.camera = camera;
  frame.thDepth = params.thDepthFactor * camera.baseline();
  frame.scaleFactors = extractor.scaleFactors();

  // One pyramid per image: used for the extraction and again for the SAD windows of the stereo matching.
  const std::vector<cv::Mat> leftPyramid = extractor.buildPyramid(left);
  const std::vector<cv::Mat> rightPyramid = extractor.buildPyramid(right);
  extractor.extract(leftPyramid, frame.keypoints, frame.descriptors);
  extractor.extract(rightPyramid, frame.keypointsRight, frame.descriptorsRight);

  StereoMatches matches = computeStereoMatches(
      {.keypoints = frame.keypoints, .descriptors = frame.descriptors, .pyramid = leftPyramid},
      {.keypoints = frame.keypointsRight, .descriptors = frame.descriptorsRight, .pyramid = rightPyramid},
      frame.scaleFactors, camera, params.stereo);
  frame.uRight = std::move(matches.uRight);
  frame.depth = std::move(matches.depth);

  frame.grid = buildKeypointGrid(
      frame.keypoints,
      {.minX = 0.0F, .maxX = static_cast<float>(left.cols), .minY = 0.0F, .maxY = static_cast<float>(left.rows)});
  return frame;
}

}  // namespace orb

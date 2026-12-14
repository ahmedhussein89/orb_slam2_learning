#pragma once

#include <opencv2/core.hpp>

#include <cstddef>
#include <cstdint>
#include <span>
#include <vector>

namespace orb {

/// Bounds of the image area that keypoints can have, in level-0 pixels: [minX, maxX) x [minY, maxY).
struct ImageBounds final {
  float minX = 0.0F;
  float maxX = 0.0F;
  float minY = 0.0F;
  float maxY = 0.0F;
};

/// Uniform grid over the image for fast "which keypoints are near (x, y)" queries. The grid is `kCols` x `kRows` cells
/// (64 x 48), stored row by row. Flat layout (counting sort): the keypoint indices of all cells live in one array,
/// grouped by cell; `cellStart` gives the range of each cell. Within a cell the indices are in increasing order.
struct KeypointGrid final {
  static constexpr int kCols = 64;
  static constexpr int kRows = 48;
  static constexpr int kCells = kCols * kRows;

  ImageBounds bounds;
  float cellsPerPixelX = 0.0F;  ///< kCols / (maxX - minX)
  float cellsPerPixelY = 0.0F;  ///< kRows / (maxY - minY)

  /// `kCells + 1` offsets into `indices`: cell c owns indices[cellStart[c] .. cellStart[c + 1]). Empty for a default
  /// grid (no queries return anything).
  std::vector<std::uint32_t> cellStart;
  std::vector<std::uint32_t> indices;  ///< Keypoint indices (into the keypoint array the grid was built from).

  [[nodiscard]] bool empty() const { return cellStart.empty(); }

  /// Keypoint indices of cell (cellX, cellY), in increasing order. Preconditions: grid not empty, cell inside.
  [[nodiscard]] std::span<const std::uint32_t> cell(int cellX, int cellY) const {
    const int flat = cellY * kCols + cellX;
    const auto c = static_cast<std::size_t>(flat);
    return std::span<const std::uint32_t>(indices).subspan(cellStart[c], cellStart[c + 1] - cellStart[c]);
  }
};

/// Distributes the keypoints of an image of the given size over the 64 x 48 grid. A keypoint outside the bounds (or
/// with a NaN coordinate) is not stored: `featuresInArea` cannot find it. A keypoint belongs to the cell that
/// contains it (floor; the original ORB-SLAM2 rounds, see ROADMAP section 8).
[[nodiscard]] KeypointGrid buildKeypointGrid(std::span<const cv::KeyPoint> keypoints, const ImageBounds& bounds);

/// Indices of the keypoints inside the square of half side `radius` around (x, y) (|dx| < radius and |dy| < radius)
/// whose pyramid level is in [minLevel, maxLevel]. A negative `maxLevel` means "no upper limit". `keypoints` is the
/// array the grid was built from. Cells are visited row by row and each cell in index order, so the result order is
/// deterministic. `found` is cleared first and keeps its capacity: reuse one vector over many queries.
void featuresInArea(const KeypointGrid& grid, std::span<const cv::KeyPoint> keypoints, float x, float y, float radius,
                    int minLevel, int maxLevel, std::vector<std::uint32_t>& found);

/// Same, returning a new vector. `maxLevel < 0` = no upper limit.
[[nodiscard]] std::vector<std::uint32_t> featuresInArea(const KeypointGrid& grid,
                                                        std::span<const cv::KeyPoint> keypoints, float x, float y,
                                                        float radius, int minLevel = 0, int maxLevel = -1);

}  // namespace orb

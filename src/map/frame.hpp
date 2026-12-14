#pragma once

#include "core/stereo_camera.hpp"
#include "features/orb_extractor.hpp"
#include "features/stereo_matching.hpp"

#include <opencv2/core.hpp>
#include <sophus/se3.hpp>

#include <Eigen/Core>
#include <cstddef>
#include <cstdint>
#include <optional>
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

/// One stereo frame: the features of both images, the stereo depth of the left keypoints, the camera, and the pose.
/// Plain data. Keypoints are in rectified (= undistorted) pixel coordinates, because the images are rectified before
/// feature extraction.
///
/// Two things to know before copying a Frame into a KeyFrame:
///  - `descriptors` / `descriptorsRight` are `cv::Mat`: copying a Frame copies only the header and shares the pixels
///    (reference counted). A KeyFrame must `clone()` the descriptors it keeps, or it will alias the frame's buffer.
///  - The keypoints are an array of structs (`cv::KeyPoint`, 28 bytes each), not the struct of arrays that
///    docs/architecture.md prefers. Known deviation: it keeps the extractor and the OpenCV helpers simple. Revisit it
///    if profiling shows the keypoint scans (grid queries, matching) are memory bound.
struct Frame final {
  std::int64_t timestampNs = 0;  ///< EuRoC timestamp [ns].

  StereoCamera camera;   ///< Rectified intrinsics and bf.
  double thDepth = 0.0;  ///< Depth [m] that separates close points (reliable depth) from far points: 35 baselines.
  std::vector<float> scaleFactors;  ///< scaleFactor^level of the extractor that made the keypoints.

  std::vector<cv::KeyPoint> keypoints;       ///< Left image, level-0 pixels, `octave` = pyramid level.
  cv::Mat descriptors;                       ///< Left descriptors, CV_8UC1, one 32-byte row per left keypoint.
  std::vector<cv::KeyPoint> keypointsRight;  ///< Right image.
  cv::Mat descriptorsRight;                  ///< Right descriptors.

  std::vector<float> uRight;  ///< Per left keypoint: x in the right image [px], -1 when there is no stereo match.
  std::vector<float> depth;   ///< Per left keypoint: depth [m], -1 when there is no stereo match.

  KeypointGrid grid;  ///< Grid over `keypoints`.

  Sophus::SE3d tcw;  ///< Pose: world -> camera. Identity until tracking sets it.
};

/// Settings for building a frame.
struct FrameParams final {
  /// ORB-SLAM2 `ThDepth`: the close/far limit in baselines. The paper text says 40, the code and EuRoC.yaml use 35;
  /// we follow the code.
  double thDepthFactor = 35.0;
  StereoMatchParams stereo{};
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

/// Convenience overload for the left keypoints of a frame.
[[nodiscard]] std::vector<std::uint32_t> featuresInArea(const Frame& frame, float x, float y, float radius,
                                                        int minLevel = 0, int maxLevel = -1);

/// 3D point of keypoint `index` in camera coordinates from its stereo depth. Empty if the keypoint has no stereo match.
[[nodiscard]] std::optional<Eigen::Vector3d> unprojectKeypoint(const Frame& frame, std::size_t index);

/// Builds a frame from a rectified stereo pair: extracts ORB features from both images (one pyramid per image), matches
/// them (`computeStereoMatches`) and fills the grid. Both images are CV_8UC1 and have the same size.
[[nodiscard]] Frame buildFrame(const cv::Mat& left, const cv::Mat& right, std::int64_t timestampNs,
                               const StereoCamera& camera, const OrbExtractor& extractor,
                               const FrameParams& params = {});

}  // namespace orb

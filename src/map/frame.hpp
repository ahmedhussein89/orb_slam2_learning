#pragma once

#include "core/stereo_camera.hpp"
#include "features/keypoint_grid.hpp"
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
/// ORB-SLAM2 `ThDepth` default (see `FrameParams::thDepthFactor`).
inline constexpr double kDefaultThDepth = 35.0;

struct FrameParams final {
  /// ORB-SLAM2 `ThDepth`: the close/far limit in baselines. The paper text says 40, the code and EuRoC.yaml use 35;
  /// we follow the code.
  double thDepthFactor = kDefaultThDepth;
  StereoMatchParams stereo{};
};

/// Convenience overload for the left keypoints of a frame.
[[nodiscard]] std::vector<std::uint32_t> featuresInArea(const Frame& frame, float xPx, float yPx, float radius,
                                                        int minLevel = 0, int maxLevel = -1);

/// 3D point of keypoint `index` in camera coordinates from its stereo depth. Empty if the keypoint has no stereo match.
[[nodiscard]] std::optional<Eigen::Vector3d> unprojectKeypoint(const Frame& frame, std::size_t index);

/// Builds a frame from a rectified stereo pair: extracts ORB features from both images (one pyramid per image), matches
/// them (`computeStereoMatches`) and fills the grid. Both images are CV_8UC1 and have the same size.
[[nodiscard]] Frame buildFrame(const cv::Mat& left, const cv::Mat& right, std::int64_t timestampNs,
                               const StereoCamera& camera, const OrbExtractor& extractor,
                               const FrameParams& params = {});

}  // namespace orb

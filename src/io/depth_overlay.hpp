#pragma once

#include "io/io_error.hpp"

#include <opencv2/core.hpp>

#include <expected>
#include <filesystem>
#include <span>

namespace orb {

/// Settings of the depth overlay picture.
struct DepthOverlayParams final {
  float maxDepth = 20.0F;  ///< Depths at or beyond this value [m] get the "far" colour.
  int radius = 3;          ///< Radius of the keypoint circles [px].
};

/// Draws the stereo depth of every keypoint on top of the left image, for visual checks. A keypoint with a stereo
/// match (depth > 0) becomes a filled circle coloured by depth: red = near, blue = far (JET colour map). A keypoint
/// without a match becomes a small grey ring. Returns a CV_8UC3 (BGR) image of the same size as `gray`.
/// Preconditions: `gray` is CV_8UC1 and non-empty, `depth.size() == keypoints.size()`.
[[nodiscard]] cv::Mat renderDepthOverlay(const cv::Mat& gray, std::span<const cv::KeyPoint> keypoints,
                                         std::span<const float> depth, const DepthOverlayParams& params = {});

/// Renders the overlay and writes it as an image file (the extension, normally ".png", selects the format).
/// Fails with Invalid for bad arguments and OpenFailed if the file cannot be written.
[[nodiscard]] std::expected<void, IoError> writeDepthOverlay(const std::filesystem::path& path, const cv::Mat& gray,
                                                             std::span<const cv::KeyPoint> keypoints,
                                                             std::span<const float> depth,
                                                             const DepthOverlayParams& params = {});

}  // namespace orb

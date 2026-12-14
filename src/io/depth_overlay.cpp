#include "io/depth_overlay.hpp"

#include <opencv2/imgcodecs.hpp>
#include <opencv2/imgproc.hpp>

#include <algorithm>
#include <array>
#include <cassert>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <format>

namespace orb {
namespace {

constexpr int kColorLevels = 256;
using ColorTable = std::array<cv::Scalar, kColorLevels>;

/// The 256 JET colours (BGR), indexed by 255 * t where t = 0 is the nearest depth: red = near, blue = far. Built with
/// the OpenCV colour map on a 256 x 1 ramp, once per rendered picture.
ColorTable buildDepthColorTable() {
  cv::Mat ramp(kColorLevels, 1, CV_8UC1);
  for (int i = 0; i < kColorLevels; ++i) {
    // JET goes blue (0) to red (255); invert so that near (i = 0) is red.
    ramp.at<std::uint8_t>(i, 0) = static_cast<std::uint8_t>(kColorLevels - 1 - i);
  }
  cv::Mat colors;
  cv::applyColorMap(ramp, colors, cv::COLORMAP_JET);
  ColorTable table;
  for (int i = 0; i < kColorLevels; ++i) {
    const cv::Vec3b bgr = colors.at<cv::Vec3b>(i, 0);
    table[static_cast<std::size_t>(i)] = cv::Scalar(bgr[0], bgr[1], bgr[2]);
  }
  return table;
}

const cv::Scalar& depthColor(const ColorTable& table, float depth, float maxDepth) {
  const float t = std::clamp(depth / maxDepth, 0.0F, 1.0F);
  return table[static_cast<std::size_t>(std::lround(static_cast<double>(t) * (kColorLevels - 1)))];
}

}  // namespace

cv::Mat renderDepthOverlay(const cv::Mat& gray, std::span<const cv::KeyPoint> keypoints, std::span<const float> depth,
                           const DepthOverlayParams& params) {
  assert(!gray.empty() && gray.type() == CV_8UC1 && depth.size() == keypoints.size());

  cv::Mat canvas;
  cv::cvtColor(gray, canvas, cv::COLOR_GRAY2BGR);
  const cv::Scalar noMatchColor(160, 160, 160);
  const ColorTable colors = buildDepthColorTable();

  for (std::size_t i = 0; i < keypoints.size(); ++i) {
    const cv::Point center(cvRound(keypoints[i].pt.x), cvRound(keypoints[i].pt.y));
    if (depth[i] > 0.0F) {
      cv::circle(canvas, center, params.radius, depthColor(colors, depth[i], params.maxDepth), cv::FILLED, cv::LINE_AA);
    } else {
      cv::circle(canvas, center, std::max(1, params.radius - 1), noMatchColor, 1, cv::LINE_AA);
    }
  }
  return canvas;
}

std::expected<void, IoError> writeDepthOverlay(const std::filesystem::path& path, const cv::Mat& gray,
                                               std::span<const cv::KeyPoint> keypoints, std::span<const float> depth,
                                               const DepthOverlayParams& params) {
  if (gray.empty() || gray.type() != CV_8UC1) {
    return std::unexpected(
        IoError{.code = IoErrc::Invalid, .message = "depth overlay: the image must be a non-empty CV_8UC1 image"});
  }
  if (depth.size() != keypoints.size()) {
    return std::unexpected(IoError{
        .code = IoErrc::Invalid,
        .message = std::format("depth overlay: {} keypoints but {} depth values", keypoints.size(), depth.size())});
  }
  bool written = false;
  try {
    written = cv::imwrite(path.string(), renderDepthOverlay(gray, keypoints, depth, params));
  } catch (const cv::Exception&) {  // OpenCV throws for an unknown file extension
    written = false;
  }
  if (!written) {
    return std::unexpected(
        IoError{.code = IoErrc::OpenFailed, .message = std::format("cannot write {}", path.string())});
  }
  return {};
}

}  // namespace orb

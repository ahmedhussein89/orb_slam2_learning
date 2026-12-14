#include "io/stereo_rectifier.hpp"

#include <opencv2/calib3d.hpp>
#include <opencv2/imgproc.hpp>

#include <Eigen/Core>
#include <cstddef>
#include <format>
#include <utility>

namespace orb {
namespace {

cv::Mat toCvMatrix(const Eigen::Matrix3d& m) {
  cv::Mat out(3, 3, CV_64F);
  for (int r = 0; r < 3; ++r) {
    for (int c = 0; c < 3; ++c) {
      out.at<double>(r, c) = m(r, c);
    }
  }
  return out;
}

/// Tables of one camera. For every pixel (u, v) of the rectified image they store where to sample in the raw image:
/// initUndistortRectifyMap inverts the chain raw -> undistort (K, D) -> rotate (R) -> project with the shared
/// rectified camera (left 3 x 3 of P).
std::expected<std::pair<cv::Mat, cv::Mat>, IoError> buildMaps(const RectificationConfig& cam, cv::Size size,
                                                              const char* name) {
  if (cam.D.size() != 4U && cam.D.size() != 5U) {
    return std::unexpected(
        IoError{.code = IoErrc::Invalid,
                .message = std::format("{} camera: distortion needs 4 or 5 coefficients, got {}", name, cam.D.size())});
  }
  const cv::Mat distortion(cam.D, true);  // k1, k2, p1, p2[, k3] as an N x 1 column
  const Eigen::Matrix3d newK = cam.P.leftCols<3>();
  cv::Mat mapX;
  cv::Mat mapY;
  cv::initUndistortRectifyMap(toCvMatrix(cam.K), distortion, toCvMatrix(cam.R), toCvMatrix(newK), size, CV_32F, mapX,
                              mapY);
  return std::pair{std::move(mapX), std::move(mapY)};
}

}  // namespace

std::expected<StereoRectifier, IoError> StereoRectifier::create(const RectificationConfig& left,
                                                                const RectificationConfig& right, cv::Size size) {
  if (size.width <= 0 || size.height <= 0) {
    return std::unexpected(
        IoError{.code = IoErrc::Invalid,
                .message = std::format("rectifier: image size {}x{} is not positive", size.width, size.height)});
  }
  auto leftMaps = buildMaps(left, size, "left");
  if (!leftMaps) {
    return std::unexpected(std::move(leftMaps.error()));
  }
  auto rightMaps = buildMaps(right, size, "right");
  if (!rightMaps) {
    return std::unexpected(std::move(rightMaps.error()));
  }
  return StereoRectifier(size, Maps{.x = std::move(leftMaps->first), .y = std::move(leftMaps->second)},
                         Maps{.x = std::move(rightMaps->first), .y = std::move(rightMaps->second)});
}

std::expected<StereoImages, IoError> StereoRectifier::rectify(const StereoImages& raw) const {
  if (raw.left.empty() || raw.right.empty()) {
    return std::unexpected(IoError{.code = IoErrc::Invalid, .message = "rectifier: empty input image"});
  }
  if (raw.left.size() != imageSize || raw.right.size() != imageSize) {
    return std::unexpected(IoError{
        .code = IoErrc::Invalid,
        .message = std::format("rectifier: input is left {}x{}, right {}x{}, tables are for {}x{}", raw.left.cols,
                               raw.left.rows, raw.right.cols, raw.right.rows, imageSize.width, imageSize.height)});
  }
  StereoImages out;
  // Each output pixel samples the raw image at (x, y) of the table, with bilinear interpolation.
  cv::remap(raw.left, out.left, left.x, left.y, cv::INTER_LINEAR);
  cv::remap(raw.right, out.right, right.x, right.y, cv::INTER_LINEAR);
  return out;
}

}  // namespace orb

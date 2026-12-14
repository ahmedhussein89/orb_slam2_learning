#pragma once

#include "core/config.hpp"
#include "io/euroc_loader.hpp"
#include "io/io_error.hpp"

#include <opencv2/core.hpp>

#include <expected>
#include <utility>

namespace orb {

/// Rectifies stereo pairs. The remap tables of both cameras are built once in `create` with
/// `cv::initUndistortRectifyMap`; `rectify` then only runs `cv::remap` (bilinear) per frame. Rectified images have the
/// size given to `create`, the shared rectified camera is the left 3 x 3 block of each `RectificationConfig::P`.
/// Plain value type: copying it copies the tables, and `rectify` is const and thread-safe.
class StereoRectifier final {
 public:
  /// Builds the tables for images of `size` (the raw images and the rectified images have the same size).
  /// Fails with IoErrc::Invalid when `size` is not positive or a distortion vector does not hold 4 or 5 values.
  [[nodiscard]] static std::expected<StereoRectifier, IoError> create(const RectificationConfig& left,
                                                                      const RectificationConfig& right, cv::Size size);

  /// Rectifies one pair of raw images. Fails with IoErrc::Invalid when an image is empty or not of the size given to
  /// `create`. The output images have the type of the input images.
  [[nodiscard]] std::expected<StereoImages, IoError> rectify(const StereoImages& raw) const;

  [[nodiscard]] cv::Size size() const { return imageSize; }

 private:
  /// Where to sample the raw image for every pixel of the rectified one (CV_32F, one table per axis).
  struct Maps final {
    cv::Mat x;
    cv::Mat y;
  };

  StereoRectifier(cv::Size size, Maps leftMaps, Maps rightMaps)
      : imageSize(size), left(std::move(leftMaps)), right(std::move(rightMaps)) {}

  cv::Size imageSize;
  Maps left;
  Maps right;
};

}  // namespace orb

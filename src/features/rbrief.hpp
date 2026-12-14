#pragma once

#include <opencv2/core.hpp>

#include <vector>

namespace orb {

/// Image margin [px] a keypoint needs so that its rotated descriptor pattern stays inside the image. The pattern lies
/// in a 31 x 31 patch (offsets within about +-13 px), and rotating it can move a sample by up to 13 * sqrt(2) = 18.4
/// px, so 19 px is enough. It matches the FAST border margin.
inline constexpr int kDescriptorBorder = 19;

/// Smooths a pyramid level with a 7 x 7 Gaussian (sigma 2). rBRIEF compares single pixels, so it is very sensitive to
/// noise; blurring first makes the bits stable. Orientation must be computed on the sharp image, before this blur.
[[nodiscard]] cv::Mat blurForDescriptors(const cv::Mat& level);

/// Computes the 256-bit rBRIEF descriptor of every keypoint. `blurredLevel` is the (blurred) pyramid level the
/// keypoints belong to, and the keypoint coordinates are in that level's pixels. Each test of the learned pattern is
/// rotated by the keypoint's `angle` (degrees) before sampling, which makes the descriptor rotation invariant.
/// Bit i is 1 if the pixel at the first point of test i is darker than the pixel at the second point.
/// Returns a CV_8UC1 matrix with one 32-byte row per keypoint (bit i is bit i % 8 of byte i / 8).
/// Preconditions: `blurredLevel` is CV_8UC1 and every keypoint is at least `kDescriptorBorder` px from the edges.
[[nodiscard]] cv::Mat computeDescriptors(const cv::Mat& blurredLevel, const std::vector<cv::KeyPoint>& keypoints);

}  // namespace orb

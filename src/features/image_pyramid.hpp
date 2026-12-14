#pragma once

#include <opencv2/core.hpp>

#include <vector>

namespace orb {

/// Builds a scale pyramid of a grayscale image. Level 0 is the input itself: it shares the pixel buffer (no copy), so
/// the caller must keep `image` alive and unmodified while the pyramid is in use. Level k is `scaleFactor^k` times
/// smaller than level 0 in each dimension, and is resized from level k - 1 with bilinear interpolation (as the original
/// ORB-SLAM2 does). Preconditions: `image` is CV_8UC1 and non-empty, `scaleFactor` > 1, `nLevels` >= 1.
[[nodiscard]] std::vector<cv::Mat> buildImagePyramid(const cv::Mat& image, double scaleFactor, int nLevels);

}  // namespace orb

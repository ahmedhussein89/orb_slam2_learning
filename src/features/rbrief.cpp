#include "features/rbrief.hpp"

#include "features/brief_pattern.hpp"

#include <opencv2/imgproc.hpp>

#include <cassert>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <numbers>

namespace orb {

cv::Mat blurForDescriptors(const cv::Mat& level) {
  assert(!level.empty() && level.type() == CV_8UC1);
  cv::Mat blurred;
  cv::GaussianBlur(level, blurred, cv::Size(7, 7), /*sigmaX=*/2.0, /*sigmaY=*/2.0, cv::BORDER_REFLECT_101);
  return blurred;
}

cv::Mat computeDescriptors(const cv::Mat& blurredLevel, const std::vector<cv::KeyPoint>& keypoints) {
  assert(!blurredLevel.empty() && blurredLevel.type() == CV_8UC1);

  cv::Mat descriptors(static_cast<int>(keypoints.size()), kDescriptorBytes, CV_8UC1);

  for (std::size_t k = 0; k < keypoints.size(); ++k) {
    const cv::KeyPoint& kp = keypoints[k];
    const int cx = cvRound(kp.pt.x);
    const int cy = cvRound(kp.pt.y);
    assert(cx >= kDescriptorBorder && cy >= kDescriptorBorder);
    assert(cx < blurredLevel.cols - kDescriptorBorder && cy < blurredLevel.rows - kDescriptorBorder);

    // Rotation by the keypoint angle. The angle is the direction of the intensity centroid in image coordinates (y
    // down), so rotating the pattern with the standard rotation matrix turns it with the patch.
    const float radians = kp.angle * static_cast<float>(std::numbers::pi / 180.0);
    const float cosA = std::cos(radians);
    const float sinA = std::sin(radians);

    // Reads the pixel at pattern offset (px, py) after rotation, relative to the keypoint.
    const auto sample = [&](int px, int py) -> std::uint8_t {
      const int x = cx + cvRound(static_cast<float>(px) * cosA - static_cast<float>(py) * sinA);
      const int y = cy + cvRound(static_cast<float>(px) * sinA + static_cast<float>(py) * cosA);
      return blurredLevel.at<std::uint8_t>(y, x);
    };

    auto* out = descriptors.ptr<std::uint8_t>(static_cast<int>(k));
    for (int byte = 0; byte < kDescriptorBytes; ++byte) {
      unsigned bits = 0;
      for (int bit = 0; bit < 8; ++bit) {
        const std::size_t t = (static_cast<std::size_t>(byte) * 8U + static_cast<std::size_t>(bit)) * 4U;
        const bool darker =
            sample(kBitPattern31[t], kBitPattern31[t + 1]) < sample(kBitPattern31[t + 2], kBitPattern31[t + 3]);
        bits |= static_cast<unsigned>(darker) << bit;
      }
      out[byte] = static_cast<std::uint8_t>(bits);
    }
  }
  return descriptors;
}

}  // namespace orb

#include "features/orientation.hpp"

#include <cassert>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <numbers>

namespace orb {

std::array<int, kHalfPatchSize + 1> circularPatchUmax() {
  std::array<int, kHalfPatchSize + 1> umax{};
  const int halfPatchSq = kHalfPatchSize * kHalfPatchSize;

  // Rows near the diagonal (v in [vmin, kHalfPatchSize]) are taken from the columns, so that the table is symmetric.
  const int vmax = static_cast<int>(std::floor(kHalfPatchSize * std::numbers::sqrt2 / 2.0 + 1.0));
  const int vmin = static_cast<int>(std::ceil(kHalfPatchSize * std::numbers::sqrt2 / 2.0));
  for (int v = 0; v <= vmax; ++v) {
    umax[static_cast<std::size_t>(v)] =
        static_cast<int>(std::lround(std::sqrt(static_cast<double>(halfPatchSq - v * v))));
  }
  int v0 = 0;
  for (int v = kHalfPatchSize; v >= vmin; --v) {
    while (umax[static_cast<std::size_t>(v0)] == umax[static_cast<std::size_t>(v0) + 1U]) {
      ++v0;
    }
    umax[static_cast<std::size_t>(v)] = v0;
    ++v0;
  }
  return umax;
}

float intensityCentroidAngle(const cv::Mat& image, cv::Point2f pt) {
  assert(!image.empty() && image.type() == CV_8UC1);

  static const std::array<int, kHalfPatchSize + 1> umax = circularPatchUmax();

  const int cx = cvRound(pt.x);
  const int cy = cvRound(pt.y);
  assert(cx - kHalfPatchSize >= 0 && cy - kHalfPatchSize >= 0);
  assert(cx + kHalfPatchSize < image.cols && cy + kHalfPatchSize < image.rows);

  // Integer moments: at most 255 * 31 * 31 * 15 per sum, which fits easily.
  long m10 = 0;
  long m01 = 0;
  for (int v = -kHalfPatchSize; v <= kHalfPatchSize; ++v) {
    const int extent = umax[static_cast<std::size_t>(std::abs(v))];
    const auto* row = image.ptr<std::uint8_t>(cy + v);
    for (int u = -extent; u <= extent; ++u) {
      const long intensity = row[cx + u];
      m10 += u * intensity;
      m01 += v * intensity;
    }
  }

  double degrees = std::atan2(static_cast<double>(m01), static_cast<double>(m10)) * 180.0 / std::numbers::pi;
  if (degrees < 0.0) {
    degrees += 360.0;
  }
  return static_cast<float>(degrees);
}

void assignOrientations(const cv::Mat& image, std::vector<cv::KeyPoint>& keypoints) {
  for (cv::KeyPoint& kp : keypoints) {
    kp.angle = intensityCentroidAngle(image, kp.pt);
  }
}

}  // namespace orb

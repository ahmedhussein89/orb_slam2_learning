#pragma once

#include <opencv2/core.hpp>
#include <opencv2/imgproc.hpp>

#include <cstdint>

namespace orbtest {

/// A procedural, richly textured CV_8UC1 image for feature tests: random bright and dark discs and rectangles at many
/// sizes on a mid-grey background, slightly blurred, plus Gaussian noise. Fully determined by `seed`.
inline cv::Mat texturedImage(int rows, int cols, std::uint64_t seed) {
  cv::RNG rng(seed);
  cv::Mat image(rows, cols, CV_8UC1, cv::Scalar(128));

  const int nShapes = rows * cols / 150;
  for (int i = 0; i < nShapes; ++i) {
    const cv::Scalar gray(rng.uniform(0, 256));
    const cv::Point center(rng.uniform(0, cols), rng.uniform(0, rows));
    if (rng.uniform(0, 2) == 0) {
      cv::circle(image, center, rng.uniform(2, 14), gray, cv::FILLED);
    } else {
      const cv::Size half(rng.uniform(2, 14), rng.uniform(2, 14));
      cv::rectangle(image, center - cv::Point(half), center + cv::Point(half), gray, cv::FILLED);
    }
  }

  cv::GaussianBlur(image, image, cv::Size(3, 3), 1.0);

  cv::Mat noise(rows, cols, CV_8SC1);
  rng.fill(noise, cv::RNG::NORMAL, 0.0, 3.0);
  cv::Mat noise16;
  noise.convertTo(noise16, CV_16SC1);
  cv::Mat image16;
  image.convertTo(image16, CV_16SC1);
  image16 += noise16;
  image16.convertTo(image, CV_8UC1);  // saturates to 0..255
  return image;
}

/// `texturedImage` smoothed like a real camera image (the procedural image has pixel noise of sigma 3 that is far above
/// real sensor noise and would dominate 11 x 11 SAD windows). Used by the stereo tests.
inline cv::Mat smoothScene(int rows, int cols, std::uint64_t seed) {
  cv::Mat image = texturedImage(rows, cols, seed);
  cv::GaussianBlur(image, image, cv::Size(0, 0), 1.5);
  return image;
}

/// Right image of a fronto-parallel scene with constant disparity: every point moves `disparity` px to the left.
/// Bilinear interpolation makes fractional shifts possible; an integer shift is an exact copy.
inline cv::Mat shiftedRight(const cv::Mat& left, double disparity) {
  cv::Mat right;
  const cv::Matx23d shift(1.0, 0.0, -disparity, 0.0, 1.0, 0.0);
  cv::warpAffine(left, right, shift, left.size(), cv::INTER_LINEAR, cv::BORDER_REPLICATE);
  return right;
}

/// The window [xOffset, xOffset + cols) of a wider image: dst(x, y) = wide(x + xOffset, y), bilinear for a fractional
/// offset. Models a camera that moved sideways by xOffset pixels over a fronto-parallel textured plane (the scene
/// content shifts by -xOffset px in the image). `wide` must be wider than `cols + xOffset` (no border is read).
inline cv::Mat sidewaysView(const cv::Mat& wide, int cols, double xOffset) {
  cv::Mat view;
  const cv::Matx23d shift(1.0, 0.0, xOffset, 0.0, 1.0, 0.0);
  cv::warpAffine(wide, view, shift, cv::Size(cols, wide.rows), cv::INTER_LINEAR | cv::WARP_INVERSE_MAP,
                 cv::BORDER_REPLICATE);
  return view;
}

}  // namespace orbtest

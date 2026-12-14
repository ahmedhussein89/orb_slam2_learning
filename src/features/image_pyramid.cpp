#include "features/image_pyramid.hpp"

#include <opencv2/imgproc.hpp>

#include <cassert>
#include <cmath>
#include <cstddef>
#include <utility>

namespace orb {

std::vector<cv::Mat> buildImagePyramid(const cv::Mat& image, double scaleFactor, int nLevels) {
  assert(!image.empty() && image.type() == CV_8UC1);
  assert(scaleFactor > 1.0);
  assert(nLevels >= 1);

  std::vector<cv::Mat> pyramid;
  pyramid.reserve(static_cast<std::size_t>(nLevels));
  pyramid.push_back(image);  // shallow header: level 0 shares the input pixels

  double invScale = 1.0;
  for (int level = 1; level < nLevels; ++level) {
    invScale /= scaleFactor;
    const cv::Size size(cvRound(static_cast<double>(image.cols) * invScale),
                        cvRound(static_cast<double>(image.rows) * invScale));
    cv::Mat resized;
    cv::resize(pyramid.back(), resized, size, 0.0, 0.0, cv::INTER_LINEAR);
    pyramid.push_back(std::move(resized));
  }
  return pyramid;
}

}  // namespace orb

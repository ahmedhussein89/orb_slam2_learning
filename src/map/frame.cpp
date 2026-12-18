#include "map/frame.hpp"

#include <cassert>
#include <cstddef>
#include <iterator>
#include <utility>

namespace orb {

std::vector<std::uint32_t> featuresInArea(const Frame& frame, float xPx, float yPx, float radius, int minLevel,
                                          int maxLevel) {
  return featuresInArea(frame.grid, frame.keypoints, xPx, yPx, radius, minLevel, maxLevel);
}

std::optional<Eigen::Vector3d> unprojectKeypoint(const Frame& frame, std::size_t index) {
  assert(index < frame.keypoints.size());
  const float depthZ = *std::next(frame.depth.cbegin(), static_cast<std::ptrdiff_t>(index));
  if (depthZ <= 0.0F) {
    return std::nullopt;
  }
  const cv::Point2f& point = std::next(frame.keypoints.cbegin(), static_cast<std::ptrdiff_t>(index))->pt;
  return frame.camera.unproject(static_cast<double>(point.x), static_cast<double>(point.y),
                                static_cast<double>(depthZ));
}

Frame buildFrame(const cv::Mat& left, const cv::Mat& right, std::int64_t timestampNs, const StereoCamera& camera,
                 const OrbExtractor& extractor, const FrameParams& params) {
  assert(left.size() == right.size() && left.type() == CV_8UC1 && right.type() == CV_8UC1);

  Frame frame;
  frame.timestampNs = timestampNs;
  frame.camera = camera;
  frame.thDepth = params.thDepthFactor * camera.baseline();
  frame.scaleFactors = extractor.scaleFactors();

  // One pyramid per image: used for the extraction and again for the SAD windows of the stereo matching.
  const std::vector<cv::Mat> leftPyramid = extractor.buildPyramid(left);
  const std::vector<cv::Mat> rightPyramid = extractor.buildPyramid(right);
  extractor.extract(leftPyramid, frame.keypoints, frame.descriptors);
  extractor.extract(rightPyramid, frame.keypointsRight, frame.descriptorsRight);

  // clang-format off
  StereoMatches matches = computeStereoMatches(
       {.keypoints = frame.keypoints,      .descriptors = frame.descriptors,      .pyramid = leftPyramid},
      {.keypoints = frame.keypointsRight, .descriptors = frame.descriptorsRight, .pyramid = rightPyramid},
      frame.scaleFactors, camera, params.stereo);
  frame.uRight = std::move(matches.uRight);
  frame.depth  = std::move(matches.depth);
  // clang-format on

  frame.grid = buildKeypointGrid(
      frame.keypoints,
      {.minX = 0.0F, .maxX = static_cast<float>(left.cols), .minY = 0.0F, .maxY = static_cast<float>(left.rows)});
  return frame;
}

}  // namespace orb

#include "map/keyframe.hpp"

#include "map/frame.hpp"

namespace orb {

KeyFrame makeKeyFrame(const Frame& frame, const Sophus::SE3d& tcw) {
  KeyFrame keyFrame;
  keyFrame.timestampNs = frame.timestampNs;
  keyFrame.tcw = tcw;
  keyFrame.camera = frame.camera;
  keyFrame.thDepth = frame.thDepth;
  keyFrame.scaleFactors = frame.scaleFactors;
  keyFrame.keypoints = frame.keypoints;
  // The frame's descriptor buffer is shared (cv::Mat); the keyframe owns its own copy.
  keyFrame.descriptors = frame.descriptors.clone();
  keyFrame.uRight = frame.uRight;
  keyFrame.depth = frame.depth;
  return keyFrame;
}

}  // namespace orb

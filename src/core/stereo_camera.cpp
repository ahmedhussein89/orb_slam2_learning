#include "core/stereo_camera.hpp"

namespace orb {

Eigen::Vector2d StereoCamera::project(const Eigen::Vector3d& pCam) const noexcept {
  const double invZ = 1.0 / pCam.z();
  return {(fx * pCam.x() * invZ) + cx, (fy * pCam.y() * invZ) + cy};
}

Eigen::Vector3d StereoCamera::projectStereo(const Eigen::Vector3d& pCam) const noexcept {
  const Eigen::Vector2d left = project(pCam);
  const double uRight = left.x() - (bf / pCam.z());
  return {left.x(), left.y(), uRight};
}

Eigen::Vector3d StereoCamera::unproject(double pixelX, double pixelY, double depth) const noexcept {
  return {(pixelX - cx) * depth / fx, (pixelY - cy) * depth / fy, depth};
}

std::optional<double> StereoCamera::depth(double disparity) const noexcept {
  // Written as a positive test so that NaN is rejected too.
  if (!(disparity > 0.0)) {
    return std::nullopt;
  }
  return bf / disparity;
}

}  // namespace orb

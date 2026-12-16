#pragma once

#include <Eigen/Core>
#include <optional>

namespace orb {

/// Rectified stereo pinhole camera. Both images share the intrinsics; the right camera sits one baseline to the right.
/// Plain data: no pointers, no state beyond the numbers.
struct StereoCamera final {
  double fx = 0.0;
  double fy = 0.0;
  double cx = 0.0;
  double cy = 0.0;
  double bf = 0.0;  ///< Baseline [m] times fx [pixelX] (`bf` in ORB-SLAM2).

  /// Stereo baseline [m].
  [[nodiscard]] double baseline() const noexcept { return bf / fx; }

  /// Left pixel (u, v) of a point given in camera coordinates. The caller guarantees z > 0.
  [[nodiscard]] Eigen::Vector2d project(const Eigen::Vector3d& pCam) const noexcept;

  /// Stereo observation (uL, v, uR) of a point given in camera coordinates: uR = uL - bf / z. The caller guarantees z >
  /// 0.
  [[nodiscard]] Eigen::Vector3d projectStereo(const Eigen::Vector3d& pCam) const noexcept;

  /// Point in camera coordinates from a left pixel (pixelX, pixelY) and its depth z [m]. Inverse of project().
  [[nodiscard]] Eigen::Vector3d unproject(double pixelX, double pixelY, double depth) const noexcept;

  /// Depth [m] from disparity uL - uR [pixelX]: bf / disparity. Empty when disparity <= 0 (no valid stereo match).
  [[nodiscard]] std::optional<double> depth(double disparity) const noexcept;
};

}  // namespace orb

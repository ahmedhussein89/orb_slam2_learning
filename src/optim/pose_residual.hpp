// Reprojection residual and analytic Jacobian used by the pose optimizer. Kept in a separate header so the tests can
// compare the Jacobian against numeric differentiation. Not part of the public optim API.
#pragma once

#include "optim/pose_optimizer.hpp"

#include <sophus/se3.hpp>

#include <Eigen/Core>

namespace orb::optim::detail {

struct Linearization final {
  bool valid = false;  ///< False when the point is behind the camera (z <= 0).
  int dof = 0;         ///< 2 (mono) or 3 (stereo).
  /// r = measurement - prediction, rows [du, dv, duRight]; the third row is unused (0) for mono.
  Eigen::Vector3d residual = Eigen::Vector3d::Zero();
  /// d r / d delta for the left perturbation Tcw' = exp(delta) * Tcw, delta = (rho, phi) = (translation, rotation) in
  /// Sophus' tangent ordering. Rows beyond `dof` are 0.
  Eigen::Matrix<double, 3, 6> jacobian = Eigen::Matrix<double, 3, 6>::Zero();
};

/// Residual and Jacobian of one observation at pose `tcw`.
///
/// Camera-frame point  Pc = R * Pw + t = (x, y, z).
/// Projection          u = fx*x/z + cx,  v = fy*y/z + cy,  uR = u - bf/z.
/// Perturbation        Pc' = exp(delta) * Pc ~ Pc + rho + phi x Pc  =>  dPc/ddelta = [ I | -[Pc]x ].
/// Chain rule          dr/ddelta = -(dh/dPc) * (dPc/ddelta)   (r = meas - h(Pc), hence the minus).
inline Linearization linearize(const Sophus::SE3d& tcw, const PoseObservation& obs, const PinholeStereo& cam) {
  Linearization lin;
  const Eigen::Vector3d pc = tcw * obs.pointW;
  if (pc.z() <= 0.0) return lin;
  lin.valid = true;
  const bool stereo = obs.uRight >= 0.0;
  lin.dof = stereo ? 3 : 2;

  const double x = pc.x();
  const double y = pc.y();
  const double z = pc.z();
  const double invZ = 1.0 / z;
  const double invZ2 = invZ * invZ;
  const double u = cam.fx * x * invZ + cam.cx;
  const double v = cam.fy * y * invZ + cam.cy;

  // dh/dPc (rows: u, v, uR).
  Eigen::Matrix<double, 3, 3> dh = Eigen::Matrix<double, 3, 3>::Zero();
  dh << cam.fx * invZ, 0.0, -cam.fx * x * invZ2,  //
      0.0, cam.fy * invZ, -cam.fy * y * invZ2,    //
      cam.fx * invZ, 0.0, -cam.fx * x * invZ2 + cam.bf * invZ2;

  // dPc/ddelta = [ I | -[Pc]x ].
  Eigen::Matrix<double, 3, 6> dPc;
  dPc.leftCols<3>().setIdentity();
  dPc.rightCols<3>() << 0.0, z, -y,  //
      -z, 0.0, x,                    //
      y, -x, 0.0;

  lin.residual << obs.uv.x() - u, obs.uv.y() - v, stereo ? obs.uRight - (u - cam.bf * invZ) : 0.0;
  lin.jacobian = -dh * dPc;
  if (!stereo) lin.jacobian.row(2).setZero();
  return lin;
}

}  // namespace orb::optim::detail

#pragma once

#include <sophus/se3.hpp>

namespace orb {

/// @file
/// Constant-velocity motion model. The "velocity" is the camera motion between the last two frames expressed as a
/// transform between camera frames: V = Tcw(k) * Twc(k-1). Applying it once more to the newest pose predicts the next
/// one: Tcw(k+1) ~ V * Tcw(k). Pure math, no state.

/// Velocity from two consecutive poses.
/// @param tcwNewer Pose of frame k (world -> camera).
/// @param tcwOlder Pose of frame k-1 (world -> camera).
/// @return Camera k-1 -> camera k transform V.
[[nodiscard]] inline Sophus::SE3d computeVelocity(const Sophus::SE3d& tcwNewer, const Sophus::SE3d& tcwOlder) {
  return tcwNewer * tcwOlder.inverse();
}

/// Predicted pose of the next frame from the newest pose and the velocity.
/// @param velocity Result of `computeVelocity`.
/// @param tcwLast Newest pose (world -> camera).
/// @return Predicted pose of the next frame (world -> camera).
[[nodiscard]] inline Sophus::SE3d predictPose(const Sophus::SE3d& velocity, const Sophus::SE3d& tcwLast) {
  return velocity * tcwLast;
}

}  // namespace orb

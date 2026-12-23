// Ceres parameter block of an SE3 pose: unit quaternion (Eigen order x, y, z, w) followed by the translation. Shared by
// the Ceres based optimizers (local BA, essential graph). Not part of the public optim API.
#pragma once

#include <sophus/se3.hpp>

#include <Eigen/Core>
#include <Eigen/Geometry>
#include <array>
#include <iterator>

namespace orb::optim::detail {

inline constexpr int kPoseSize = 7;
inline constexpr int kQuatSize = 4;
using PoseBlock = std::array<double, kPoseSize>;

inline PoseBlock toBlock(const Sophus::SE3d& pose) {
  PoseBlock block{};
  Eigen::Map<Eigen::Quaterniond>(block.data()).coeffs() = pose.unit_quaternion().coeffs();
  Eigen::Map<Eigen::Vector3d>(std::next(block.data(), kQuatSize)) = pose.translation();
  return block;
}

inline Sophus::SE3d fromBlock(const PoseBlock& block) {
  Eigen::Quaterniond rotation;
  rotation.coeffs() = Eigen::Map<const Eigen::Vector4d>(block.data());
  rotation.normalize();
  return {rotation, Eigen::Map<const Eigen::Vector3d>(std::next(block.data(), kQuatSize))};
}

}  // namespace orb::optim::detail

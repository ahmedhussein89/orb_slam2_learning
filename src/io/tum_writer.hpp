#pragma once

#include "io/io_error.hpp"

#include <sophus/se3.hpp>

#include <cstdint>
#include <expected>
#include <filesystem>
#include <span>
#include <string>

namespace orb {

/// One trajectory sample: EuRoC timestamp (nanoseconds) and a pose. The pose is written as given, so pass the
/// camera-to-world transform T_wc (position = camera center in the world frame) if that is what evo should read.
struct TimedPose final {
  std::int64_t timestamp_ns = 0;
  Sophus::SE3d pose = Sophus::SE3d(Sophus::SO3d(), Eigen::Vector3d::Zero());
};

/// Nanoseconds to seconds as exact decimal text with 9 decimals, e.g. 1403636579763555584 -> "1403636579.763555584".
/// Integer arithmetic only: a double cannot hold 19 digits.
[[nodiscard]] std::string format_timestamp_seconds(std::int64_t timestamp_ns);

/// One TUM line, without newline: "timestamp tx ty tz qx qy qz qw" (timestamp in seconds, quaternion x y z w, unit
/// norm, all values with 9 decimals).
[[nodiscard]] std::string format_tum_line(std::int64_t timestamp_ns, const Sophus::SE3d& pose);

/// Writes the trajectory in TUM format, one line per pose, in the given order. Overwrites an existing file.
[[nodiscard]] std::expected<void, IoError> write_tum_trajectory(const std::filesystem::path& path,
                                                                std::span<const TimedPose> trajectory);

}  // namespace orb

#include "io/tum_writer.hpp"

#include <Eigen/Geometry>
#include <format>
#include <fstream>
#include <utility>

namespace orb {

std::string format_timestamp_seconds(std::int64_t timestamp_ns) {
  constexpr std::uint64_t kNsPerSecond = 1'000'000'000;
  const bool negative = timestamp_ns < 0;
  const std::uint64_t magnitude =
      negative ? std::uint64_t{0} - static_cast<std::uint64_t>(timestamp_ns) : static_cast<std::uint64_t>(timestamp_ns);
  return std::format("{}{}.{:09}", negative ? "-" : "", magnitude / kNsPerSecond, magnitude % kNsPerSecond);
}

std::string format_tum_line(std::int64_t timestamp_ns, const Sophus::SE3d& pose) {
  const Eigen::Vector3d t = pose.translation();
  const Eigen::Quaterniond q = pose.unit_quaternion();
  return std::format("{} {:.9f} {:.9f} {:.9f} {:.9f} {:.9f} {:.9f} {:.9f}", format_timestamp_seconds(timestamp_ns),
                     t.x(), t.y(), t.z(), q.x(), q.y(), q.z(), q.w());
}

std::expected<void, IoError> write_tum_trajectory(const std::filesystem::path& path,
                                                  std::span<const TimedPose> trajectory) {
  std::ofstream out(path, std::ios::out | std::ios::trunc);
  if (!out.is_open()) {
    return std::unexpected(
        IoError{.code = IoErrc::OpenFailed, .message = std::format("cannot open '{}' for writing", path.string())});
  }
  for (const TimedPose& sample : trajectory) {
    out << format_tum_line(sample.timestamp_ns, sample.pose) << '\n';
  }
  out.flush();
  if (!out) {
    return std::unexpected(
        IoError{.code = IoErrc::OpenFailed, .message = std::format("write error on '{}'", path.string())});
  }
  return {};
}

}  // namespace orb

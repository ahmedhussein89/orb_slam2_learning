#pragma once

#include "io/io_error.hpp"
#include "io/tum_writer.hpp"

#include <sophus/se3.hpp>

#include <cstddef>
#include <cstdint>
#include <expected>
#include <filesystem>
#include <optional>
#include <span>
#include <string_view>
#include <vector>

namespace orb {

/// One EuRoC ground-truth sample: timestamp (nanoseconds) and the IMU body pose in the Vicon/Leica world, T_W_B.
struct GroundTruthSample final {
  std::int64_t timestampNs = 0;
  Sophus::SE3d T_W_B = Sophus::SE3d(Sophus::SO3d(), Eigen::Vector3d::Zero());
};

/// Parses the text of `state_groundtruth_estimate0/data.csv`: '#' header and blank lines are skipped; columns are
/// timestamp[ns], p_RS_R_{x,y,z}, q_RS_{w,x,y,z}, then velocities and biases (ignored). The quaternion is normalized.
/// A data line with fewer than 8 fields, a non-numeric field, a zero or non-finite quaternion, or a timestamp that is
/// not strictly greater than the previous one gives IoErrc::Malformed (with the line number); computeAte relies on the
/// result being sorted. Stricter than tools/eval/ate.py (needs the 8 numeric fields, no leading '+'); fine for EuRoC.
[[nodiscard]] std::expected<std::vector<GroundTruthSample>, IoError> parseEurocGroundTruth(std::string_view text);

/// Reads and parses the CSV file. IoErrc::NotFound if it does not exist, IoErrc::OpenFailed if it cannot be read.
[[nodiscard]] std::expected<std::vector<GroundTruthSample>, IoError> loadEurocGroundTruth(
    const std::filesystem::path& path);

/// Camera pose in the world to body pose in the world: T_W_B = T_W_C * T_BS^-1 (T_BS maps camera to body).
[[nodiscard]] Sophus::SE3d camToBodyPose(const Sophus::SE3d& T_W_C, const Sophus::SE3d& T_BS);

/// Position-error statistics [m] after a rigid SE3 alignment (no scale) of the estimate onto the ground truth.
struct AteResult final {
  std::size_t matched = 0;  ///< Number of estimate poses that found a ground-truth sample.
  double rmse = 0.0;
  double mean = 0.0;
  double median = 0.0;
  double max = 0.0;
};

/// Default association window, the same as tools/eval/ate.py (--max-dt 0.02 s).
inline constexpr std::int64_t kDefaultAteMaxDtNs = 20'000'000;

/// ATE of a cam0 trajectory (T_W_C per sample, as written by --track) against the ground truth (sorted by time),
/// the same procedure as tools/eval/ate.py: convert to the body frame with T_BS, pair every estimate with the nearest
/// ground-truth sample within `maxDtNs`, align with a rigid SE3 transform (Umeyama, scale off), report position errors.
/// Cost is O(n log m), cheap enough to call on the growing trajectory every few frames. Returns nullopt with fewer than
/// 3 associated pairs.
[[nodiscard]] std::optional<AteResult> computeAte(std::span<const TimedPose> estimateCam0,
                                                  std::span<const GroundTruthSample> groundTruth,
                                                  const Sophus::SE3d& T_BS, std::int64_t maxDtNs = kDefaultAteMaxDtNs);

}  // namespace orb

/// @file
/// Session file: one text line per frame of a --track run (timestamp, state, pose, counts), so the run can be replayed
/// without any computation (`stereo_euroc --replay`). Plain data only: the io module does not depend on tracking.
#pragma once

#include "io/io_error.hpp"
#include "io/tum_writer.hpp"

#include <sophus/se3.hpp>

#include <cstdint>
#include <expected>
#include <filesystem>
#include <span>
#include <vector>

namespace orb {

/// Tracking state of a recorded frame. Same values and order as `orb::TrackingState`.
enum class SessionState : std::uint8_t { notInitialized = 0, ok = 1, lost = 2 };

/// What the recorder keeps of one frame.
struct SessionRecord final {
  std::int64_t timestampNs = 0;
  SessionState state = SessionState::notInitialized;
  Sophus::SE3d tWc;  ///< Camera -> world pose; the last good pose when the state is not `ok`.
  std::int32_t numKeypoints = 0;
  std::int32_t numStereoMatches = 0;  ///< Left keypoints with a stereo depth.
  std::int32_t numMatches = 0;
  std::int32_t numInliers = 0;
  bool keyFrameInserted = false;
  double buildMs = 0.0;
  double trackMs = 0.0;
};

/// Writes the records, one line each, doubles in shortest round-trip form. Overwrites an existing file.
[[nodiscard]] std::expected<void, IoError> writeSession(const std::filesystem::path& path,
                                                        std::span<const SessionRecord> records);

/// Reads a session file. Malformed header or line gives `IoErrc::Malformed` naming the line.
[[nodiscard]] std::expected<std::vector<SessionRecord>, IoError> readSession(const std::filesystem::path& path);

/// The poses of the `ok` records as a trajectory (the same samples the live run wrote to the TUM file).
[[nodiscard]] std::vector<TimedPose> sessionTrajectory(std::span<const SessionRecord> records);

}  // namespace orb

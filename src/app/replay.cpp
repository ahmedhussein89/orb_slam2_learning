#include "app/replay.hpp"

#include "io/session_file.hpp"

#include <spdlog/spdlog.h>

#include <vector>

namespace orb::app {

std::expected<void, std::string> replaySession(const Options& opts, ShowSession* show) {
  const auto records = orb::readSession(opts.replayPath);
  if (!records) {
    return std::unexpected(records.error().message);
  }
  const std::vector<orb::TimedPose> trajectory = orb::sessionTrajectory(*records);
  spdlog::info("replay: {} frames, {} with a pose", records->size(), trajectory.size());
  if (const auto written = orb::write_tum_trajectory(opts.trajectoryPath, trajectory); !written) {
    return std::unexpected(written.error().message);
  }
  spdlog::info("trajectory written to {}", opts.trajectoryPath.string());
  if (show != nullptr && !records->empty()) {
    show->runReplay(*records);
  }
  return {};
}

}  // namespace orb::app

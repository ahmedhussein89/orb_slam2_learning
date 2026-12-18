#include "app/options.hpp"
#include "app/pipeline.hpp"
#include "app/replay.hpp"
#include "app/show_session.hpp"
#include "core/sensor_config.hpp"
#include "io/euroc_groundtruth.hpp"

#include <spdlog/spdlog.h>

#include <cstdlib>
#include <exception>
#include <filesystem>
#include <format>
#include <memory>
#include <string>

namespace {

using orb::app::Options;
using orb::app::Pipeline;
using orb::app::ShowSession;

/// Loads the EuRoC ground truth and T_BS of cam0 for the viewer's trajectory and ATE. Missing files are not fatal:
/// the trajectory is then drawn without ground truth and the ATE reads "n/a".
void loadGroundTruth(const std::filesystem::path& sequenceDir, ShowSession& viewer) {
  const auto groundTruth = orb::loadEurocGroundTruth(sequenceDir / "mav0" / "state_groundtruth_estimate0" / "data.csv");
  if (!groundTruth) {
    spdlog::warn("no ground truth for the viewer: {}", groundTruth.error().message);
    return;
  }
  const auto sensor = orb::load_sensor_config(sequenceDir / "mav0" / "cam0" / "sensor.yaml");
  if (!sensor) {
    spdlog::warn("no ground truth for the viewer: {}", sensor.error().message);
    return;
  }
  spdlog::info("ground truth: {} samples", groundTruth->size());
  viewer.setGroundTruth(*groundTruth, sensor->T_BS);
}

/// The last component of the sequence directory, for the window title. "data/V1_01_easy/" has an empty filename():
/// fall back to its parent_path().
[[nodiscard]] std::string sequenceName(const std::filesystem::path& sequenceDir) {
  const std::filesystem::path name =
      sequenceDir.has_filename() ? sequenceDir.filename() : sequenceDir.parent_path().filename();
  return name.string();
}

/// --show: opens the window and, with --track, hands it the ground truth. The error is the message to log.
[[nodiscard]] std::expected<std::unique_ptr<ShowSession>, std::string> openShowSession(const Options& opts) {
  auto opened = ShowSession::open(opts.layoutPath, opts.lineStep, sequenceName(opts.sequenceDir));
  if (!opened) {
    return std::unexpected(std::format("cannot open the viewer: {}", opened.error()));
  }
  std::unique_ptr<ShowSession> session = std::move(*opened);
  spdlog::info("viewer: OpenGL {}", session->glVersion());
  if (opts.track || !opts.replayPath.empty()) {
    loadGroundTruth(opts.sequenceDir, *session);
  }
  return session;
}

/// Runs the whole pipeline. Returns the process exit code.
[[nodiscard]] int run(const Options& opts) {
  if (opts.show && !ShowSession::kAvailable) {  // before any work: the build cannot honour the flag
    spdlog::error("{}", orb::app::kNoViewerMessage);
    return EXIT_FAILURE;
  }
  if (opts.verbose) {
    spdlog::set_level(spdlog::level::debug);
  }

  if (!opts.replayPath.empty()) {  // no Setup, no Pipeline: nothing is computed
    std::unique_ptr<ShowSession> replayWindow;
    if (opts.show) {
      auto opened = openShowSession(opts);
      if (!opened) {
        spdlog::error("{}", opened.error());
        return EXIT_FAILURE;
      }
      replayWindow = std::move(*opened);
    }
    if (const auto replayed = orb::app::replaySession(opts, replayWindow.get()); !replayed) {
      spdlog::error("{}", replayed.error());
      return EXIT_FAILURE;
    }
    return EXIT_SUCCESS;
  }

  const auto setup = loadSetup(opts);
  if (!setup) {
    spdlog::error("{}", setup.error());
    return EXIT_FAILURE;
  }

  std::unique_ptr<ShowSession> session;
  if (opts.show) {
    auto opened = openShowSession(opts);
    if (!opened) {
      spdlog::error("{}", opened.error());
      return EXIT_FAILURE;
    }
    session = std::move(*opened);
  }

  Pipeline pipeline(opts, *setup, session.get());
  const bool completed = session ? runShown(pipeline, *session) : runPlain(pipeline);
  if (!completed) {
    return EXIT_FAILURE;
  }

  if (const auto finished = pipeline.finish(); !finished) {
    spdlog::error("{}", finished.error());
    return EXIT_FAILURE;
  }
  return EXIT_SUCCESS;
}

}  // namespace

int main(int argc, char* argv[]) {
  try {
    const auto options = orb::app::parseOptions(std::span<char* const>(argv, static_cast<size_t>(argc)));
    if (!options) {
      return options.error();
    }
    return run(*options);
  } catch (...) {
    // Same outcome as before the catch: an uncaught exception terminates the process.
    std::terminate();
  }
}

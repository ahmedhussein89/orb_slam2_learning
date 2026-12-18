/// @file
/// `--replay`: feeds the trajectory writer and the viewer from a session file. No image is loaded and nothing is
/// extracted, tracked or optimized.
#pragma once

#include "app/options.hpp"
#include "app/show_session.hpp"

#include <expected>
#include <string>

namespace orb::app {

/// Reads `Options::replayPath`, writes the TUM trajectory to `Options::trajectoryPath` and, with a window, hands it the
/// recorded poses and runs it until the user quits. The error is the message to log.
/// @param show The window, or null.
[[nodiscard]] std::expected<void, std::string> replaySession(const Options& opts, ShowSession* show);

}  // namespace orb::app

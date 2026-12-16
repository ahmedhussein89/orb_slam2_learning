#pragma once

#include "viewer/event_log.hpp"
#include "viewer/status_model.hpp"

#include <cstddef>
#include <cstdint>
#include <optional>

namespace orb::viewer {

/// What the always-visible status bar shows. Built once per UI frame from the frame on screen.
struct StatusBarInput final {
  bool hasFrame = false;  ///< False until the first frame arrived.
  std::size_t frameIndex = 0;
  std::size_t frameCount = 0;
  std::int64_t timestampNs = 0;
  double elapsedSeconds = 0.0;           ///< Since the first frame of the sequence.
  const FrameStats* stats = nullptr;     ///< Stats of the frame on screen; null without --track.
  const StatusModel* model = nullptr;    ///< Rate and event log.
  std::optional<std::size_t> keyFrames;  ///< Only with a MapSnapshot.
  std::optional<std::size_t> mapPoints;  ///< Only with a MapSnapshot.
  std::optional<double> ateRmse;         ///< Only with ground truth and enough matched poses [m].
};

/// A thin strip under the menu bar, over the whole viewport width, reserving its height from the dock space.
/// Must be called after the main menu bar of the same frame.
void drawStatusBar(const StatusBarInput& in);

}  // namespace orb::viewer

/// @file
/// Small statistics over a `Frame` for logging.
#pragma once

#include "map/frame.hpp"

#include <algorithm>
#include <cstddef>

namespace orb::app {

/// Keypoints of `frame` with a stereo match (positive depth).
[[nodiscard]] inline std::size_t countStereoMatches(const Frame& frame) {
  return static_cast<std::size_t>(std::ranges::count_if(frame.depth, [](float depth) { return depth > 0.0F; }));
}

}  // namespace orb::app

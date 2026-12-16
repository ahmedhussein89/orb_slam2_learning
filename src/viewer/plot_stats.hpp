#pragma once

#include <algorithm>
#include <cmath>

/// Pure helpers for the stats plots (no ImGui, so they are unit tested).
namespace orb::viewer {

/// Smallest of 1, 2, 5 x 10^n that is >= `value`. 1 for values <= 0.
[[nodiscard]] inline double niceCeil(double value) {
  if (!(value > 0.0)) return 1.0;
  const double decade = std::pow(10.0, std::floor(std::log10(value)));
  for (const double factor : {1.0, 2.0, 5.0, 10.0}) {
    if (factor * decade >= value * (1.0 - 1e-12)) return factor * decade;
  }
  return 10.0 * decade;
}

/// Top of a y axis that starts at 0 and shows both the data and a threshold line with some room above them. The top
/// only jumps in steps (1-2-5), so the plot does not rescale with every frame.
[[nodiscard]] inline float plotYMax(float dataMax, float thresholdMax) {
  constexpr double kRoom = 1.1;
  const double wanted = std::max(static_cast<double>(dataMax), static_cast<double>(thresholdMax)) * kRoom;
  return static_cast<float>(niceCeil(wanted));
}

}  // namespace orb::viewer

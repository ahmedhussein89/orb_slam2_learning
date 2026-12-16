#pragma once

#include "viewer/theme.hpp"

#include <imgui.h>

/// ImGui colour conversions for `theme.hpp` (kept apart so theme.hpp stays ImGui-free).
namespace orb::viewer {

[[nodiscard]] inline ImVec4 toVec4(const theme::Rgba8& c) {
  constexpr float kScale = 1.0F / 255.0F;
  return {static_cast<float>(c[0]) * kScale, static_cast<float>(c[1]) * kScale, static_cast<float>(c[2]) * kScale,
          static_cast<float>(c[3]) * kScale};
}

[[nodiscard]] inline ImVec4 healthVec4(theme::Health h) { return toVec4(theme::healthColour(h)); }

[[nodiscard]] inline ImU32 toU32(const theme::Rgba8& c) { return ImGui::ColorConvertFloat4ToU32(toVec4(c)); }

/// Pixels per "100 % DPI" pixel (the content scale glviz set on the style, times the viewer's UI scale).
[[nodiscard]] inline float uiScale() { return ImGui::GetStyle().FontScaleDpi; }

}  // namespace orb::viewer

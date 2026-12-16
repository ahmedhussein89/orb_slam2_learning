#pragma once

#include "viewer/theme.hpp"

#include <imgui.h>

#include <cstdint>
#include <span>
#include <string>
#include <utility>

/// Small ImGui drawing helpers shared by the viewer panels: colour legends on top of an image or a 3D view, and a
/// compact button drawn with the window draw list (the 3D view covers its panel with an invisible button, so ordinary
/// ImGui widgets on top of it would never become hovered).
namespace orb::viewer {

enum class Swatch : std::uint8_t { line, dot, ring };

struct LegendEntry final {
  theme::Rgba8 colour;
  Swatch swatch = Swatch::line;
  std::string text;
};

[[nodiscard]] inline LegendEntry makeLegendEntry(const theme::Rgba8& colour, Swatch swatch, std::string text) {
  return {.colour = colour, .swatch = swatch, .text = std::move(text)};
}

enum class Corner : std::uint8_t { topLeft, topRight, bottomLeft, bottomRight };

[[nodiscard]] ImU32 toU32(const theme::Rgba8& colour);
[[nodiscard]] ImU32 toU32(const theme::Rgba8& colour, int alpha);  ///< Same colour, alpha 0..255.

/// Dim text for secondary information (hints, min / avg / max lines).
[[nodiscard]] ImU32 dimTextColour();

/// Semi-transparent dark box, so a legend stays readable on any image.
void drawLegendBackground(ImDrawList* draw, ImVec2 min, ImVec2 max);

struct Box final {
  ImVec2 min;
  ImVec2 max;
};

/// One entry (swatch, then text) with its top-left at `pos`; `legendEntryWidth` is its width. Rows are
/// `ImGui::GetTextLineHeight()` high.
[[nodiscard]] float legendEntryWidth(const LegendEntry& entry, float dpi);
void drawLegendEntry(ImDrawList* draw, ImVec2 pos, const LegendEntry& entry, float dpi);

/// Size of the box `drawLegend` would draw.
[[nodiscard]] ImVec2 legendSize(std::span<const LegendEntry> entries, bool horizontal, float dpi);

/// Draws the entries in a box whose `corner` sits at `anchor` (screen pixels): one per row, or all in one row. Returns
/// the box.
Box drawLegend(ImDrawList* draw, ImVec2 anchor, Corner corner, std::span<const LegendEntry> entries, bool horizontal,
               float dpi);

/// Size of the button `drawButton` draws for `label`.
[[nodiscard]] ImVec2 buttonSize(const char* label, float dpi);

/// A text button with its top-left at `topLeft` (see `buttonSize`). `active` highlights it (a toggle that is on),
/// `hovered` lightens it. Only draws: the caller does the hit test (see viewer.cpp), because the click must be handled
/// before the scene is rendered.
void drawButton(ImDrawList* draw, ImVec2 topLeft, const char* label, bool active, float dpi, bool hovered);

}  // namespace orb::viewer

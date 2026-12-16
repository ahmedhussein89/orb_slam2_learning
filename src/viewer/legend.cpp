#include "viewer/legend.hpp"

#include <algorithm>
#include <vector>

namespace orb::viewer {
namespace {

constexpr float kPadding = 6.0F;
constexpr float kSwatchWidth = 16.0F;
constexpr float kSwatchGap = 5.0F;
constexpr float kItemGap = 14.0F;
constexpr float kButtonPad = 6.0F;

float rowHeight() { return ImGui::GetTextLineHeight(); }

void drawSwatch(ImDrawList* draw, ImVec2 origin, float height, const LegendEntry& e, float dpi) {
  const ImU32 colour = toU32(e.colour);
  const float cy = origin.y + height / 2.0F;
  const float cx = origin.x + kSwatchWidth * dpi / 2.0F;
  switch (e.swatch) {
    case Swatch::line:
      draw->AddLine({origin.x, cy}, {origin.x + kSwatchWidth * dpi, cy}, colour, 2.5F * dpi);
      break;
    case Swatch::dot:
      draw->AddCircleFilled({cx, cy}, 4.0F * dpi, colour);
      break;
    case Swatch::ring:
      draw->AddCircle({cx, cy}, 4.0F * dpi, colour, 0, 1.5F * dpi);
      break;
  }
}

}  // namespace

float legendEntryWidth(const LegendEntry& e, float dpi) {
  return (kSwatchWidth + kSwatchGap) * dpi + ImGui::CalcTextSize(e.text.c_str()).x;
}

void drawLegendEntry(ImDrawList* draw, ImVec2 pos, const LegendEntry& e, float dpi) {
  drawSwatch(draw, pos, rowHeight(), e, dpi);
  draw->AddText({pos.x + (kSwatchWidth + kSwatchGap) * dpi, pos.y}, IM_COL32(235, 235, 240, 255), e.text.c_str());
}

ImVec2 legendSize(std::span<const LegendEntry> entries, bool horizontal, float dpi) {
  if (entries.empty()) return {0.0F, 0.0F};
  const float pad = kPadding * dpi;
  float width = 0.0F;
  for (const LegendEntry& e : entries) {
    const float w = legendEntryWidth(e, dpi);
    width = horizontal ? width + w : std::max(width, w);
  }
  if (horizontal) width += kItemGap * dpi * static_cast<float>(entries.size() - 1);
  const float height = horizontal ? rowHeight() : rowHeight() * static_cast<float>(entries.size());
  return {width + 2.0F * pad, height + 2.0F * pad};
}

ImU32 toU32(const theme::Rgba8& c) { return IM_COL32(c[0], c[1], c[2], c[3]); }

ImU32 toU32(const theme::Rgba8& c, int alpha) { return IM_COL32(c[0], c[1], c[2], std::clamp(alpha, 0, 255)); }

ImU32 dimTextColour() { return IM_COL32(170, 170, 180, 200); }

void drawLegendBackground(ImDrawList* draw, ImVec2 min, ImVec2 max) {
  draw->AddRectFilled(min, max, IM_COL32(15, 15, 20, 160), 3.0F);
  draw->AddRect(min, max, IM_COL32(120, 120, 130, 90), 3.0F);
}

Box drawLegend(ImDrawList* draw, ImVec2 anchor, Corner corner, std::span<const LegendEntry> entries, bool horizontal,
               float dpi) {
  if (entries.empty()) return {.min = anchor, .max = anchor};
  const float pad = kPadding * dpi;
  const ImVec2 size = legendSize(entries, horizontal, dpi);
  const bool right = corner == Corner::topRight || corner == Corner::bottomRight;
  const bool bottom = corner == Corner::bottomLeft || corner == Corner::bottomRight;
  const ImVec2 min{right ? anchor.x - size.x : anchor.x, bottom ? anchor.y - size.y : anchor.y};
  const ImVec2 max{min.x + size.x, min.y + size.y};
  drawLegendBackground(draw, min, max);

  ImVec2 cursor{min.x + pad, min.y + pad};
  for (const LegendEntry& e : entries) {
    drawLegendEntry(draw, cursor, e, dpi);
    if (horizontal) {
      cursor.x += legendEntryWidth(e, dpi) + kItemGap * dpi;
    } else {
      cursor.y += rowHeight();
    }
  }
  return {.min = min, .max = max};
}

ImVec2 buttonSize(const char* label, float dpi) {
  const ImVec2 text = ImGui::CalcTextSize(label);
  return {text.x + 2.0F * kButtonPad * dpi, text.y + 1.2F * kButtonPad * dpi};
}

void drawButton(ImDrawList* draw, ImVec2 topLeft, const char* label, bool active, float dpi, bool hovered) {
  const ImVec2 size = buttonSize(label, dpi);
  const ImVec2 max{topLeft.x + size.x, topLeft.y + size.y};
  const bool down = hovered && ImGui::IsMouseDown(ImGuiMouseButton_Left);
  ImU32 fill = IM_COL32(25, 25, 32, 190);
  if (active) fill = IM_COL32(60, 95, 150, 220);
  if (hovered) fill = active ? IM_COL32(80, 120, 180, 235) : IM_COL32(70, 70, 90, 230);
  if (down) fill = IM_COL32(90, 130, 190, 245);
  draw->AddRectFilled(topLeft, max, fill, 3.0F);
  draw->AddRect(topLeft, max, active ? IM_COL32(130, 170, 230, 200) : IM_COL32(120, 120, 130, 110), 3.0F);
  draw->AddText({topLeft.x + kButtonPad * dpi, topLeft.y + 0.6F * kButtonPad * dpi}, IM_COL32(235, 235, 240, 255),
                label);
}

}  // namespace orb::viewer

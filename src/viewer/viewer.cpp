#include "viewer/viewer.hpp"

#include "core/profiling.hpp"
#include "viewer/legend.hpp"
#include "viewer/panels.hpp"
#include "viewer/plot_stats.hpp"
#include "viewer/status_bar.hpp"
#include "viewer/status_model.hpp"
#include "viewer/theme.hpp"

#include <glviz/image_widget.hpp>
#include <glviz/scene_view.hpp>
#include <imgui.h>
#include <spdlog/spdlog.h>

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <format>
#include <memory>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <system_error>
#include <utility>
#include <vector>

namespace orb::viewer {
namespace {

glviz::Texture& upload(glviz::Texture& texture, const glviz::ImageView& view) {
  if (!texture.upload(view)) {
    spdlog::error("texture upload failed: {}x{} stride {} bytes", view.width, view.height, view.stride);
  }
  return texture;
}

constexpr float kDepthColorFactor = 2.0F;  ///< The keypoint colour scale ends at this many `thDepth`.
constexpr float kPanelWidth = 380.0F;      ///< Default size of the floating panels, in pixels at 100 % DPI scale.
constexpr float kPanelMargin = 12.0F;

/// Pixels per "100 % DPI" pixel (the content scale glviz set on the style).
float dpiScale() { return ImGui::GetStyle().FontScaleDpi; }

/// First-use position and size of a floating panel at the top right of the main viewport, `top` pixels below the
/// margin. A saved layout wins (ImGuiCond_FirstUseEver), so the panels of a fresh run do not overlap.
void placePanel(float width, float height, float top) {
  const ImGuiViewport* viewport = ImGui::GetMainViewport();
  const float dpi = dpiScale();
  const ImVec2 size{width * dpi, height * dpi};
  const float margin = kPanelMargin * dpi;
  ImGui::SetNextWindowPos(
      {viewport->WorkPos.x + viewport->WorkSize.x - size.x - margin, viewport->WorkPos.y + margin + top * dpi},
      ImGuiCond_FirstUseEver);
  ImGui::SetNextWindowSize(size, ImGuiCond_FirstUseEver);
}

constexpr std::size_t kMaxMatchLines =
    300;                             ///< More matches than this are drawn thinned out (keypoints stay complete).
constexpr int kMatchLineAlpha = 90;  ///< About 35 %.

ImU32 toColor(Rgb c, int alpha = 255) { return glviz::rgba(c.r, c.g, c.b, static_cast<std::uint8_t>(alpha)); }

/// Legend on the top-left corner of the image: depth colour bar with its limits in metres, the other colours and the
/// number of drawn matches. Dark, semi-transparent, small: the centre of the image stays free.
void drawImageLegend(ImDrawList* draw, const glviz::ImageTransform& t, const TrackingOverlay& overlay,
                     const ViewerControls& controls, std::size_t shownMatches, std::size_t totalMatches) {
  const float dpi = dpiScale();
  const float rowH = ImGui::GetTextLineHeight();
  const float pad = 6.0F * dpi;
  const bool showDepth = controls.keypoints && overlay.thDepth > 0.0F;

  std::vector<LegendEntry> entries;
  if (controls.keypoints) {
    entries.push_back(makeLegendEntry({255, 0, 0, 255}, Swatch::ring, "no stereo match"));
  }
  if (controls.mapPoints && !overlay.mapPoints.empty()) {
    entries.push_back(makeLegendEntry(theme::kProjectedPoint, Swatch::dot, "map point (projected)"));
  }
  std::string matchText;
  if (controls.matches && totalMatches > 0) {
    matchText = shownMatches < totalMatches ? std::format("showing {} of {} matches", shownMatches, totalMatches)
                                            : std::format("{} matches", totalMatches);
    entries.push_back(makeLegendEntry({200, 200, 205, 255}, Swatch::line, matchText));
  }

  const std::string titleText = "keypoint depth: close .. far";
  const std::string nearText = "0 m";
  const std::string midText = std::format("{:.1f} m", overlay.thDepth);
  const std::string farText = std::format("{:.1f}+ m", kDepthColorFactor * overlay.thDepth);
  float width = 0.0F;
  for (const LegendEntry& e : entries) width = std::max(width, legendEntryWidth(e, dpi));
  const float barLabelsWidth = ImGui::CalcTextSize(nearText.c_str()).x + ImGui::CalcTextSize(midText.c_str()).x +
                               ImGui::CalcTextSize(farText.c_str()).x + 16.0F * dpi;
  if (showDepth) width = std::max({width, ImGui::CalcTextSize(titleText.c_str()).x, barLabelsWidth, 120.0F * dpi});
  if (entries.empty() && !showDepth) return;

  const float barH = 8.0F * dpi;
  const float depthBlock = showDepth ? rowH + barH + rowH + 3.0F * dpi : 0.0F;
  const float height = depthBlock + rowH * static_cast<float>(entries.size());
  const ImVec2 min{t.originX + 8.0F * dpi, t.originY + 8.0F * dpi};
  const ImVec2 max{min.x + width + 2.0F * pad, min.y + height + 2.0F * pad};
  drawLegendBackground(draw, min, max);

  ImVec2 cursor{min.x + pad, min.y + pad};
  if (showDepth) {
    const ImU32 text = IM_COL32(235, 235, 240, 255);
    draw->AddText(cursor, text, titleText.c_str());
    const ImVec2 barMin{cursor.x, cursor.y + rowH};
    const ImVec2 barMax{cursor.x + width, barMin.y + barH};
    const Rgb nearColour = depthColor(0.001F, kDepthColorFactor * overlay.thDepth);
    const Rgb farColour = depthColor(kDepthColorFactor * overlay.thDepth, kDepthColorFactor * overlay.thDepth);
    draw->AddRectFilledMultiColor(barMin, barMax, toColor(nearColour), toColor(farColour), toColor(farColour),
                                  toColor(nearColour));
    const float midX = barMin.x + width / 2.0F;
    draw->AddLine({midX, barMin.y}, {midX, barMax.y}, IM_COL32(255, 255, 255, 220));
    const float labelY = barMax.y + 3.0F * dpi;
    draw->AddText({barMin.x, labelY}, text, nearText.c_str());
    draw->AddText({midX - ImGui::CalcTextSize(midText.c_str()).x / 2.0F, labelY}, text, midText.c_str());
    draw->AddText({barMax.x - ImGui::CalcTextSize(farText.c_str()).x, labelY}, text, farText.c_str());
    cursor.y += depthBlock;
  }
  for (const LegendEntry& e : entries) {
    drawLegendEntry(draw, cursor, e, dpi);
    cursor.y += rowH;
  }
}

/// Keypoints (by depth), left-to-right match lines and projected map points on the side-by-side rectified pair.
void drawImageOverlay(const glviz::ImageTransform& t, int pairWidth, const TrackingOverlay& overlay,
                      const ViewerControls& controls) {
  ImDrawList* draw = ImGui::GetWindowDrawList();
  const auto halfWidth = static_cast<float>(pairWidth) / 2;  // the right image starts here
  const float dpi = dpiScale();
  const float maxDepth = kDepthColorFactor * overlay.thDepth;
  const auto totalMatches = static_cast<std::size_t>(
      std::ranges::count_if(overlay.keypoints, [](const OverlayKeypoint& k) { return k.uRight >= 0.0F; }));
  std::size_t shownMatches = 0;
  if (controls.matches) {
    std::size_t index = 0;
    for (const OverlayKeypoint& k : overlay.keypoints) {
      if (k.uRight < 0.0F) continue;
      if (keepUniform(index++, totalMatches, kMaxMatchLines)) {
        draw->AddLine({t.toScreenX(k.u), t.toScreenY(k.v)}, {t.toScreenX(halfWidth + k.uRight), t.toScreenY(k.v)},
                      toColor(depthColor(k.depth, maxDepth), kMatchLineAlpha), 1.0F * dpi);
        ++shownMatches;
      }
    }
  }
  if (controls.keypoints) {
    for (const OverlayKeypoint& k : overlay.keypoints) {
      draw->AddCircle({t.toScreenX(k.u), t.toScreenY(k.v)}, 3.0F * dpi, toColor(depthColor(k.depth, maxDepth)));
    }
  }
  if (controls.keypoints && ImGui::IsWindowHovered()) {
    // Tooltip of the matched keypoint under the mouse: disparity and depth.
    const ImVec2 mouse = ImGui::GetIO().MousePos;
    const float reach = 6.0F * dpi;
    float best = reach * reach;
    const OverlayKeypoint* hovered = nullptr;
    for (const OverlayKeypoint& k : overlay.keypoints) {
      if (!keypointDisparity(k)) continue;
      const float dx = t.toScreenX(k.u) - mouse.x;
      const float dy = t.toScreenY(k.v) - mouse.y;
      if (dx * dx + dy * dy <= best) {
        best = dx * dx + dy * dy;
        hovered = &k;
      }
    }
    if (hovered != nullptr) {
      ImGui::SetTooltip(
          "%s",
          std::format("disparity {:.1f} px\ndepth {:.2f} m", *keypointDisparity(*hovered), hovered->depth).c_str());
    }
  }
  if (controls.mapPoints) {
    for (const OverlayPoint& p : overlay.mapPoints) {
      draw->AddCircleFilled({t.toScreenX(p.u), t.toScreenY(p.v)}, 2.5F * dpi, toU32(theme::kProjectedPoint));
    }
  }
  drawImageLegend(draw, t, overlay, controls, shownMatches, totalMatches);
}

constexpr double kMinTopDownSpan = 2.0;  ///< [m] The top-down view never zooms in further than this.

/// Top-down x/z view (z up, x right) of the estimate and the ground truth on one equal-scale fit, with start and
/// current markers, the heading, a scale bar and a legend. `fallback` (the overlay's path) is used until the first
/// pose reached the TrajectoryView.
void drawTrajectory(const std::vector<TopDownPoint>& fallback, const TrajectoryView& trajectory,
                    ViewerControls& controls) {
  placePanel(kPanelWidth, 380.0F, 132.0F);
  if (ImGui::Begin("Trajectory (top-down x/z)", &controls.showTrajectory)) {
    const ImVec2 origin = ImGui::GetCursorScreenPos();
    const ImVec2 size = ImGui::GetContentRegionAvail();
    if (size.x > 0.0F && size.y > 0.0F) {
      const float dpi = dpiScale();
      ImDrawList* draw = ImGui::GetWindowDrawList();
      draw->AddRect(origin, {origin.x + size.x, origin.y + size.y}, IM_COL32(80, 80, 80, 255));

      const std::vector<TopDownPoint>& estimate = trajectory.poseCount() > 0 ? trajectory.estimatedTopDown() : fallback;
      const bool showEstimate = controls.estimatedTrajectory;
      const bool showGroundTruth = controls.groundTruthTrajectory && trajectory.hasGroundTruth();
      const std::vector<TopDownPoint>& groundTruth = trajectory.groundTruthTopDown();

      std::vector<LegendEntry> entries;
      if (showEstimate) entries.push_back(makeLegendEntry(theme::kEstimate, Swatch::line, "estimate"));
      if (showGroundTruth) entries.push_back(makeLegendEntry(theme::kGroundTruth, Swatch::line, "ground truth"));
      entries.push_back(makeLegendEntry(theme::kCurrentPose, Swatch::dot, "current"));
      entries.push_back(makeLegendEntry(theme::kEstimate, Swatch::ring, "start"));
      const float margin = 8.0F * dpi;
      const bool horizontal = legendSize(entries, true, dpi).x + 2.0F * margin <= size.x;
      const ImVec2 legend = legendSize(entries, horizontal, dpi);

      // The paths are fitted below the legend and above the scale bar, so that neither covers them.
      const float barRow = ImGui::GetTextLineHeight() + 10.0F * dpi;
      const float top = legend.y + 2.0F * margin;
      const float canvasHeight = std::max(size.y - top - barRow, 1.0F);
      const ImVec2 canvasOrigin{origin.x, origin.y + top};
      TopDownBounds bounds;
      if (showEstimate) bounds.extend(estimate);
      if (showGroundTruth) bounds.extend(groundTruth);
      if (!bounds.valid) bounds.extend(estimate);  // everything hidden: still frame the estimate
      bounds.padToMinSpan(kMinTopDownSpan);        // millimetre jitter at the start must not look like motion
      const TopDownFit fit = fitTopDownBounds(bounds, size.x, canvasHeight, 14.0F * dpi);
      const auto toScreen = [&](const TopDownPoint& p) {
        return ImVec2{canvasOrigin.x + fit.screenX(p.x), canvasOrigin.y + fit.screenY(p.z)};
      };
      const auto stroke = [&](const std::vector<TopDownPoint>& path, const theme::Rgba8& colour, float width) {
        if (path.size() < 2) return;
        for (const TopDownPoint& p : path) draw->PathLineTo(toScreen(p));
        draw->PathStroke(toU32(colour), 0, width * dpi);
      };
      if (showGroundTruth) stroke(groundTruth, theme::kGroundTruth, 1.5F);
      if (showEstimate) stroke(estimate, theme::kEstimate, 1.5F);

      if (!estimate.empty()) {
        draw->AddCircle(toScreen(estimate.front()), 5.0F * dpi, toU32(theme::kEstimate), 0, 1.5F * dpi);
        const ImVec2 current = toScreen(estimate.back());
        if (trajectory.latestPose()) {
          const Eigen::Vector3d forward = trajectory.latestPose()->so3() * Eigen::Vector3d::UnitZ();
          const double length = std::hypot(forward.x(), forward.z());
          constexpr double kMinHorizontal = 0.2;  // looking almost straight up or down: no heading
          if (length > kMinHorizontal) {
            const float tick = 16.0F * dpi;
            draw->AddLine(current,
                          {current.x + static_cast<float>(forward.x() / length) * tick,
                           current.y - static_cast<float>(forward.z() / length) * tick},
                          toU32(theme::kCurrentPose), 2.0F * dpi);
          }
        }
        draw->AddCircleFilled(current, 4.5F * dpi, toU32(theme::kCurrentPose));
        draw->AddCircle(current, 4.5F * dpi, IM_COL32(0, 0, 0, 200), 0, 1.0F * dpi);
      }

      // Scale bar, bottom left.
      const double metres = scaleBarMetres(fit.scale, 100.0 * static_cast<double>(dpi));
      const float baseY = origin.y + size.y - 0.5F * barRow;
      if (metres > 0.0) {
        const float x0 = origin.x + margin;
        const float x1 = x0 + static_cast<float>(metres * fit.scale);
        const ImU32 white = IM_COL32(230, 230, 235, 255);
        draw->AddLine({x0, baseY}, {x1, baseY}, white, 2.0F * dpi);
        draw->AddLine({x0, baseY - 4.0F * dpi}, {x0, baseY + 4.0F * dpi}, white, 1.5F * dpi);
        draw->AddLine({x1, baseY - 4.0F * dpi}, {x1, baseY + 4.0F * dpi}, white, 1.5F * dpi);
        const std::string label = std::format("{:g} m", metres);
        draw->AddText({x1 + 6.0F * dpi, baseY - ImGui::GetTextLineHeight() / 2.0F}, white, label.c_str());
      }
      if (trajectory.hasGroundTruth()) {
        const std::string ate = std::format("ATE {}", trajectory.ateText());
        const float w = ImGui::CalcTextSize(ate.c_str()).x;
        draw->AddText({origin.x + size.x - w - margin, baseY - ImGui::GetTextLineHeight() / 2.0F}, dimTextColour(),
                      ate.c_str());
      }
      drawLegend(draw, {origin.x + margin, origin.y + margin}, Corner::topLeft, entries, horizontal, dpi);
      ImGui::Dummy(size);
    }
  }
  ImGui::End();
}

constexpr const char* kMapWindow = "Map";

double millisecondsSince(std::chrono::steady_clock::time_point start) {
  return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - start).count();
}

/// Rebuilds the GPU vertices when the map, the in-view flags (local mode only) or the mode changed.
void updateCloud(MapCloud& cloud, const TrackingOverlay& overlay, MapColorMode mode) {
  const std::uint64_t inViewVersion = mode == MapColorMode::local ? overlay.inViewVersion : 0;
  cloud.colorMs = 0.0;
  if (cloud.version != 0 && cloud.builtMapVersion == overlay.mapVersion && cloud.builtMode == mode &&
      cloud.builtInViewVersion == inViewVersion) {
    return;
  }
  const auto start = std::chrono::steady_clock::now();
  cloud.vertices.resize(overlay.map.size());
  for (std::size_t i = 0; i < overlay.map.size(); ++i) {
    const OverlayMapPoint& p = overlay.map[i];
    const Rgb c = mapPointColor(mode, p.inView);
    cloud.vertices[i] = {p.x, p.y, p.z, c.r, c.g, c.b, 255};
  }
  cloud.builtMapVersion = overlay.mapVersion;
  cloud.builtInViewVersion = inViewVersion;
  cloud.builtMode = mode;
  ++cloud.version;
  cloud.colorMs = millisecondsSince(start);
}

constexpr float kMapHeight = 300.0F;
constexpr float kAxisLength = 1.0F;
constexpr float kGridCell = 1.0F;       ///< [m]
constexpr int kGridMajorEvery = 5;      ///< Every 5th line is brighter.
constexpr float kGridMinHalf = 10.0F;   ///< The floor grid is at least 20 x 20 m ...
constexpr float kGridMaxHalf = 100.0F;  ///< ... and grows (in steps of 5 m) with the trajectory up to 200 x 200 m.

theme::Rgba8 brighter(const theme::Rgba8& c, float factor) {
  const auto scale = [factor](std::uint8_t v) { return static_cast<std::uint8_t>(std::min(255.0F, v * factor)); };
  return {scale(c[0]), scale(c[1]), scale(c[2]), c[3]};
}

glviz::ColorVertex colorVertex(float x, float y, float z, const theme::Rgba8& c) {
  return {x, y, z, c[0], c[1], c[2], c[3]};
}

/// Grid on the world plane y = 0 (x right, z forward, y down: the plane through the first camera, parallel to the
/// ground for a level start; the same x/z plane as the top-down view). `half` is the extent in metres.
void appendGrid(float half, std::vector<glviz::ColorVertex>& out) {
  const int count = static_cast<int>(std::lround(half / kGridCell));
  for (int i = -count; i <= count; ++i) {
    const float p = static_cast<float>(i) * kGridCell;
    const theme::Rgba8 colour = i % kGridMajorEvery == 0 ? brighter(theme::kGrid, 1.7F) : theme::kGrid;
    out.push_back(colorVertex(p, 0.0F, -half, colour));
    out.push_back(colorVertex(p, 0.0F, half, colour));
    out.push_back(colorVertex(-half, 0.0F, p, colour));
    out.push_back(colorVertex(half, 0.0F, p, colour));
  }
}

/// Half extent of the grid: 10 m, more when the paths leave it (rounded up to a multiple of 5 m).
float gridHalfExtent(const Aabb& bounds) {
  if (!bounds.valid) return kGridMinHalf;
  float reach = 0.0F;
  for (const std::size_t axis : {std::size_t{0}, std::size_t{2}}) {
    reach = std::max({reach, std::abs(bounds.min[axis]), std::abs(bounds.max[axis])});
  }
  const float rounded = std::ceil(reach / 5.0F) * 5.0F;
  return std::clamp(rounded, kGridMinHalf, kGridMaxHalf);
}

Pose3x4 toPose3x4(const Sophus::SE3d& pose) {
  const Eigen::Matrix<double, 3, 4> m = pose.matrix3x4();
  Pose3x4 out{};
  for (Eigen::Index row = 0; row < 3; ++row) {
    for (Eigen::Index col = 0; col < 4; ++col)
      out[static_cast<std::size_t>(row) * 4 + static_cast<std::size_t>(col)] = static_cast<float>(m(row, col));
  }
  return out;
}

/// Everything "Fit" should frame: the paths, the keyframes and the map points.
Aabb sceneBounds(const TrackingOverlay* overlay, const MapSnapshot* snapshot, const TrajectoryView& trajectory) {
  Aabb box = trajectory.bounds();
  if (snapshot != nullptr) {
    for (const auto& pose : snapshot->keyFramePoses) box.extend({pose[3], pose[7], pose[11]});
  }
  if (overlay != nullptr) {
    for (const OverlayMapPoint& p : overlay->map) box.extend({p.x, p.y, p.z});
  }
  return box;
}

struct ToolbarButton final {
  const char* label;
  bool active;
};

std::array<ToolbarButton, 5> toolbarButtons(const ViewerControls& controls) {
  return {{{.label = "Fit", .active = false},
           {.label = "Top", .active = false},
           {.label = "Reset", .active = false},
           {.label = "Follow", .active = controls.followCamera},
           {.label = "Grid", .active = controls.showGrid}}};
}

/// Where the toolbar buttons are, from the top-left of the panel content (`origin`, screen pixels).
std::array<Box, 5> toolbarBoxes(ImVec2 origin, float dpi, const std::array<ToolbarButton, 5>& buttons) {
  std::array<Box, 5> boxes{};
  ImVec2 cursor{origin.x + 8.0F * dpi, origin.y + 8.0F * dpi};
  for (std::size_t i = 0; i < buttons.size(); ++i) {
    const ImVec2 size = buttonSize(buttons[i].label, dpi);
    boxes[i] = {.min = cursor, .max = {cursor.x + size.x, cursor.y + size.y}};
    cursor.x += size.x + 4.0F * dpi;
  }
  return boxes;
}

/// Top-left of the content of the window that is being built (the panel has no padding).
ImVec2 contentOrigin() {
  const ImVec2 windowPos = ImGui::GetWindowPos();
  const ImVec2 start = ImGui::GetCursorStartPos();
  return {windowPos.x + start.x, windowPos.y + start.y};
}

constexpr ImGuiWindowFlags kMapWindowFlags = ImGuiWindowFlags_NoScrollbar | ImGuiWindowFlags_NoScrollWithMouse;

/// The toolbar buttons of the Map panel. They are drawn with the window draw list (the 3D view covers the panel with
/// an invisible button, so ImGui widgets on top of it would never be hovered), and their clicks are handled here,
/// BEFORE the scene is rendered: otherwise a click while paused would show its result only at the next input event.
/// Opens the Map window a first time with the same flags as glviz does, only for the hit test. Returns true while the
/// mouse is over the toolbar (the camera then ignores the drag).
bool handleMapToolbar(OrbitCamera& camera, ViewerControls& controls, const TrackingOverlay* overlay,
                      const MapSnapshot* snapshot, const TrajectoryView& trajectory) {
  const float dpi = dpiScale();
  ImGui::PushStyleVar(ImGuiStyleVar_WindowPadding, ImVec2{0.0F, 0.0F});
  const bool open = ImGui::Begin(kMapWindow, nullptr, kMapWindowFlags);
  ImGui::PopStyleVar();
  bool overToolbar = false;
  if (open && ImGui::IsWindowHovered()) {
    const ImVec2 size = ImGui::GetContentRegionAvail();
    const std::array<ToolbarButton, 5> buttons = toolbarButtons(controls);
    const std::array<Box, 5> boxes = toolbarBoxes(contentOrigin(), dpi, buttons);
    for (std::size_t i = 0; i < boxes.size(); ++i) {
      if (!ImGui::IsMouseHoveringRect(boxes[i].min, boxes[i].max)) continue;
      overToolbar = true;
      if (!ImGui::IsMouseClicked(ImGuiMouseButton_Left)) continue;
      switch (i) {
        case 0: {
          Aabb box = sceneBounds(overlay, snapshot, trajectory);
          if (!box.valid) box.extend({0.0F, 0.0F, 0.0F});
          camera.fit(box, size.y > 0.0F ? size.x / size.y : 1.0F);
          break;
        }
        case 1:
          camera.topView();
          break;
        case 2:
          camera.reset();
          break;
        case 3:
          controls.followCamera = !controls.followCamera;
          break;
        default:
          controls.showGrid = !controls.showGrid;
          break;
      }
    }
  }
  ImGui::End();
  return overToolbar;
}

/// Map panel overlays: toolbar buttons (top left), legend (top right), axis labels and a hint (bottom), drawn after the
/// scene with the window draw list.
struct MapOverlayInput final {
  const glviz::Mat4& view;
  const glviz::Mat4& projection;
  const TrackingOverlay* overlay;
  const MapSnapshot* snapshot;
  const TrajectoryView& trajectory;
};

void drawMapOverlays(const ViewerControls& controls, const MapOverlayInput& in, ImVec2 size) {
  const float dpi = dpiScale();
  ImGui::PushStyleVar(ImGuiStyleVar_WindowPadding, ImVec2{0.0F, 0.0F});
  const bool open = ImGui::Begin(kMapWindow, nullptr, kMapWindowFlags);
  ImGui::PopStyleVar();
  if (open) {
    ImDrawList* draw = ImGui::GetWindowDrawList();
    const ImVec2 origin = contentOrigin();
    const float margin = 8.0F * dpi;
    const bool enabled = ImGui::IsWindowHovered();

    // Axis labels at the tips of the 1 m axes.
    const auto label = [&](const OrbitCamera::Vec3& p, const char* text, const theme::Rgba8& colour) {
      const auto ndc = projectToNdc(in.view, in.projection, p);
      if (!ndc) return;
      const ImVec2 at{origin.x + (((*ndc)[0] + 1.0F) / 2.0F) * size.x + 3.0F * dpi,
                      origin.y + ((1.0F - (*ndc)[1]) / 2.0F) * size.y - ImGui::GetTextLineHeight() / 2.0F};
      draw->AddText(at, toU32(colour), text);
    };
    label({kAxisLength, 0.0F, 0.0F}, "x", {255, 90, 90, 255});
    label({0.0F, kAxisLength, 0.0F}, "y (down)", {90, 255, 90, 255});
    label({0.0F, 0.0F, kAxisLength}, "z (forward)", {110, 150, 255, 255});

    // Toolbar (the clicks were handled before the scene was rendered, see handleMapToolbar).
    const std::array<ToolbarButton, 5> buttons = toolbarButtons(controls);
    const std::array<Box, 5> boxes = toolbarBoxes(origin, dpi, buttons);
    for (std::size_t i = 0; i < buttons.size(); ++i) {
      const bool hovered = enabled && ImGui::IsMouseHoveringRect(boxes[i].min, boxes[i].max);
      drawButton(draw, boxes[i].min, buttons[i].label, buttons[i].active, dpi, hovered);
    }

    // Legend: only what is drawn.
    std::vector<LegendEntry> entries;
    if (controls.estimatedTrajectory) entries.push_back(makeLegendEntry(theme::kEstimate, Swatch::line, "estimate"));
    if (controls.groundTruthTrajectory && in.trajectory.hasGroundTruth()) {
      entries.push_back(makeLegendEntry(theme::kGroundTruth, Swatch::line, "ground truth"));
    }
    entries.push_back(makeLegendEntry(theme::kCurrentPose, Swatch::line, "current camera"));
    if (in.overlay != nullptr && controls.mapColorMode == MapColorMode::all) {
      const Rgb c = mapPointColor(MapColorMode::all, false);
      entries.push_back(makeLegendEntry({c.r, c.g, c.b, 255}, Swatch::dot, "map points"));
    } else if (in.overlay != nullptr) {
      const Rgb inView = mapPointColor(MapColorMode::local, true);
      const Rgb outOfView = mapPointColor(MapColorMode::local, false);
      entries.push_back(makeLegendEntry({inView.r, inView.g, inView.b, 255}, Swatch::dot, "map point in view"));
      entries.push_back(
          makeLegendEntry({outOfView.r, outOfView.g, outOfView.b, 255}, Swatch::dot, "map point out of view"));
    }
    if (in.snapshot != nullptr) {
      if (controls.mapLines.frustums) entries.push_back(makeLegendEntry(kKeyframeColour, Swatch::line, "keyframes"));
      if (controls.mapLines.covisibility)
        entries.push_back(makeLegendEntry(kCovisibilityColour, Swatch::line, "covisibility"));
      if (controls.mapLines.tree) entries.push_back(makeLegendEntry(kTreeColour, Swatch::line, "spanning tree"));
    }
    drawLegend(draw, {origin.x + size.x - margin, origin.y + margin}, Corner::topRight, entries, false, dpi);

    // Faint hint at the bottom; the real bindings of the camera code below.
    const char* hint = "drag: orbit  |  right/middle-drag: pan  |  wheel: zoom";
    const ImVec2 hintSize = ImGui::CalcTextSize(hint);
    draw->AddText({origin.x + (size.x - hintSize.x) / 2.0F, origin.y + size.y - hintSize.y - 6.0F * dpi},
                  IM_COL32(200, 200, 210, enabled ? 150 : 80), hint);
  }
  ImGui::End();
}

/// The 3D map panel: floor grid, world axes (x red, y green, z blue), trajectories, keyframes, the current camera as
/// a large red frustum and the map points. LMB drag orbits, RMB or MMB drag pans, the wheel zooms; the mouse is read
/// from ImGui only while the panel is hovered (or a drag started in it) and not over the toolbar.
void drawMap(glviz::SceneView& view, OrbitCamera& camera, ViewerControls& controls, MapCloud& cloud,
             const TrackingOverlay* overlay, const MapSnapshot* snapshot, const TrajectoryView& trajectory) {
  const auto start = std::chrono::steady_clock::now();
  // Input first (toolbar clicks, then the mouse over the panel as of the last frame), so that what the user did is in
  // the image rendered below; the 3D view cannot be hit-tested before it is drawn.
  placePanel(kPanelWidth, kMapHeight, 524.0F);  // before the first Begin of the window
  const bool overToolbar = handleMapToolbar(camera, controls, overlay, snapshot, trajectory);
  if (cloud.hovered || cloud.active) {
    const ImGuiIO& io = ImGui::GetIO();
    if (!overToolbar) {
      if (ImGui::IsMouseDown(ImGuiMouseButton_Left)) camera.orbit(io.MouseDelta.x, io.MouseDelta.y);
      if (ImGui::IsMouseDown(ImGuiMouseButton_Right) || ImGui::IsMouseDown(ImGuiMouseButton_Middle)) {
        camera.pan(io.MouseDelta.x, io.MouseDelta.y, cloud.panelHeight);
      }
    }
    if (cloud.hovered) camera.zoom(io.MouseWheel);
  }

  OrbitCamera::Vec3 position{0.0F, 0.0F, 0.0F};
  if (trajectory.latestPose()) {
    const Eigen::Vector3d t = trajectory.latestPose()->translation();
    position = {static_cast<float>(t.x()), static_cast<float>(t.y()), static_cast<float>(t.z())};
  } else if (overlay != nullptr && !overlay->trajectory.empty()) {
    position = {static_cast<float>(overlay->trajectory.back().x), 0.0F,
                static_cast<float>(overlay->trajectory.back().z)};
  }
  if (controls.followCamera) camera.follow(position);

  std::vector<glviz::ColorVertex> lines;
  if (controls.showGrid) appendGrid(gridHalfExtent(trajectory.bounds()), lines);
  const std::array<glviz::ColorVertex, 6> axes{{{0.0F, 0.0F, 0.0F, 255, 60, 60, 255},
                                                {kAxisLength, 0.0F, 0.0F, 255, 60, 60, 255},
                                                {0.0F, 0.0F, 0.0F, 60, 255, 60, 255},
                                                {0.0F, kAxisLength, 0.0F, 60, 255, 60, 255},
                                                {0.0F, 0.0F, 0.0F, 80, 120, 255, 255},
                                                {0.0F, 0.0F, kAxisLength, 80, 120, 255, 255}}};
  const std::vector<glviz::ColorVertex> mapLines = snapshotLines(snapshot, controls.mapLines);
  lines.insert(lines.end(), mapLines.begin(), mapLines.end());
  if (controls.estimatedTrajectory) {
    lines.insert(lines.end(), trajectory.estimatedLines().begin(), trajectory.estimatedLines().end());
  }
  if (controls.groundTruthTrajectory) {
    lines.insert(lines.end(), trajectory.groundTruthLines().begin(), trajectory.groundTruthLines().end());
  }
  lines.insert(lines.end(), axes.begin(), axes.end());
  // The current camera: a large frustum from the newest pose (the snapshot's pose when no pose came through yet).
  if (trajectory.latestPose()) {
    const auto current = currentCameraLines(toPose3x4(*trajectory.latestPose()), controls.mapLines.frustumScale);
    lines.insert(lines.end(), current.begin(), current.end());
  } else if (snapshot != nullptr && isValidPose(snapshot->currentPose)) {
    const auto current = currentCameraLines(snapshot->currentPose, controls.mapLines.frustumScale);
    lines.insert(lines.end(), current.begin(), current.end());
  }

  if (overlay != nullptr) updateCloud(cloud, *overlay, controls.mapColorMode);
  glviz::Scene scene;
  scene.points = cloud.vertices;
  scene.pointsVersion = cloud.version;
  scene.lines = lines;
  scene.view = camera.view();
  scene.pointSize = controls.mapPointSize * dpiScale();

  glviz::Mat4 projection;
  const glviz::PanelInfo info = view.draw(kMapWindow, scene, [&projection](float aspect) {
    projection = OrbitCamera::projection(aspect);
    return projection;
  });
  if (info.drawn) {
    drawMapOverlays(controls,
                    {.view = scene.view,
                     .projection = projection,
                     .overlay = overlay,
                     .snapshot = snapshot,
                     .trajectory = trajectory},
                    info.size);
  }
  cloud.hovered = info.drawn && info.hovered;
  cloud.active = info.drawn && info.active;
  cloud.panelHeight = info.size.y;
  cloud.drawMs = millisecondsSince(start);
  constexpr double kSmoothing = 0.1;
  cloud.smoothDrawMs += kSmoothing * (cloud.drawMs - cloud.smoothDrawMs);
}

constexpr const char* kPlotsWindow = "Stats plots";
constexpr float kPlotHeight = 56.0F;  ///< At 100 % DPI scale.

/// A horizontal reference line in a plot.
struct PlotThreshold final {
  float value;
  theme::Rgba8 colour;
  const char* label;
};

struct PlotOptions final {
  std::span<const PlotThreshold> thresholds = {};
  theme::Health (*health)(float value) = nullptr;  ///< Colours the current value (null: plain text).
  const char* unit = "";
  const char* note = "";  ///< Dim text after the name, for example what the threshold lines mean.
};

/// Value text, for example "42" or "37.5 ms".
std::string formatValue(float value, int decimals, const char* unit) {
  return std::format("{:.{}f}{}{}", value, decimals, unit[0] != '\0' ? " " : "", unit);
}

/// One series: name on the left, current value on the right (health colour), the plot below it with the y axis from 0
/// (top = nice ceiling of the data and the thresholds, shown in the corner), threshold lines, red shading where the
/// tracker was lost, and a dim min / avg / max line. Never draws the value on top of the curve.
void plotSeries(const char* label, const StatsHistory& history, const RingBuffer& ring, int decimals,
                const PlotOptions& options) {
  const float dpi = dpiScale();
  const float width = ImGui::GetContentRegionAvail().x;
  if (width <= 1.0F) return;

  const std::string current = formatValue(ring.latest(), decimals, options.unit);
  ImGui::TextUnformatted(label);
  if (options.note[0] != '\0') {
    ImGui::SameLine();
    ImGui::PushStyleColor(ImGuiCol_Text, dimTextColour());
    ImGui::TextUnformatted(options.note);
    ImGui::PopStyleColor();
  }
  ImGui::SameLine(ImGui::GetCursorPosX() + width - ImGui::CalcTextSize(current.c_str()).x);
  if (options.health != nullptr) {
    const theme::Rgba8 colour = theme::healthColour(options.health(ring.latest()));
    ImGui::TextColored(ImGui::ColorConvertU32ToFloat4(toU32(colour)), "%s", current.c_str());
  } else {
    ImGui::TextUnformatted(current.c_str());
  }

  float thresholdMax = 0.0F;
  for (const PlotThreshold& t : options.thresholds) thresholdMax = std::max(thresholdMax, t.value);
  const float yMax = plotYMax(ring.maxValue(), thresholdMax);

  const ImVec2 min = ImGui::GetCursorScreenPos();
  const ImVec2 size{width, kPlotHeight * dpi};
  const ImVec2 max{min.x + size.x, min.y + size.y};
  ImGui::Dummy(size);
  ImDrawList* draw = ImGui::GetWindowDrawList();
  draw->AddRectFilled(min, max, IM_COL32(20, 20, 26, 255));

  const std::size_t capacity = ring.capacity();
  const float step = capacity > 1 ? size.x / static_cast<float>(capacity - 1) : size.x;
  // The newest value sits at the right edge; older ones scroll to the left.
  const auto xAt = [&](std::size_t i) { return max.x - static_cast<float>(ring.size() - 1 - i) * step; };
  const auto yAt = [&](float v) { return max.y - std::clamp(v / yMax, 0.0F, 1.0F) * size.y; };

  draw->PushClipRect(min, max, true);
  for (std::size_t i = 0; i < ring.size() && i < history.status.size(); ++i) {
    if (history.statusAt(i) != TrackStatus::lost) continue;
    draw->AddRectFilled({xAt(i) - step / 2.0F, min.y}, {xAt(i) + step / 2.0F, max.y}, toU32(theme::kBad, 70));
  }
  for (const PlotThreshold& t : options.thresholds) {
    const float y = yAt(t.value);
    draw->AddLine({min.x, y}, {max.x, y}, toU32(t.colour, 200), 1.0F * dpi);
    if (t.label[0] == '\0') continue;
    const ImVec2 textSize = ImGui::CalcTextSize(t.label);
    draw->AddText({max.x - textSize.x - 3.0F * dpi, y - textSize.y - 1.0F * dpi}, toU32(t.colour, 230), t.label);
  }
  for (std::size_t i = 1; i < ring.size(); ++i) draw->PathLineTo({xAt(i - 1), yAt(ring.at(i - 1))});
  if (ring.size() > 0) draw->PathLineTo({xAt(ring.size() - 1), yAt(ring.at(ring.size() - 1))});
  if (ring.size() > 1) {
    draw->PathStroke(IM_COL32(230, 230, 235, 255), 0, 1.5F * dpi);
  } else {
    draw->PathClear();
  }
  draw->AddText({min.x + 3.0F * dpi, min.y + 1.0F * dpi}, dimTextColour(), formatValue(yMax, decimals, "").c_str());
  draw->AddText({min.x + 3.0F * dpi, max.y - ImGui::GetTextLineHeight() - 1.0F * dpi}, dimTextColour(), "0");
  draw->PopClipRect();
  draw->AddRect(min, max, IM_COL32(90, 90, 100, 255));

  ImGui::PushFont(nullptr, ImGui::GetStyle().FontSizeBase * 0.85F);
  ImGui::PushStyleColor(ImGuiCol_Text, dimTextColour());
  ImGui::Text("min %s   avg %s   max %s", formatValue(ring.minValue(), decimals, options.unit).c_str(),
              formatValue(ring.averageValue(), decimals, options.unit).c_str(),
              formatValue(ring.maxValue(), decimals, options.unit).c_str());
  ImGui::PopStyleColor();
  ImGui::PopFont();
  ImGui::Spacing();
}

theme::Health inliersHealth(float value) { return theme::inlierHealth(static_cast<int>(value)); }
theme::Health frameMsHealth(float value) { return theme::frameTimeHealth(static_cast<double>(value)); }

/// History of the per-frame numbers the app already has. The data comes from the `EventQueue<FrameStats>` the worker
/// fills; the history lives here, so no lock is held while drawing.
void drawPlots(ViewerControls& controls, const StatsHistory& history) {
  if (!controls.showPlots) return;
  placePanel(kPanelWidth, 520.0F, 1070.0F);
  if (ImGui::Begin(kPlotsWindow, &controls.showPlots)) {
    if (history.frameMs.empty()) {
      ImGui::TextUnformatted("no tracked frames yet (--track)");
    } else {
      ImGui::TextDisabled("last %zu frames; red background = tracking lost", history.frameMs.size());

      ImGui::SeparatorText("Tracking quality");
      ImGui::Text("keypoints  %d", static_cast<int>(history.keypoints.latest()));
      const std::array<PlotThreshold, 2> inlierLines{{
          {static_cast<float>(theme::kInliersWarn), theme::kWarn, ""},
          {static_cast<float>(theme::kInliersBad), theme::kBad, ""},
      }};
      const std::string inlierNote =
          std::format("amber < {} weak, red < {} lost", theme::kInliersWarn, theme::kInliersBad);
      plotSeries("inliers", history, history.inliers, 0,
                 {.thresholds = inlierLines, .health = &inliersHealth, .note = inlierNote.c_str()});
      plotSeries("map matches", history, history.mapMatches, 0, {});
      plotSeries("stereo matches", history, history.stereoMatches, 0, {});

      ImGui::SeparatorText("Timing");
      const std::array<PlotThreshold, 1> budgetLine{{
          {static_cast<float>(theme::kFrameBudgetMs), theme::kWarn, "real-time budget 50 ms"},
      }};
      plotSeries("buildFrame", history, history.buildMs, 1, {.unit = "ms"});
      plotSeries("track", history, history.trackMs, 1, {.unit = "ms"});
      plotSeries("frame (build + track)", history, history.frameMs, 1,
                 {.thresholds = budgetLine, .health = &frameMsHealth, .unit = "ms"});
    }
  }
  ImGui::End();
}

/// Characters typed this frame contain `wanted` (how "?" is found on any keyboard layout).
bool typed(char32_t wanted) {
  const ImVector<ImWchar>& queue = ImGui::GetIO().InputQueueCharacters;
  return std::ranges::any_of(queue, [wanted](ImWchar c) { return static_cast<char32_t>(c) == wanted; });
}

/// What the status bar and the Playback panel show for the frame on screen.
StatusBarInput makeStatusInput(const StatusModel& status, const ViewerFrame* frame, const MapSnapshot* snapshot,
                               const TrajectoryView& trajectory) {
  StatusBarInput in;
  in.model = &status;
  if (frame != nullptr) {
    in.hasFrame = true;
    in.frameIndex = frame->index;
    in.frameCount = frame->count;
    in.timestampNs = frame->timestampNs;
    in.elapsedSeconds = status.log.secondsAt(frame->timestampNs);
  }
  if (status.log.statsSeen()) {
    in.stats = frame != nullptr ? status.cache.find(frame->index) : nullptr;
    if (in.stats == nullptr) in.stats = status.cache.latest();
  }
  if (snapshot != nullptr) {
    in.keyFrames = snapshot->keyFramePoses.size();
    in.mapPoints = snapshot->points.size() / 3;
  }
  if (trajectory.ate()) in.ateRmse = trajectory.ate()->rmse;
  return in;
}

/// Replay: brings the trajectory, the plot history and the event log to the state after frame `replay.index()` and
/// returns the frame to show (no images, only the recorded numbers). One step forward feeds that frame only; any
/// other jump (backwards, seek) rebuilds from frame 0 out of the recorded data.
std::shared_ptr<const ViewerFrame> showReplayFrame(const ReplaySource& replay, std::optional<std::size_t> shown,
                                                   TrajectoryView& trajectory, StatsHistory& history,
                                                   StatusModel& status) {
  const std::size_t target = replay.index();
  std::size_t first = 0;
  if (shown && *shown + 1 == target) {
    first = target;
  } else {
    trajectory.clearEstimate();
    history = StatsHistory();
    status = StatusModel();
  }
  for (std::size_t i = first; i <= target; ++i) {
    const ReplayFrame& recorded = replay.at(i);
    history.add(recorded.stats);
    status.feed(recorded.stats);
    if (recorded.tracked) trajectory.addEstimatedPose(recorded.stats.timestampNs, recorded.pose);
  }
  const ReplayFrame& now = replay.at(target);
  const FrameStats& s = now.stats;
  auto frame = std::make_shared<ViewerFrame>();
  frame->index = target;
  frame->count = replay.count();
  frame->timestampNs = s.timestampNs;
  TrackingOverlay overlay;
  std::string state = s.status == TrackStatus::ok ? "ok" : (s.status == TrackStatus::lost ? "lost" : "not initialized");
  if (now.keyFrame) state += ", keyframe inserted";
  overlay.stats = {.state = std::move(state),
                   .keypointsLeft = s.keypoints,
                   .stereoMatches = s.stereoMatches,
                   .numMatches = s.mapMatches,
                   .numInliers = s.inliers,
                   .buildMs = s.buildMs,
                   .trackMs = s.trackMs,
                   .lostCount = s.lostCount};
  frame->overlay = std::move(overlay);
  status.log.noteFrame(s.frameIndex, s.timestampNs);
  return frame;
}

/// Window loop (main thread). Space: step, P: play/pause, F1 or ?: help, Esc: close the help or quit; closing the
/// window also quits. The keys are ignored while a widget wants the keyboard (a focused slider or text field) and
/// ignore key repeat. While paused and with nothing new to show, the loop sleeps until an event instead of spinning.
void runWindow(glviz::Window& window, glviz::Texture& before, glviz::Texture& after, glviz::SceneView& map,
               MapCloud& cloud, OrbitCamera& camera, ViewerControls& controls, TrajectoryView& trajectory,
               StatsHistory& history, StatusModel& status, bool buildLayout, PlaybackGate& gate,
               const SnapshotBuffer<ViewerFrame>& frames, EventQueue<EstimatedPose>& poses,
               EventQueue<FrameStats>& stats, const SnapshotBuffer<MapSnapshot>* mapSource, ReplaySource* replay) {
  std::shared_ptr<const ViewerFrame> current;
  std::optional<std::size_t> replayShown;  // replay: the frame the panels were built for  // the immutable frame on
                                           // screen; its textures were uploaded here
  bool firstFrame = true;
  bool layoutPending = buildLayout;
  UiScaler scaler;
  const ForeignWindows foreignWindows;
  for (;;) {
    const bool idle = replay != nullptr ? !replay->playing() && replayShown == replay->index() && !firstFrame
                                        : !gate.state().playing &&
                                              frames.version() == (current ? current->version : 0) && !firstFrame;
    if (!window.beginFrame(idle)) break;
    ORB_ZONE("viewer: draw");
    firstFrame = false;
    bool quit = false;
    scaler.update(controls);
    if (layoutPending) {
      applyDefaultLayout(ImGui::GetID(kGlvizDockSpace), foreignWindows);  // after glviz built its own rows
      layoutPending = false;
    }

    if (replay != nullptr) {
      replay->advance(static_cast<double>(ImGui::GetIO().DeltaTime));
      if (!replay->empty() && replayShown != replay->index()) {
        current = showReplayFrame(*replay, replayShown, trajectory, history, status);
        replayShown = replay->index();
      }
    }
    for (const FrameStats& f : stats.drain()) {  // drained once: the plots and the status bar share the data
      history.add(f);
      status.feed(f);
    }
    for (const EstimatedPose& p : poses.drain()) trajectory.addEstimatedPose(p.timestampNs, p.pose);
    if (auto latest = replay == nullptr ? frames.latest() : nullptr;
        latest && (!current || latest->version != current->version)) {
      current = std::move(latest);
      status.log.noteFrame(current->index, current->timestampNs);
      upload(before, current->before.view());
      upload(after, current->after.view());
    }
    const ViewerFrame* frame = current.get();
    const TrackingOverlay* overlay = frame != nullptr && frame->overlay ? &*frame->overlay : nullptr;
    const std::shared_ptr<const MapSnapshot> snapshot = mapSource != nullptr ? mapSource->latest() : nullptr;
    const StatusBarInput statusInput = makeStatusInput(status, frame, snapshot.get(), trajectory);

    const MenuActions menu = drawMenuBar(controls, overlay != nullptr);
    quit = quit || menu.quit;
    if (menu.resetLayout) layoutPending = true;
    drawStatusBar(statusInput);

    if (!ImGui::GetIO().WantCaptureKeyboard) {
      if (replay != nullptr) {
        if (ImGui::IsKeyPressed(ImGuiKey_Space, false) || ImGui::IsKeyPressed(ImGuiKey_RightArrow, true)) {
          replay->step(1);
        }
        if (ImGui::IsKeyPressed(ImGuiKey_LeftArrow, true)) replay->step(-1);
        if (ImGui::IsKeyPressed(ImGuiKey_Home, false)) replay->seek(0);
        if (ImGui::IsKeyPressed(ImGuiKey_End, false)) replay->seek(replay->count());
        if (ImGui::IsKeyPressed(ImGuiKey_P, false)) replay->togglePlaying();
      } else {
        if (ImGui::IsKeyPressed(ImGuiKey_Space, false)) gate.step();
        if (ImGui::IsKeyPressed(ImGuiKey_P, false)) gate.toggle();
      }
      if (ImGui::IsKeyPressed(ImGuiKey_F1, false) || typed(U'?')) controls.showHelp = !controls.showHelp;
      if (ImGui::IsKeyPressed(ImGuiKey_Escape, false)) {
        if (controls.showHelp) {
          controls.showHelp = false;
        } else {
          quit = true;
        }
      }
    }

    const glviz::ImageOptions options{.rowLineStep = controls.rowLines ? controls.lineStep : 0};
    if (controls.showBefore) {
      if (ImGui::Begin(kBeforeWindow, &controls.showBefore)) {
        if (!before.empty()) {
          glviz::image(before, options);
        } else if (replay != nullptr) {
          ImGui::TextWrapped("Images are not stored in the session file.");
        }
      }
      ImGui::End();
    }
    if (controls.showAfter) {
      if (ImGui::Begin(kAfterWindow, &controls.showAfter)) {
        if (!after.empty()) {
          const glviz::ImageTransform t = glviz::image(after, options);
          if (overlay != nullptr && t.valid) drawImageOverlay(t, after.width(), *overlay, controls);
        } else if (replay != nullptr) {
          ImGui::TextWrapped("Images are not stored in the session file.");
        }
      }
      ImGui::End();
    }
    drawStatusDetails(controls, overlay != nullptr ? &overlay->stats : nullptr);
    if (overlay != nullptr && controls.showTrajectory) drawTrajectory(overlay->trajectory, trajectory, controls);
    drawMap(map, camera, controls, cloud, overlay, snapshot.get(), trajectory);
    drawPlots(controls, history);
    drawEventsPanel(controls, status.log);
    drawDisplayPanel(controls, cloud, map.uploadCount(), snapshot.get(), trajectory);
    if (replay != nullptr) {
      drawReplayPanel(controls, *replay);
    } else {
      drawPlaybackPanel(controls, gate, statusInput);
    }
    drawHelpWindow(controls);

    window.endFrame();
    if (quit) break;
  }
}

}  // namespace

std::expected<std::unique_ptr<Viewer>, std::string> Viewer::create(const std::string& layoutPath, int lineStep,
                                                                   const std::string& sequenceName) {
  const std::string title =
      sequenceName.empty() ? "ORB-SLAM2 stereo" : std::format("ORB-SLAM2 stereo, {}", sequenceName);
  auto window = glviz::Window::create({.title = title,
                                       .iniFile = layoutPath,
                                       .dockRows = {kBeforeWindow, kAfterWindow},
                                       .log = [](std::string_view message) { spdlog::warn("glviz: {}", message); }});
  if (!window) {
    return std::unexpected(window.error().message);
  }
  // A saved layout wins; without one the default arrangement is built on the first frame.
  std::error_code ignored;
  const bool buildLayout = layoutPath.empty() || !std::filesystem::exists(layoutPath, ignored);
  return std::unique_ptr<Viewer>(new Viewer(std::move(*window), lineStep, buildLayout));
}

void Viewer::run(PlaybackGate& gate, const SnapshotBuffer<ViewerFrame>& frames, EventQueue<EstimatedPose>& poses,
                 EventQueue<FrameStats>& stats) {
  runWindow(window_, before_, after_, map_, cloud_, camera_, controls_, trajectory_, history_, status_, buildLayout_,
            gate, frames, poses, stats, mapSource_, nullptr);
}

void Viewer::runReplay(ReplaySource& source) {
  PlaybackGate gate;  // unused in a replay
  SnapshotBuffer<ViewerFrame> frames;
  EventQueue<EstimatedPose> poses;
  EventQueue<FrameStats> stats;
  runWindow(window_, before_, after_, map_, cloud_, camera_, controls_, trajectory_, history_, status_, buildLayout_,
            gate, frames, poses, stats, nullptr, &source);
}

}  // namespace orb::viewer

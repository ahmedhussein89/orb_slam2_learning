#include "viewer/viewer.hpp"

#include <glviz/image_widget.hpp>
#include <glviz/scene_view.hpp>
#include <imgui.h>
#include <spdlog/spdlog.h>

#include <algorithm>
#include <array>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <format>
#include <memory>
#include <string_view>
#include <utility>
#include <vector>

namespace orb::viewer {
namespace {

constexpr const char* kBeforeWindow = "Before rectification (left | right)";
constexpr const char* kAfterWindow = "After rectification (left | right)";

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

ImU32 toColor(Rgb c) { return glviz::rgba(c.r, c.g, c.b); }

/// Keypoints (by depth), left-to-right match lines and projected map points on the side-by-side rectified pair.
void drawImageOverlay(const glviz::ImageTransform& t, int pairWidth, const TrackingOverlay& overlay,
                      const ViewerControls& controls) {
  ImDrawList* draw = ImGui::GetWindowDrawList();
  const auto halfWidth = static_cast<float>(pairWidth) / 2;  // the right image starts here
  const float dpi = dpiScale();
  const float maxDepth = kDepthColorFactor * overlay.thDepth;
  for (const OverlayKeypoint& k : overlay.keypoints) {
    const ImU32 color = toColor(depthColor(k.depth, maxDepth));
    const ImVec2 left{t.toScreenX(k.u), t.toScreenY(k.v)};
    if (controls.matches && k.uRight >= 0.0F) {
      draw->AddLine(left, {t.toScreenX(halfWidth + k.uRight), t.toScreenY(k.v)}, color);
    }
    if (controls.keypoints) draw->AddCircle(left, 3.0F * dpi, color);
  }
  if (controls.mapPoints) {
    for (const OverlayPoint& p : overlay.mapPoints) {
      draw->AddCircleFilled({t.toScreenX(p.u), t.toScreenY(p.v)}, 2.0F * dpi, glviz::rgba(0, 220, 255));
    }
  }
}

void drawStats(const OverlayStats& s) {
  placePanel(kPanelWidth, 120.0F, 0.0F);
  if (ImGui::Begin("Tracking")) {
    ImGui::Text("state %s   lost %d", s.state.c_str(), s.lostCount);
    ImGui::Text("keypoints L/R %d/%d   stereo matches %d", s.keypointsLeft, s.keypointsRight, s.stereoMatches);
    ImGui::Text("map matches %d   inliers %d", s.numMatches, s.numInliers);
    ImGui::Text("buildFrame %.1f ms   track %.1f ms", s.buildMs, s.trackMs);
  }
  ImGui::End();
}

/// Top-down x/z polyline of the camera positions (z up), the last position marked.
void drawTrajectory(const std::vector<TopDownPoint>& trajectory) {
  placePanel(kPanelWidth, 380.0F, 132.0F);
  if (ImGui::Begin("Trajectory (top-down x/z)")) {
    const ImVec2 origin = ImGui::GetCursorScreenPos();
    const ImVec2 size = ImGui::GetContentRegionAvail();
    if (size.x > 0.0F && size.y > 0.0F) {
      const float dpi = dpiScale();
      ImDrawList* draw = ImGui::GetWindowDrawList();
      draw->AddRect(origin, {origin.x + size.x, origin.y + size.y}, glviz::rgba(80, 80, 80));
      const TopDownFit fit = fitTopDown(trajectory, size.x, size.y, kPanelMargin * dpi);
      const auto toScreen = [&](const TopDownPoint& p) {
        return ImVec2{origin.x + fit.screenX(p.x), origin.y + fit.screenY(p.z)};
      };
      if (trajectory.size() > 1) {
        for (const TopDownPoint& p : trajectory) draw->PathLineTo(toScreen(p));
        draw->PathStroke(glviz::rgba(255, 200, 0), 0, 1.5F * dpi);
      }
      if (!trajectory.empty()) draw->AddCircleFilled(toScreen(trajectory.back()), 4.0F * dpi, glviz::rgba(255, 0, 0));
      ImGui::Dummy(size);
    }
  }
  ImGui::End();
}

constexpr const char* kMapWindow = "Map";
constexpr const char* kMapOptionsWindow = "Map options";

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

/// Colour mode, point size and the CPU cost of the map panel.
void drawMapOptions(ViewerControls& controls, const MapCloud& cloud, std::uint64_t uploads, const MapSnapshot* snapshot,
                    const TrajectoryView& trajectory) {
  placePanel(kPanelWidth, 220.0F, 836.0F);
  if (ImGui::Begin(kMapOptionsWindow)) {
    constexpr std::array<const char*, 2> kModes{"all", "local (in view)"};
    int mode = static_cast<int>(controls.mapColorMode);
    if (ImGui::Combo("colour", &mode, kModes.data(), static_cast<int>(kModes.size()))) {
      controls.mapColorMode = static_cast<MapColorMode>(mode);
    }
    ImGui::SliderFloat("point size", &controls.mapPointSize, 1.0F, 8.0F, "%.1f px");
    MapLineOptions& lines = controls.mapLines;
    ImGui::Checkbox("frustums", &lines.frustums);
    ImGui::SliderFloat("frustum scale", &lines.frustumScale, 0.01F, 1.0F, "%.2f", ImGuiSliderFlags_Logarithmic);
    ImGui::Checkbox("covisibility", &lines.covisibility);
    ImGui::SameLine();
    ImGui::Checkbox("spanning tree", &lines.tree);
    ImGui::SliderFloat("min weight", &lines.minWeight, 0.0F, 200.0F, "%.0f");
    if (snapshot != nullptr) {
      ImGui::Text("%zu keyframes, %zu covis / %zu tree edges", snapshot->keyFramePoses.size(),
                  snapshot->covisEdges.size(), snapshot->treeEdges.size());
    } else {
      ImGui::TextUnformatted("no map snapshot");
    }
    ImGui::Checkbox("estimated trajectory", &controls.estimatedTrajectory);
    ImGui::SameLine();
    ImGui::Checkbox("ground truth", &controls.groundTruthTrajectory);
    ImGui::Text("ATE %s", trajectory.hasGroundTruth() ? trajectory.ateText().c_str() : "n/a (no ground truth)");
    ImGui::Text("%zu points, %llu uploads", cloud.vertices.size(), static_cast<unsigned long long>(uploads));
    ImGui::Text("map panel %.2f ms (avg %.2f), colour %.2f ms", cloud.drawMs, cloud.smoothDrawMs, cloud.colorMs);
  }
  ImGui::End();
}
constexpr float kMapHeight = 300.0F;
constexpr float kAxisLength = 1.0F;

/// The 3D map panel: world axes (x red, y green, z blue) and the current camera. LMB drag orbits, RMB or MMB drag
/// pans, the wheel zooms; the mouse is read from ImGui only while the panel is hovered (or a drag started in it).
void drawMap(glviz::SceneView& view, OrbitCamera& camera, const ViewerControls& controls, MapCloud& cloud,
             const TrackingOverlay* overlay, const MapSnapshot* snapshot, const TrajectoryView& trajectory) {
  const auto start = std::chrono::steady_clock::now();
  OrbitCamera::Vec3 position{0.0F, 0.0F, 0.0F};
  if (overlay != nullptr && !overlay->trajectory.empty()) {
    position = {static_cast<float>(overlay->trajectory.back().x), 0.0F,
                static_cast<float>(overlay->trajectory.back().z)};
  }
  if (controls.followCamera) camera.follow(position);

  const std::array<glviz::ColorVertex, 6> axes{{{0.0F, 0.0F, 0.0F, 255, 60, 60, 255},
                                                {kAxisLength, 0.0F, 0.0F, 255, 60, 60, 255},
                                                {0.0F, 0.0F, 0.0F, 60, 255, 60, 255},
                                                {0.0F, kAxisLength, 0.0F, 60, 255, 60, 255},
                                                {0.0F, 0.0F, 0.0F, 80, 120, 255, 255},
                                                {0.0F, 0.0F, kAxisLength, 80, 120, 255, 255}}};
  // The camera is a small amber cross (lines are re-uploaded every frame; the points stay on the GPU).
  constexpr float kCross = 0.08F;
  const float cx = position[0];
  const float cy = position[1];
  const float cz = position[2];
  const std::array<glviz::ColorVertex, 6> cameraCross{{{cx - kCross, cy, cz, 255, 200, 0, 255},
                                                       {cx + kCross, cy, cz, 255, 200, 0, 255},
                                                       {cx, cy - kCross, cz, 255, 200, 0, 255},
                                                       {cx, cy + kCross, cz, 255, 200, 0, 255},
                                                       {cx, cy, cz - kCross, 255, 200, 0, 255},
                                                       {cx, cy, cz + kCross, 255, 200, 0, 255}}};
  std::vector<glviz::ColorVertex> lines = snapshotLines(snapshot, controls.mapLines);
  if (controls.estimatedTrajectory) {
    lines.insert(lines.end(), trajectory.estimatedLines().begin(), trajectory.estimatedLines().end());
  }
  if (controls.groundTruthTrajectory) {
    lines.insert(lines.end(), trajectory.groundTruthLines().begin(), trajectory.groundTruthLines().end());
  }
  lines.insert(lines.end(), axes.begin(), axes.end());
  lines.insert(lines.end(), cameraCross.begin(), cameraCross.end());

  if (overlay != nullptr) updateCloud(cloud, *overlay, controls.mapColorMode);
  glviz::Scene scene;
  scene.points = cloud.vertices;
  scene.pointsVersion = cloud.version;
  scene.lines = lines;
  scene.view = camera.view();
  scene.pointSize = controls.mapPointSize * dpiScale();

  placePanel(kPanelWidth, kMapHeight, 524.0F);
  const glviz::PanelInfo info =
      view.draw(kMapWindow, scene, [](float aspect) { return OrbitCamera::projection(aspect); });
  cloud.drawMs = millisecondsSince(start);
  constexpr double kSmoothing = 0.1;
  cloud.smoothDrawMs += kSmoothing * (cloud.drawMs - cloud.smoothDrawMs);
  if (!info.drawn || !(info.hovered || info.active)) return;
  const ImGuiIO& io = ImGui::GetIO();
  if (ImGui::IsMouseDown(ImGuiMouseButton_Left)) camera.orbit(io.MouseDelta.x, io.MouseDelta.y);
  if (ImGui::IsMouseDown(ImGuiMouseButton_Right) || ImGui::IsMouseDown(ImGuiMouseButton_Middle)) {
    camera.pan(io.MouseDelta.x, io.MouseDelta.y, info.size.y);
  }
  if (info.hovered) camera.zoom(io.MouseWheel);
}

/// Shows the raw pair (before) and the rectified pair (after) and renders until the user steps on.
/// Space: next frame, P: play/pause, Esc or closing the window: quit (returns false).
/// The keys are ignored while a widget wants the keyboard (a focused slider or text field). Space and P ignore key
/// repeat (holding them down must not skip frames or flip play/pause); Esc is a one-shot as well.
bool showBeforeAfter(glviz::Window& window, const glviz::Texture& before, const glviz::Texture& after,
                     glviz::SceneView& map, MapCloud& cloud, OrbitCamera& camera, ViewerControls& controls,
                     const TrajectoryView& trajectory, std::size_t index, std::size_t count, std::int64_t timestampNs,
                     const TrackingOverlay* overlay, const SnapshotBuffer<MapSnapshot>* mapSource) {
  bool firstFrame = true;
  // Paused: sleep until an event instead of spinning (but not before the first frame of this call).
  while (window.beginFrame(!controls.playing && !firstFrame)) {
    firstFrame = false;
    bool next = controls.playing;
    bool quit = false;

    if (ImGui::BeginMainMenuBar()) {
      ImGui::TextUnformatted(std::format("frame {} / {}   t = {} ns", index + 1, count, timestampNs).c_str());
      ImGui::Separator();
      if (ImGui::Button(controls.playing ? "Pause (P)" : "Play (P)")) controls.playing = !controls.playing;
      if (ImGui::Button("Next (Space)")) next = true;
      ImGui::Checkbox("Row lines", &controls.rowLines);
      if (overlay != nullptr) {
        ImGui::Checkbox("Keypoints", &controls.keypoints);
        ImGui::Checkbox("Matches", &controls.matches);
        ImGui::Checkbox("Map points", &controls.mapPoints);
      }
      ImGui::Checkbox("Follow camera", &controls.followCamera);
      if (ImGui::Button("Top view")) camera.topView();
      if (ImGui::Button("Reset view")) camera.reset();
      ImGui::SetNextItemWidth(120.0F * dpiScale());
      ImGui::SliderInt("step [px]", &controls.lineStep, 2, 100);
      if (ImGui::Button("Quit (Esc)")) quit = true;
      if (ImGui::Button("Reset layout")) window.resetLayout();
      ImGui::EndMainMenuBar();
    }
    if (!ImGui::GetIO().WantCaptureKeyboard) {
      if (ImGui::IsKeyPressed(ImGuiKey_Space, false)) next = true;
      if (ImGui::IsKeyPressed(ImGuiKey_P, false)) controls.playing = !controls.playing;
      if (ImGui::IsKeyPressed(ImGuiKey_Escape, false)) quit = true;
    }

    const glviz::ImageOptions options{.rowLineStep = controls.rowLines ? controls.lineStep : 0};
    if (ImGui::Begin(kBeforeWindow)) {
      glviz::image(before, options);
    }
    ImGui::End();
    if (ImGui::Begin(kAfterWindow)) {
      const glviz::ImageTransform t = glviz::image(after, options);
      if (overlay != nullptr && t.valid) drawImageOverlay(t, after.width(), *overlay, controls);
    }
    ImGui::End();
    if (overlay != nullptr) {
      drawStats(overlay->stats);
      drawTrajectory(overlay->trajectory);
    }
    const std::shared_ptr<const MapSnapshot> snapshot = mapSource != nullptr ? mapSource->latest() : nullptr;
    drawMap(map, camera, controls, cloud, overlay, snapshot.get(), trajectory);
    drawMapOptions(controls, cloud, map.uploadCount(), snapshot.get(), trajectory);

    window.endFrame();
    if (quit) return false;
    if (next) return true;
  }
  return false;
}

}  // namespace

std::expected<std::unique_ptr<Viewer>, std::string> Viewer::create(const std::string& layoutPath, int lineStep) {
  auto window = glviz::Window::create({.title = "stereo_euroc: rectification check",
                                       .iniFile = layoutPath,
                                       .dockRows = {kBeforeWindow, kAfterWindow},
                                       .log = [](std::string_view message) { spdlog::warn("glviz: {}", message); }});
  if (!window) {
    return std::unexpected(window.error().message);
  }
  return std::unique_ptr<Viewer>(new Viewer(std::move(*window), lineStep));
}

bool Viewer::show(const glviz::ImageView& before, const glviz::ImageView& after, std::size_t index, std::size_t count,
                  std::int64_t timestampNs, const TrackingOverlay* overlay) {
  return showBeforeAfter(window_, upload(before_, before), upload(after_, after), map_, cloud_, camera_, controls_,
                         trajectory_, index, count, timestampNs, overlay, mapSource_);
}

}  // namespace orb::viewer

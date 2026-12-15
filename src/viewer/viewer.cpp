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
#include <string>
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

constexpr const char* kPlotsWindow = "Stats plots";

/// One labelled sparkline: the newest value in the label, the range 0 .. max of the kept history.
void plotSeries(const char* label, const RingBuffer& ring, int decimals) {
  const std::string overlayText = std::format("{:.{}f}", ring.latest(), decimals);
  const float top = std::max(ring.maxValue(), 1.0F);
  ImGui::PlotLines(label, ring.raw(), static_cast<int>(ring.size()), static_cast<int>(ring.offset()),
                   overlayText.c_str(), 0.0F, top, {0.0F, 44.0F * dpiScale()});
}

/// History of the per-frame numbers the app already has. The data comes from the `EventQueue<FrameStats>` the worker
/// fills; the history lives here, so no lock is held while drawing.
void drawPlots(ViewerControls& controls, const StatsHistory& history) {
  if (!controls.showPlots) return;
  placePanel(kPanelWidth, 520.0F, 1070.0F);
  if (ImGui::Begin(kPlotsWindow, &controls.showPlots)) {
    if (history.frameMs.empty()) {
      ImGui::TextUnformatted("no tracked frames yet (--track)");
    } else {
      ImGui::Text("last %zu frames", history.frameMs.size());
      plotSeries("keypoints", history.keypoints, 0);
      plotSeries("stereo matches", history.stereoMatches, 0);
      plotSeries("tracked points", history.mapMatches, 0);
      plotSeries("inliers", history.inliers, 0);
      plotSeries("buildFrame ms", history.buildMs, 1);
      plotSeries("track ms", history.trackMs, 1);
      plotSeries("frame ms", history.frameMs, 1);
    }
  }
  ImGui::End();
}

constexpr const char* kPlaybackWindow = "Playback";
constexpr float kPlaybackHeight = 160.0F;
constexpr float kMaxSpeed = 60.0F;  ///< Right end of the speed slider [frames/s]; the "unlimited" box goes beyond.

/// Play / Pause, Step, speed cap and progress. Only the gate is touched: the worker does the waiting.
/// Bottom left of the main viewport on first use (the other panels are at the top right).
void drawPlayback(PlaybackGate& gate, const ViewerFrame* frame) {
  const ImGuiViewport* viewport = ImGui::GetMainViewport();
  const float dpi = dpiScale();
  ImGui::SetNextWindowPos({viewport->WorkPos.x + kPanelMargin * dpi,
                           viewport->WorkPos.y + viewport->WorkSize.y - (kPlaybackHeight + kPanelMargin) * dpi},
                          ImGuiCond_FirstUseEver);
  ImGui::SetNextWindowSize({kPanelWidth * dpi, kPlaybackHeight * dpi}, ImGuiCond_FirstUseEver);
  if (ImGui::Begin(kPlaybackWindow)) {
    const PlaybackGate::State state = gate.state();
    if (ImGui::Button(state.playing ? "Pause (P)" : "Play (P)")) gate.toggle();
    ImGui::SameLine();
    ImGui::BeginDisabled(state.playing || state.finished);
    if (ImGui::Button("Step (Space)")) gate.step();
    ImGui::EndDisabled();
    ImGui::SameLine();
    ImGui::TextUnformatted(state.finished ? "finished" : (state.playing ? "playing" : "paused"));

    static int stepCount = 10;  // UI only, main thread only
    ImGui::BeginDisabled(state.playing || state.finished);
    ImGui::SetNextItemWidth(100.0F * dpi);
    ImGui::InputInt("##stepCount", &stepCount, 1, 10);
    stepCount = std::clamp(stepCount, 1, 1000);
    ImGui::SameLine();
    if (ImGui::Button("Step N")) {
      for (int i = 0; i < stepCount; ++i) gate.step();
    }
    ImGui::EndDisabled();

    bool unlimited = state.speed <= 0.0;
    float speed = unlimited ? kMaxSpeed : static_cast<float>(state.speed);
    ImGui::BeginDisabled(unlimited);
    const bool speedChanged = ImGui::SliderFloat("speed [fps]", &speed, 0.5F, kMaxSpeed, "%.1f");
    ImGui::EndDisabled();
    const bool unlimitedChanged = ImGui::Checkbox("unlimited", &unlimited);
    if (speedChanged || unlimitedChanged) gate.setSpeed(unlimited ? 0.0 : static_cast<double>(speed));

    if (frame != nullptr) {
      ImGui::Text("frame %zu / %zu   t = %lld ns", frame->index + 1, frame->count,
                  static_cast<long long>(frame->timestampNs));
    }
  }
  ImGui::End();
}

/// Window loop (main thread). Space: step, P: play/pause, Esc or closing the window: quit.
/// The keys are ignored while a widget wants the keyboard (a focused slider or text field) and ignore key repeat.
/// While paused and with nothing new to show, the loop sleeps until an event instead of spinning.
void runWindow(glviz::Window& window, glviz::Texture& before, glviz::Texture& after, glviz::SceneView& map,
               MapCloud& cloud, OrbitCamera& camera, ViewerControls& controls, TrajectoryView& trajectory,
               StatsHistory& history, PlaybackGate& gate, const SnapshotBuffer<ViewerFrame>& frames,
               EventQueue<EstimatedPose>& poses, EventQueue<FrameStats>& stats,
               const SnapshotBuffer<MapSnapshot>* mapSource) {
  std::shared_ptr<const ViewerFrame> current;  // the immutable frame on screen; its textures were uploaded here
  bool firstFrame = true;
  for (;;) {
    const bool idle = !gate.state().playing && frames.version() == (current ? current->version : 0) && !firstFrame;
    if (!window.beginFrame(idle)) break;
    firstFrame = false;
    bool quit = false;

    for (const FrameStats& f : stats.drain()) history.add(f);
    for (const EstimatedPose& p : poses.drain()) trajectory.addEstimatedPose(p.timestampNs, p.pose);
    if (auto latest = frames.latest(); latest && (!current || latest->version != current->version)) {
      current = std::move(latest);
      upload(before, current->before.view());
      upload(after, current->after.view());
    }
    const ViewerFrame* frame = current.get();
    const TrackingOverlay* overlay = frame != nullptr && frame->overlay ? &*frame->overlay : nullptr;

    if (ImGui::BeginMainMenuBar()) {
      if (frame != nullptr) {
        ImGui::TextUnformatted(
            std::format("frame {} / {}   t = {} ns", frame->index + 1, frame->count, frame->timestampNs).c_str());
        ImGui::Separator();
      }
      ImGui::Checkbox("Row lines", &controls.rowLines);
      if (overlay != nullptr) {
        ImGui::Checkbox("Keypoints", &controls.keypoints);
        ImGui::Checkbox("Matches", &controls.matches);
        ImGui::Checkbox("Map points", &controls.mapPoints);
      }
      ImGui::Checkbox("Plots", &controls.showPlots);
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
      if (ImGui::IsKeyPressed(ImGuiKey_Space, false)) gate.step();
      if (ImGui::IsKeyPressed(ImGuiKey_P, false)) gate.toggle();
      if (ImGui::IsKeyPressed(ImGuiKey_Escape, false)) quit = true;
    }

    const glviz::ImageOptions options{.rowLineStep = controls.rowLines ? controls.lineStep : 0};
    if (ImGui::Begin(kBeforeWindow)) {
      if (!before.empty()) glviz::image(before, options);
    }
    ImGui::End();
    if (ImGui::Begin(kAfterWindow)) {
      if (!after.empty()) {
        const glviz::ImageTransform t = glviz::image(after, options);
        if (overlay != nullptr && t.valid) drawImageOverlay(t, after.width(), *overlay, controls);
      }
    }
    ImGui::End();
    if (overlay != nullptr) {
      drawStats(overlay->stats);
      drawTrajectory(overlay->trajectory);
    }
    const std::shared_ptr<const MapSnapshot> snapshot = mapSource != nullptr ? mapSource->latest() : nullptr;
    drawMap(map, camera, controls, cloud, overlay, snapshot.get(), trajectory);
    drawMapOptions(controls, cloud, map.uploadCount(), snapshot.get(), trajectory);
    drawPlots(controls, history);
    drawPlayback(gate, frame);

    window.endFrame();
    if (quit) break;
  }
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

void Viewer::run(PlaybackGate& gate, const SnapshotBuffer<ViewerFrame>& frames, EventQueue<EstimatedPose>& poses,
                 EventQueue<FrameStats>& stats) {
  runWindow(window_, before_, after_, map_, cloud_, camera_, controls_, trajectory_, history_, gate, frames, poses,
            stats, mapSource_);
}

}  // namespace orb::viewer

#include "viewer/panels.hpp"

#include "viewer/imgui_theme.hpp"
#include "viewer/theme.hpp"

#include <imgui.h>
#include <imgui_internal.h>  // DockBuilder*

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <format>
#include <string>
#include <utility>

namespace orb::viewer {
namespace {

constexpr float kPanelWidth = 380.0F;  ///< First-use size of a floating panel at 100 % DPI scale.

void firstUseSize(float width, float height) {
  ImGui::SetNextWindowSize({width * uiScale(), height * uiScale()}, ImGuiCond_FirstUseEver);
}

ImVec4 textColour() { return ImGui::GetStyleColorVec4(ImGuiCol_Text); }

const char* eventName(EventKind kind) {
  switch (kind) {
    case EventKind::initialized:
      return "initialized";
    case EventKind::lost:
      return "lost";
    case EventKind::recovered:
      break;
  }
  return "recovered";
}

theme::Health eventHealth(EventKind kind) {
  switch (kind) {
    case EventKind::initialized:
      return theme::Health::good;
    case EventKind::lost:
      return theme::Health::bad;
    case EventKind::recovered:
      break;
  }
  return theme::Health::warn;
}

/// Row of "label value" with the value coloured.
void statusRow(const char* label, const std::string& value, const ImVec4& colour) {
  ImGui::TableNextRow();
  ImGui::TableSetColumnIndex(0);
  ImGui::TextUnformatted(label);
  ImGui::TableSetColumnIndex(1);
  ImGui::TextColored(colour, "%s", value.c_str());
}

struct SpeedPreset final {
  const char* label;
  double factor;  ///< Multiple of real time; 0 = unlimited.
};
constexpr std::array<SpeedPreset, 6> kSpeeds{{{.label = "0.25x real time", .factor = 0.25},
                                              {.label = "0.5x real time", .factor = 0.5},
                                              {.label = "1x real time", .factor = 1.0},
                                              {.label = "2x real time", .factor = 2.0},
                                              {.label = "4x real time", .factor = 4.0},
                                              {.label = "Max (no limit)", .factor = 0.0}}};

/// The preset whose frame rate cap equals `fps` (0 = unlimited), or -1.
int presetOf(double fps) {
  for (std::size_t i = 0; i < kSpeeds.size(); ++i) {
    const double presetFps = kSpeeds[i].factor * theme::kSensorRateHz;
    if (std::abs(presetFps - fps) < 1e-6) return static_cast<int>(i);
  }
  return -1;
}

void menuToggle(const char* label, bool* flag) { ImGui::MenuItem(label, nullptr, flag); }

}  // namespace

MenuActions drawMenuBar(ViewerControls& controls, bool hasOverlay) {
  MenuActions actions;
  if (!ImGui::BeginMainMenuBar()) return actions;
  if (ImGui::BeginMenu("File")) {
    if (ImGui::MenuItem("Quit", "Esc")) actions.quit = true;
    ImGui::EndMenu();
  }
  if (ImGui::BeginMenu("View")) {
    ImGui::SeparatorText("Panels");
    menuToggle(kStatusWindow, &controls.showStatus);
    menuToggle(kEventsWindow, &controls.showEvents);
    menuToggle("Plots", &controls.showPlots);
    menuToggle("Trajectory", &controls.showTrajectory);
    menuToggle(kDisplayWindow, &controls.showDisplay);
    menuToggle(kPlaybackWindow, &controls.showPlayback);
    menuToggle("Before rectification", &controls.showBefore);
    menuToggle("After rectification", &controls.showAfter);
    ImGui::SeparatorText("Window");
    if (ImGui::BeginMenu("UI scale")) {
      constexpr std::array<float, 6> kScales{0.0F, 0.75F, 1.0F, 1.25F, 1.5F, 2.0F};
      for (const float scale : kScales) {
        const std::string label = scale <= 0.0F ? "Automatic" : std::format("{:.0f} %", scale * 100.0F);
        if (ImGui::MenuItem(label.c_str(), nullptr, controls.uiScale == scale)) controls.uiScale = scale;
      }
      ImGui::EndMenu();
    }
    if (ImGui::MenuItem("Reset layout")) actions.resetLayout = true;
    ImGui::MenuItem("Help", "F1 / ?", &controls.showHelp);
    ImGui::EndMenu();
  }
  if (ImGui::BeginMenu("Image")) {
    ImGui::MenuItem("Row lines", nullptr, &controls.rowLines);
    ImGui::SetNextItemWidth(160.0F * uiScale());
    ImGui::SliderInt("row line spacing [px]", &controls.lineStep, 2, 100);
    ImGui::SetItemTooltip("Rectification check: after rectification the same point has the same row in both images.");
    ImGui::Separator();
    ImGui::BeginDisabled(!hasOverlay);
    ImGui::MenuItem("Keypoints", nullptr, &controls.keypoints);
    ImGui::MenuItem("Matches", nullptr, &controls.matches);
    ImGui::MenuItem("Projected map points", nullptr, &controls.mapPoints);
    ImGui::EndDisabled();
    ImGui::EndMenu();
  }
  ImGui::EndMainMenuBar();
  return actions;
}

void drawStatusDetails(ViewerControls& controls, const OverlayStats* overlay) {
  if (!controls.showStatus) return;
  firstUseSize(kPanelWidth, 200.0F);
  if (ImGui::Begin(kStatusWindow, &controls.showStatus)) {
    if (overlay == nullptr) {
      ImGui::TextWrapped("Tracking numbers appear when the app runs with --track.");
    } else if (ImGui::BeginTable("status", 2, ImGuiTableFlags_SizingStretchProp)) {
      const OverlayStats& s = *overlay;
      statusRow("state", s.state, textColour());
      statusRow("keypoints L / R", std::format("{} / {}", s.keypointsLeft, s.keypointsRight), textColour());
      statusRow("stereo matches", std::to_string(s.stereoMatches), textColour());
      statusRow("map matches", std::to_string(s.numMatches), textColour());
      const bool noPose = s.numInliers == 0 && s.numMatches == 0;  // map creation frame: no pose optimisation
      statusRow("pose inliers", std::to_string(s.numInliers),
                healthVec4(noPose ? theme::Health::idle : theme::inlierHealth(s.numInliers)));
      statusRow("lost frames", std::to_string(s.lostCount),
                s.lostCount > 0 ? healthVec4(theme::Health::warn) : textColour());
      statusRow("buildFrame", std::format("{:.1f} ms", s.buildMs), textColour());
      statusRow("track", std::format("{:.1f} ms", s.trackMs), textColour());
      statusRow(std::format("total (budget {:.0f})", theme::kFrameBudgetMs).c_str(),
                std::format("{:.1f} ms", s.buildMs + s.trackMs),
                healthVec4(theme::frameTimeHealth(s.buildMs + s.trackMs)));
      ImGui::EndTable();
    }
  }
  ImGui::End();
}

void drawEventsPanel(ViewerControls& controls, const EventLog& log) {
  if (!controls.showEvents) return;
  firstUseSize(kPanelWidth, 220.0F);
  if (ImGui::Begin(kEventsWindow, &controls.showEvents)) {
    for (const EventKind kind : {EventKind::initialized, EventKind::lost, EventKind::recovered}) {
      bool on = (controls.eventFilter & eventBit(kind)) != 0U;
      ImGui::PushStyleColor(ImGuiCol_Text, healthVec4(eventHealth(kind)));
      if (ImGui::Checkbox(eventName(kind), &on)) controls.eventFilter ^= eventBit(kind);
      ImGui::PopStyleColor();
      ImGui::SameLine();
    }
    ImGui::NewLine();
    ImGui::Separator();
    if (!log.statsSeen()) {
      ImGui::TextWrapped("Events are recorded when the app runs with --track.");
    } else if (log.events().empty()) {
      ImGui::TextWrapped("No events yet: the tracker has not initialized.");
    } else {
      const std::vector<TrackEvent> events = log.newestFirst(controls.eventFilter);
      if (events.empty()) ImGui::TextDisabled("(every kind is filtered out)");
      for (const TrackEvent& e : events) {
        std::string text = std::format("frame {:>5}  {:>7.1f} s  {}", e.frameIndex + 1, e.seconds, eventName(e.kind));
        if (e.kind == EventKind::recovered) text += std::format(" ({} lost)", e.lostFrames);
        ImGui::TextColored(healthVec4(eventHealth(e.kind)), "%s", text.c_str());
      }
    }
  }
  ImGui::End();
}

void drawDisplayPanel(ViewerControls& controls, const MapCloud& cloud, std::uint64_t uploads,
                      const MapSnapshot* snapshot, const TrajectoryView& trajectory) {
  if (!controls.showDisplay) return;
  firstUseSize(kPanelWidth, 300.0F);
  if (ImGui::Begin(kDisplayWindow, &controls.showDisplay)) {
    if (ImGui::CollapsingHeader("Map points", ImGuiTreeNodeFlags_DefaultOpen)) {
      constexpr std::array<const char*, 2> kModes{"all", "local (in view)"};
      int mode = static_cast<int>(controls.mapColorMode);
      if (ImGui::Combo("colour", &mode, kModes.data(), static_cast<int>(kModes.size()))) {
        controls.mapColorMode = static_cast<MapColorMode>(mode);
      }
      ImGui::SliderFloat("point size", &controls.mapPointSize, 1.0F, 8.0F, "%.1f px");
    }
    if (ImGui::CollapsingHeader("Keyframes", ImGuiTreeNodeFlags_DefaultOpen)) {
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
        ImGui::TextWrapped("Keyframes appear once the map publishes snapshots.");
      }
    }
    if (ImGui::CollapsingHeader("Trajectories", ImGuiTreeNodeFlags_DefaultOpen)) {
      ImGui::Checkbox("estimated", &controls.estimatedTrajectory);
      ImGui::SameLine();
      ImGui::Checkbox("ground truth", &controls.groundTruthTrajectory);
      ImGui::Text("ATE: %s", trajectory.hasGroundTruth() ? trajectory.ateText().c_str() : "n/a (no ground truth)");
    }
    if (ImGui::CollapsingHeader("Diagnostics")) {
      ImGui::Text("%zu points, %llu uploads", cloud.vertices.size(), static_cast<unsigned long long>(uploads));
      ImGui::Text("map panel %.2f ms (avg %.2f), colour %.2f ms", cloud.drawMs, cloud.smoothDrawMs, cloud.colorMs);
      ImGui::TextDisabled("Cost of the viewer itself, not of SLAM.");
    }
  }
  ImGui::End();
}

void drawPlaybackPanel(ViewerControls& controls, PlaybackGate& gate, const StatusBarInput& status) {
  if (!controls.showPlayback) return;
  firstUseSize(kPanelWidth, 170.0F);
  if (ImGui::Begin(kPlaybackWindow, &controls.showPlayback)) {
    const PlaybackGate::State state = gate.state();
    const float scale = uiScale();
    ImGui::BeginDisabled(state.finished);
    if (ImGui::Button(state.finished ? "Finished" : state.playing ? "Pause (P)" : "Play (P)")) gate.toggle();
    ImGui::EndDisabled();
    ImGui::SameLine();
    ImGui::BeginDisabled(state.playing || state.finished);
    if (ImGui::Button("Step (Space)")) gate.step();
    ImGui::EndDisabled();

    ImGui::BeginDisabled(state.playing || state.finished);
    ImGui::SetNextItemWidth(100.0F * scale);
    ImGui::InputInt("##stepCount", &controls.stepCount, 1, 10);
    controls.stepCount = std::clamp(controls.stepCount, 1, 1000);
    ImGui::SameLine();
    if (ImGui::Button("Step N")) {
      for (int i = 0; i < controls.stepCount; ++i) gate.step();
    }
    ImGui::EndDisabled();

    const int current = presetOf(state.speed);
    const std::string custom = std::format("custom ({:.1f} fps)", state.speed);
    ImGui::SetNextItemWidth(170.0F * scale);
    if (ImGui::BeginCombo("speed", current >= 0 ? kSpeeds[static_cast<std::size_t>(current)].label : custom.c_str())) {
      for (std::size_t i = 0; i < kSpeeds.size(); ++i) {
        if (ImGui::Selectable(kSpeeds[i].label, std::cmp_equal(i, current))) {
          gate.setSpeed(kSpeeds[i].factor * theme::kSensorRateHz);
        }
      }
      ImGui::EndCombo();
    }
    ImGui::SetItemTooltip(
        "Playback speed cap relative to the camera (20 frames/s = 1x). SLAM can be slower than the cap.");

    if (state.finished) {
      ImGui::TextColored(healthVec4(theme::Health::idle), "finished");
    } else if (state.playing) {
      ImGui::TextColored(healthVec4(theme::Health::good), "playing");
    } else {
      ImGui::TextColored(healthVec4(theme::Health::warn), "paused");
    }
    if (status.hasFrame) {
      ImGui::Text("frame %zu / %zu   %s", status.frameIndex + 1, status.frameCount,
                  formatSeconds(status.elapsedSeconds).c_str());
    }
  }
  ImGui::End();
}

void drawReplayPanel(ViewerControls& controls, ReplaySource& source) {
  if (!controls.showPlayback) return;
  firstUseSize(kPanelWidth, 220.0F);
  if (ImGui::Begin(kPlaybackWindow, &controls.showPlayback)) {
    const float scale = uiScale();
    const bool atStart = source.index() == 0;
    const bool atEnd = source.index() + 1 >= source.count();
    if (ImGui::Button(source.playing() ? "Pause (P)" : "Play (P)")) source.togglePlaying();
    ImGui::SameLine();
    ImGui::BeginDisabled(atStart);
    if (ImGui::Button("Back (Left)")) source.step(-1);
    ImGui::EndDisabled();
    ImGui::SameLine();
    ImGui::BeginDisabled(atEnd);
    if (ImGui::Button("Step (Space)")) source.step(1);
    ImGui::EndDisabled();

    ImGui::SetNextItemWidth(100.0F * scale);
    ImGui::InputInt("##stepCount", &controls.stepCount, 1, 10);
    controls.stepCount = std::clamp(controls.stepCount, 1, 1000);
    ImGui::SameLine();
    if (ImGui::Button("Back N")) source.step(-controls.stepCount);
    ImGui::SameLine();
    if (ImGui::Button("Step N")) source.step(controls.stepCount);

    int frame = static_cast<int>(source.index());
    ImGui::SetNextItemWidth(-1.0F);
    if (ImGui::SliderInt("##seek", &frame, 0, static_cast<int>(source.count()) - 1, "frame %d")) {
      source.seek(static_cast<std::size_t>(frame));
    }

    const int current = presetOf(source.fps());
    const std::string custom = std::format("custom ({:.1f} fps)", source.fps());
    ImGui::SetNextItemWidth(170.0F * scale);
    if (ImGui::BeginCombo("speed", current >= 0 ? kSpeeds[static_cast<std::size_t>(current)].label : custom.c_str())) {
      for (std::size_t i = 0; i < kSpeeds.size(); ++i) {
        if (ImGui::Selectable(kSpeeds[i].label, std::cmp_equal(i, current))) {
          source.setFps(kSpeeds[i].factor * theme::kSensorRateHz);
        }
      }
      ImGui::EndCombo();
    }
    ImGui::TextColored(healthVec4(source.playing() ? theme::Health::good : theme::Health::warn),
                       source.playing() ? "replay: playing" : "replay: paused");
    ImGui::TextDisabled("Recorded session: nothing is computed. Images are not stored.");
  }
  ImGui::End();
}

void drawHelpWindow(ViewerControls& controls) {
  if (!controls.showHelp) return;
  const ImGuiViewport* viewport = ImGui::GetMainViewport();
  ImGui::SetNextWindowPos({viewport->GetCenter().x, viewport->GetCenter().y}, ImGuiCond_Appearing, {0.5F, 0.5F});
  if (ImGui::Begin(kHelpWindow, &controls.showHelp,
                   ImGuiWindowFlags_AlwaysAutoResize | ImGuiWindowFlags_NoDocking | ImGuiWindowFlags_NoSavedSettings)) {
    ImGui::SeparatorText("Keyboard");
    if (ImGui::BeginTable("keys", 2, ImGuiTableFlags_SizingFixedFit)) {
      constexpr std::array<std::array<const char*, 2>, 4> kKeys{{{"P", "play / pause"},
                                                                 {"Space", "step one frame (while paused)"},
                                                                 {"Esc", "close this help, otherwise quit"},
                                                                 {"F1 or ?", "show / hide this help"}}};
      for (const auto& [key, action] : kKeys) {
        ImGui::TableNextRow();
        ImGui::TableSetColumnIndex(0);
        ImGui::TextColored(toVec4(theme::kWarn), "%s", key);
        ImGui::TableSetColumnIndex(1);
        ImGui::TextUnformatted(action);
      }
      ImGui::EndTable();
    }
    ImGui::TextDisabled("Keys are ignored while a text field or slider has focus.");
    ImGui::SeparatorText("Map panel (3D)");
    if (ImGui::BeginTable("mouse", 2, ImGuiTableFlags_SizingFixedFit)) {
      constexpr std::array<std::array<const char*, 2>, 4> kMouse{{{"left drag", "orbit around the target"},
                                                                  {"right or middle drag", "pan"},
                                                                  {"wheel", "zoom"},
                                                                  {"Follow", "keeps the target on the camera"}}};
      for (const auto& [key, action] : kMouse) {
        ImGui::TableNextRow();
        ImGui::TableSetColumnIndex(0);
        ImGui::TextColored(toVec4(theme::kWarn), "%s", key);
        ImGui::TableSetColumnIndex(1);
        ImGui::TextUnformatted(action);
      }
      ImGui::EndTable();
    }
    ImGui::SeparatorText("Reading the colours");
    ImGui::TextColored(healthVec4(theme::Health::good), "green");
    ImGui::SameLine();
    ImGui::TextUnformatted("healthy");
    ImGui::SameLine();
    ImGui::TextColored(healthVec4(theme::Health::warn), "amber");
    ImGui::SameLine();
    ImGui::TextUnformatted("weak or slower than real time");
    ImGui::SameLine();
    ImGui::TextColored(healthVec4(theme::Health::bad), "red");
    ImGui::SameLine();
    ImGui::TextUnformatted("lost");
  }
  ImGui::End();
}

void applyDefaultLayout(ImGuiID dockSpaceId, const ForeignWindows& foreign) {
  const ImGuiViewport* viewport = ImGui::GetMainViewport();
  ImGui::DockBuilderRemoveNode(dockSpaceId);
  ImGui::DockBuilderAddNode(dockSpaceId, ImGuiDockNodeFlags_DockSpace);
  ImGui::DockBuilderSetNodeSize(dockSpaceId, viewport->WorkSize);

  ImGuiID right = 0;
  ImGuiID left = 0;
  ImGui::DockBuilderSplitNode(dockSpaceId, ImGuiDir_Right, 0.36F, &right, &left);

  ImGuiID leftBottom = 0;
  ImGuiID leftTop = 0;
  ImGui::DockBuilderSplitNode(left, ImGuiDir_Down, 0.33F, &leftBottom, &leftTop);
  ImGuiID after = 0;
  ImGuiID before = 0;
  ImGui::DockBuilderSplitNode(leftTop, ImGuiDir_Down, 0.5F, &after, &before);
  ImGui::DockBuilderDockWindow(kBeforeWindow, before);
  ImGui::DockBuilderDockWindow(kAfterWindow, after);

  ImGuiID playback = 0;
  ImGuiID bottomRest = 0;
  ImGui::DockBuilderSplitNode(leftBottom, ImGuiDir_Left, 0.30F, &playback, &bottomRest);
  ImGuiID status = 0;
  ImGuiID tabs = 0;
  ImGui::DockBuilderSplitNode(bottomRest, ImGuiDir_Left, 0.40F, &status, &tabs);
  ImGui::DockBuilderDockWindow(kPlaybackWindow, playback);
  ImGui::DockBuilderDockWindow(kStatusWindow, status);
  ImGui::DockBuilderDockWindow(kEventsWindow, tabs);
  ImGui::DockBuilderDockWindow(kDisplayWindow, tabs);

  ImGuiID rightBottom = 0;
  ImGuiID map = 0;
  ImGui::DockBuilderSplitNode(right, ImGuiDir_Down, 0.62F, &rightBottom, &map);
  ImGuiID plots = 0;
  ImGuiID trajectory = 0;
  ImGui::DockBuilderSplitNode(rightBottom, ImGuiDir_Down, 0.45F, &plots, &trajectory);
  ImGui::DockBuilderDockWindow(foreign.map, map);
  ImGui::DockBuilderDockWindow(foreign.trajectory, trajectory);
  ImGui::DockBuilderDockWindow(foreign.plots, plots);
  ImGui::DockBuilderFinish(dockSpaceId);
}

void UiScaler::update(const ViewerControls& controls) {
  ImGuiStyle& style = ImGui::GetStyle();
  if (!hasBase_) {
    base_ = style;
    hasBase_ = true;
  }
  float requested = controls.uiScale;
  if (requested <= 0.0F) requested = base_.FontScaleDpi < 1.1F ? 1.25F : 1.0F;  // automatic
  if (requested == applied_) return;
  style = base_;
  style.ScaleAllSizes(requested);
  style.FontScaleDpi = base_.FontScaleDpi * requested;
  applied_ = requested;
}

}  // namespace orb::viewer

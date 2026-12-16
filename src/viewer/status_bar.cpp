#include "viewer/status_bar.hpp"

#include "viewer/imgui_theme.hpp"
#include "viewer/theme.hpp"

#include <imgui.h>
#include <imgui_internal.h>  // BeginViewportSideBar

#include <algorithm>
#include <cstddef>
#include <format>
#include <string>

namespace orb::viewer {
namespace {

constexpr const char* kStatusBarWindow = "##StatusBar";

/// Text in `colour` with a tooltip. The next item continues on the same line.
void item(const std::string& text, const ImVec4& colour, const char* tooltip) {
  ImGui::TextColored(colour, "%s", text.c_str());
  if (ImGui::IsItemHovered()) ImGui::SetTooltip("%s", tooltip);
  ImGui::SameLine();
}

void separator() {
  ImGui::TextDisabled("|");
  ImGui::SameLine();
}

const char* statusTooltip(TrackStatus status) {
  switch (status) {
    case TrackStatus::ok:
      return "Tracker state of this frame: the camera pose was estimated with enough inliers.";
    case TrackStatus::lost:
      return "Tracking lost: fewer than 30 pose inliers (50 right after a relocalization). SLAM tries to relocalize "
             "against the map.";
    case TrackStatus::notInitialized:
      break;
  }
  return "Waiting for a stereo frame with enough depth points to create the initial map.";
}

/// Coloured dot and state label; while lost the label counts the frames lost in a row.
void drawBadge(const StatusBarInput& in) {
  const TrackStatus status = in.stats->status;
  const ImVec4 colour = healthVec4(theme::statusHealth(status));
  std::string label = theme::statusLabel(status);
  if (status == TrackStatus::lost) {
    const auto span = in.model->log.spanAt(in.frameIndex);
    if (span) label += std::format(" ({} in a row)", in.frameIndex - span->first + 1);
  }
  const float radius = ImGui::GetFontSize() * 0.32F;
  const ImVec2 origin = ImGui::GetCursorScreenPos();
  ImGui::GetWindowDrawList()->AddCircleFilled({origin.x + radius, origin.y + ImGui::GetTextLineHeight() * 0.5F}, radius,
                                              ImGui::ColorConvertFloat4ToU32(colour));
  ImGui::Dummy({radius * 2.0F, ImGui::GetTextLineHeight()});
  ImGui::SameLine();
  item(label, colour, statusTooltip(status));
}

/// Progress bar over the sequence with a red tick per lost span.
void drawProgress(const StatusBarInput& in) {
  const float width = 160.0F * uiScale();
  ImGui::ProgressBar(progressFraction(in.frameIndex, in.frameCount), {width, ImGui::GetTextLineHeight()}, "");
  const ImVec2 lo = ImGui::GetItemRectMin();
  const ImVec2 hi = ImGui::GetItemRectMax();
  if (in.model != nullptr && in.frameCount > 0) {
    ImDrawList* draw = ImGui::GetWindowDrawList();
    const auto count = static_cast<float>(in.frameCount);
    const float minTick = 2.0F * uiScale();
    for (const LostSpan& span : in.model->log.lostSpans()) {
      const float x0 = lo.x + (hi.x - lo.x) * static_cast<float>(span.first) / count;
      const float x1 = lo.x + (hi.x - lo.x) * static_cast<float>(span.last + 1) / count;
      draw->AddRectFilled({x0, lo.y}, {std::max(x1, x0 + minTick), hi.y}, toU32(theme::kBad));
    }
  }
  if (ImGui::IsItemHovered()) {
    ImGui::SetTooltip("Position in the sequence. Red ticks: frames where tracking was lost.");
  }
  ImGui::SameLine();
}

}  // namespace

void drawStatusBar(const StatusBarInput& in) {
  ImGuiViewport* viewport = ImGui::GetMainViewport();
  const float scale = uiScale();
  const ImVec2 padding{8.0F * scale, 4.0F * scale};
  const float height = ImGui::GetFrameHeight() + 2.0F * padding.y;
  ImGui::PushStyleVar(ImGuiStyleVar_WindowPadding, padding);
  ImGui::PushStyleVar(ImGuiStyleVar_ItemSpacing, {8.0F * scale, ImGui::GetStyle().ItemSpacing.y});
  const bool open = ImGui::BeginViewportSideBar(
      kStatusBarWindow, viewport, ImGuiDir_Up, height,
      ImGuiWindowFlags_NoScrollbar | ImGuiWindowFlags_NoSavedSettings | ImGuiWindowFlags_NoFocusOnAppearing);
  if (open) {
    ImGui::AlignTextToFramePadding();
    const bool tracking = in.stats != nullptr && in.model != nullptr;
    if (!in.hasFrame) {
      ImGui::TextDisabled("waiting for the first frame (press P or Space)");
    } else {
      if (tracking) {
        drawBadge(in);
        separator();
      }
      item(std::format("frame {}/{}", in.frameIndex + 1, in.frameCount), ImGui::GetStyleColorVec4(ImGuiCol_Text),
           std::format("Frame on screen / frames in the run.\nRaw EuRoC timestamp: {} ns", in.timestampNs).c_str());
      drawProgress(in);
      item(formatSeconds(in.elapsedSeconds), ImGui::GetStyleColorVec4(ImGuiCol_Text),
           "Sequence time since the first frame (from the image timestamps).");
      if (tracking) {
        const FrameStats& s = *in.stats;
        if (in.model->rate.valid()) {
          separator();
          item(formatRate(in.model->rate), healthVec4(theme::frameTimeHealth(in.model->rate.smoothMs())),
               "How fast SLAM computes frames (feature extraction + tracking), smoothed. 20 fps or more keeps up "
               "with the 20 Hz camera. This is the compute speed, not the playback speed.");
        }
        separator();
        // The first frame builds the map from stereo and optimises no pose: 0 inliers there is not a failure.
        const bool initialFrame = s.status == TrackStatus::ok && s.inliers == 0;
        item(std::format("inliers {}", s.inliers),
             initialFrame ? healthVec4(theme::Health::idle) : healthVec4(theme::inlierHealth(s.inliers)),
             "Pose inliers after optimisation. Below 30 the frame is lost, below 100 tracking is weak. "
             "The first frame (map creation from stereo) has none.");
        separator();
        item(std::format("map matches {}", s.mapMatches), ImGui::GetStyleColorVec4(ImGuiCol_Text),
             "Map points matched to this frame (before the pose optimisation drops outliers).");
        separator();
        item(std::format("lost {}", s.lostCount),
             s.lostCount > 0 ? healthVec4(theme::Health::warn) : ImGui::GetStyleColorVec4(ImGuiCol_Text),
             "Frames not tracked so far in this run (cumulative).");
        if (in.ateRmse) {
          separator();
          item(std::format("ATE {:.3f} m", *in.ateRmse), ImGui::GetStyleColorVec4(ImGuiCol_Text),
               "Live absolute trajectory error (RMSE) of the estimate against the ground truth, after an SE3 "
               "alignment.");
        }
        if (in.keyFrames) {
          separator();
          item(std::format("keyframes {}", *in.keyFrames), ImGui::GetStyleColorVec4(ImGuiCol_Text),
               "Keyframes in the map (from the latest map snapshot).");
        }
        if (in.mapPoints) {
          item(std::format("map points {}", *in.mapPoints), ImGui::GetStyleColorVec4(ImGuiCol_Text),
               "Map points in the map (from the latest map snapshot).");
        }
      }
    }
  }
  ImGui::End();
  ImGui::PopStyleVar(2);
}

}  // namespace orb::viewer

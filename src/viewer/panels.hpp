#pragma once

#include "core/playback_gate.hpp"
#include "core/snapshot.hpp"
#include "viewer/event_log.hpp"
#include "viewer/overlay.hpp"
#include "viewer/replay_source.hpp"
#include "viewer/status_bar.hpp"
#include "viewer/trajectory.hpp"
#include "viewer/viewer.hpp"

#include <imgui.h>

#include <cstdint>

/// The panels of the viewer that show status, events, display options and playback, plus the menu bar, the help
/// window, the UI scale and the default dock layout. Everything is drawn on the window thread.
namespace orb::viewer {

inline constexpr const char* kBeforeWindow = "Before rectification (left | right)";
inline constexpr const char* kAfterWindow = "After rectification (left | right)";
inline constexpr const char* kStatusWindow = "Status";
inline constexpr const char* kEventsWindow = "Events";
inline constexpr const char* kDisplayWindow = "Display";
inline constexpr const char* kPlaybackWindow = "Playback";
/// ID string of the glviz dock space (the name glviz passes to `ImGui::GetID`).
inline constexpr const char* kGlvizDockSpace = "glviz.dockspace";
inline constexpr const char* kHelpWindow = "Help: keys and mouse";

/// Window names of the panels another part of the viewer draws; the default layout docks them by name.
struct ForeignWindows final {
  const char* map = "Map";
  const char* trajectory = "Trajectory (top-down x/z)";
  const char* plots = "Stats plots";
};

struct MenuActions final {
  bool quit = false;
  bool resetLayout = false;
};

/// File, View and Image menus. The Image items that need tracking are disabled without `hasOverlay`.
[[nodiscard]] MenuActions drawMenuBar(ViewerControls& controls, bool hasOverlay);

/// "Status": the numbers of the frame on screen, coloured by health. `overlay` is null without --track.
void drawStatusDetails(ViewerControls& controls, const OverlayStats* overlay);

/// "Events": tracker state transitions, newest first, filterable by kind.
void drawEventsPanel(ViewerControls& controls, const EventLog& log);

/// "Display": what the Map and image panels draw, in sections; viewer internals under "Diagnostics".
void drawDisplayPanel(ViewerControls& controls, const MapCloud& cloud, std::uint64_t uploads,
                      const MapSnapshot* snapshot, const TrajectoryView& trajectory);

/// "Playback": Play / Pause, Step, Step N, speed relative to real time. Only the gate is touched.
void drawPlaybackPanel(ViewerControls& controls, PlaybackGate& gate, const StatusBarInput& status);

/// The Playback panel of a replay: play / pause, back / step, step N, a seek slider and the speed. Moves `source`.
void drawReplayPanel(ViewerControls& controls, ReplaySource& source);

/// The keyboard and mouse help window (closes with its X, F1 or ?).
void drawHelpWindow(ViewerControls& controls);

/// Docks the panels into the default layout (images top left, status strip bottom left, map, trajectory and plots on
/// the right) in the dock space `dockSpaceId` (the glviz one).
void applyDefaultLayout(ImGuiID dockSpaceId, const ForeignWindows& foreign);

/// Scales the ImGui style and fonts by `controls.uiScale` (0 = automatic: 1.25 on a 100 % display, else 1) relative
/// to the style found on the first call. Cheap when nothing changed. Keep one instance per window loop.
class UiScaler final {
 public:
  void update(const ViewerControls& controls);

 private:
  ImGuiStyle base_;
  float applied_ = 0.0F;
  bool hasBase_ = false;
};

}  // namespace orb::viewer

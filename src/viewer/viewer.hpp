#pragma once

#include "core/event_queue.hpp"
#include "core/playback_gate.hpp"
#include "core/snapshot.hpp"
#include "core/snapshot_buffer.hpp"
#include "viewer/event_log.hpp"
#include "viewer/map_lines.hpp"
#include "viewer/orbit_camera.hpp"
#include "viewer/overlay.hpp"
#include "viewer/replay_source.hpp"
#include "viewer/stats_history.hpp"
#include "viewer/status_model.hpp"
#include "viewer/trajectory.hpp"
#include "viewer/viewer_frame.hpp"

#include <glviz/scene_view.hpp>
#include <glviz/texture.hpp>
#include <glviz/window.hpp>

#include <cstddef>
#include <cstdint>
#include <expected>
#include <memory>
#include <string>
#include <utility>
#include <vector>

namespace orb::viewer {

/// Viewer state that lives across frames.
struct ViewerControls final {
  bool rowLines = false;  ///< A rectification check, not a SLAM status: off by default.
  int lineStep = 20;
  bool keypoints = true;
  bool matches = true;
  bool mapPoints = true;
  bool followCamera = false;
  bool showPlots = true;  ///< The "Stats plots" panel.
  bool estimatedTrajectory = true;
  bool groundTruthTrajectory = true;
  MapColorMode mapColorMode = MapColorMode::all;
  float mapPointSize = 2.0F;  ///< In pixels at 100 % DPI scale.
  /// Frustums, covisibility and spanning-tree edges (need a MapSnapshot). Like the original viewer: only strong
  /// covisibility edges (100 shared points), plus the spanning tree. All edges would hide the map.
  MapLineOptions mapLines{.tree = true, .minWeight = 100.0F};

  // Panel visibility (View menu), event filter, playback and UI scale.
  bool showStatus = true;
  bool showEvents = true;
  bool showDisplay = true;
  bool showPlayback = true;
  bool showTrajectory = true;
  bool showBefore = true;
  bool showAfter = true;
  bool showHelp = false;
  unsigned eventFilter = kAllEvents;  ///< Bits of `eventBit`: which kinds the Events panel lists.
  int stepCount = 10;                 ///< "Step N" button.
  float uiScale = 0.0F;               ///< 0 = automatic (see `UiScaler`).
  // Added by the visual-encoding work (Map panel toolbar).
  bool showGrid = true;  ///< Floor grid (1 m cells) in the Map panel.
};

/// The map points as GPU vertices, rebuilt only when the overlay versions or the colour mode change; plus the CPU time
/// of the last map panel frame (for the Map options panel).
struct MapCloud final {
  std::vector<glviz::ColorVertex> vertices;
  std::uint64_t version = 0;  ///< Passed to glviz as `pointsVersion`: grows with every rebuild.
  std::uint64_t builtMapVersion = 0;
  std::uint64_t builtInViewVersion = 0;
  MapColorMode builtMode = MapColorMode::all;
  double colorMs = 0.0;  ///< Last rebuild (0 when the frame needed none).
  double drawMs = 0.0;   ///< Whole map panel: rebuild, upload (when needed) and render.
  double smoothDrawMs = 0.0;
  // Mouse state of the Map panel as of the last frame (the camera input is applied before the next render).
  bool hovered = false;
  bool active = false;
  float panelHeight = 0.0F;  ///< [px]
};

/// The window, its textures and the controls. The window is declared first so that it is destroyed last:
/// the textures need the GL context while they are destroyed.
class Viewer final {
 public:
  /// Opens the window. `layoutPath` is the ImGui layout file (empty = not saved).
  /// `sequenceName` goes into the window title.
  [[nodiscard]] static std::expected<std::unique_ptr<Viewer>, std::string> create(const std::string& layoutPath,
                                                                                  int lineStep,
                                                                                  const std::string& sequenceName);

  /// Runs the window loop on the calling thread, which must be the one that called `create` (GLFW and GL are used
  /// only here). Returns when the user quits (Esc, the Quit button or closing the window).
  ///  - `frames`: the newest frame the worker published. Textures are uploaded here, from the immutable copy.
  ///  - `poses`: tracked poses, drained once per UI frame into the trajectory view.
  ///  - `stats`: one entry per tracked frame (none lost), drained once per UI frame into the plot history.
  ///  - `gate`: the Playback panel and the P / Space keys drive it; the worker waits on it.
  /// The worker thread must not call anything else of the Viewer. Nothing is held locked while drawing.
  void run(PlaybackGate& gate, const SnapshotBuffer<ViewerFrame>& frames, EventQueue<EstimatedPose>& poses,
           EventQueue<FrameStats>& stats);

  /// Replays a recorded session on the calling thread (the one that called `create`), with no worker and no SLAM: the
  /// Playback panel seeks in `source` (also backwards) and the panels show the recorded numbers up to the current
  /// frame. Images are not recorded, so the image panels say so. Returns when the user quits.
  void runReplay(ReplaySource& source);

  /// Where the Map panel reads keyframes and edges from (not owned, must outlive the Viewer; null = none). The viewer
  /// takes the newest snapshot once per frame and holds no lock while drawing. No snapshot: no frustums or edges.
  void setMapSource(const SnapshotBuffer<MapSnapshot>* source) { mapSource_ = source; }

  /// Ground truth (sorted by time) and T_BS of cam0 for the trajectory polylines and the live ATE. Call before `run`.
  void setGroundTruth(std::vector<GroundTruthSample> groundTruth, const Sophus::SE3d& T_BS) {
    trajectory_.setGroundTruth(std::move(groundTruth), T_BS);
  }

  [[nodiscard]] const TrajectoryView& trajectory() const { return trajectory_; }

  [[nodiscard]] std::string glVersion() const { return window_.glVersion(); }

 private:
  Viewer(glviz::Window&& window, int lineStep, bool buildLayout)
      : window_(std::move(window)), buildLayout_(buildLayout) {
    controls_.lineStep = lineStep;
  }

  glviz::Window window_;
  glviz::Texture before_;
  glviz::Texture after_;
  glviz::SceneView map_;
  MapCloud cloud_;
  OrbitCamera camera_;
  ViewerControls controls_;
  TrajectoryView trajectory_;
  StatsHistory history_;
  StatusModel status_;
  bool buildLayout_ = true;  ///< No saved layout: dock the panels in the default arrangement on the first frame.
  const SnapshotBuffer<MapSnapshot>* mapSource_ = nullptr;
};

}  // namespace orb::viewer

#pragma once

#include "core/snapshot.hpp"
#include "core/snapshot_buffer.hpp"
#include "viewer/map_lines.hpp"
#include "viewer/orbit_camera.hpp"
#include "viewer/overlay.hpp"
#include "viewer/trajectory.hpp"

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
  bool playing = false;
  bool rowLines = true;
  int lineStep = 20;
  bool keypoints = true;
  bool matches = true;
  bool mapPoints = true;
  bool followCamera = false;
  bool estimatedTrajectory = true;
  bool groundTruthTrajectory = true;
  MapColorMode mapColorMode = MapColorMode::all;
  float mapPointSize = 2.0F;  ///< In pixels at 100 % DPI scale.
  MapLineOptions mapLines;    ///< Frustums, covisibility and spanning-tree edges (need a MapSnapshot).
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
};

/// The window, its textures and the controls. The window is declared first so that it is destroyed last:
/// the textures need the GL context while they are destroyed.
class Viewer final {
 public:
  /// Opens the window. `layoutPath` is the ImGui layout file (empty = not saved).
  [[nodiscard]] static std::expected<std::unique_ptr<Viewer>, std::string> create(const std::string& layoutPath,
                                                                                  int lineStep);

  /// Shows one frame: the raw and the rectified pair, each left | right side by side.
  /// `overlay` (optional) adds the tracking view: keypoints, matches, map points, stats and the top-down trajectory.
  /// Returns false when the user quits.
  [[nodiscard]] bool show(const glviz::ImageView& before, const glviz::ImageView& after, std::size_t index,
                          std::size_t count, std::int64_t timestampNs, const TrackingOverlay* overlay = nullptr);

  /// Where the Map panel reads keyframes and edges from (not owned, must outlive the Viewer; null = none). The viewer
  /// takes the newest snapshot once per frame and holds no lock while drawing. No snapshot: no frustums or edges.
  void setMapSource(const SnapshotBuffer<MapSnapshot>* source) { mapSource_ = source; }

  /// Ground truth (sorted by time) and T_BS of cam0 for the trajectory polylines and the live ATE.
  void setGroundTruth(std::vector<GroundTruthSample> groundTruth, const Sophus::SE3d& T_BS) {
    trajectory_.setGroundTruth(std::move(groundTruth), T_BS);
  }

  /// Adds one tracked camera pose T_W_C (cam0 frame, nanoseconds) to the estimated polyline and the ATE.
  void addEstimatedPose(std::int64_t timestampNs, const Sophus::SE3d& T_W_C) {
    trajectory_.addEstimatedPose(timestampNs, T_W_C);
  }

  [[nodiscard]] const TrajectoryView& trajectory() const { return trajectory_; }

  [[nodiscard]] std::string glVersion() const { return window_.glVersion(); }

 private:
  Viewer(glviz::Window&& window, int lineStep)
      : window_(std::move(window)), controls_{.lineStep = lineStep, .mapLines = {}} {}

  glviz::Window window_;
  glviz::Texture before_;
  glviz::Texture after_;
  glviz::SceneView map_;
  MapCloud cloud_;
  OrbitCamera camera_;
  ViewerControls controls_;
  TrajectoryView trajectory_;
  const SnapshotBuffer<MapSnapshot>* mapSource_ = nullptr;
};

}  // namespace orb::viewer

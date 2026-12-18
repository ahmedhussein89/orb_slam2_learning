/// @file
/// `ShowSession`: the app-side adapter between the SLAM pipeline and the optional glviz viewer window.
#pragma once

#include "core/playback_gate.hpp"
#include "io/euroc_groundtruth.hpp"
#include "io/euroc_loader.hpp"
#include "io/session_file.hpp"
#include "map/frame.hpp"
#include "map/map.hpp"
#include "tracking/tracker.hpp"

#include <opencv2/core.hpp>

#include <cstddef>
#include <cstdint>
#include <expected>
#include <memory>
#include <span>
#include <string>
#include <string_view>
#include <vector>

namespace orb::app {

/// Error message of `ShowSession::open` when the viewer is not compiled in.
inline constexpr std::string_view kNoViewerMessage =
    "--show needs the glviz viewer: configure with ORB_BUILD_VIEWER=ON and the vcpkg feature 'viewer'";

/// The --show window. Without the glviz viewer this is a stub that fails to open, so callers have no `#ifdef`.
///
/// Threads: the window (GLFW, GL, the Viewer) belongs to the thread that calls `open` and `runWindow` (the main
/// thread). The frame loop runs on a worker that only calls `addEstimatedPose`, `setTracking` and `publish`. Those hand
/// the data over as immutable copies (`SnapshotBuffer<ViewerFrame>`, `EventQueue<EstimatedPose>`); no GL object is
/// touched there.
class ShowSession final {
 public:
#ifdef ORB_HAVE_VIEWER
  /// True if the viewer is compiled in.
  static constexpr bool kAvailable = true;
#else
  /// True if the viewer is compiled in.
  static constexpr bool kAvailable = false;
#endif

  /// Creates the window. Call it on the thread that will run it.
  /// @param layoutPath ImGui layout file (UTF-8); empty = the layout is not saved.
  /// @param lineStep Row spacing of the check lines [px].
  /// @param sequenceName Name shown by the viewer.
  /// @return The session, or the error message (`kNoViewerMessage` without the viewer).
  [[nodiscard]] static std::expected<std::unique_ptr<ShowSession>, std::string> open(const std::string& layoutPath,
                                                                                     int lineStep,
                                                                                     const std::string& sequenceName);
  ~ShowSession();
  ShowSession(const ShowSession&) = delete;
  ShowSession& operator=(const ShowSession&) = delete;

  // ---- Main thread ----

  /// OpenGL version string of the window's context (empty without the viewer).
  [[nodiscard]] std::string glVersion() const;

  /// Sets the ground truth trajectory for the live ATE and the reference polyline.
  /// @param groundTruth Samples in the IMU body frame (EuRoC `state_groundtruth_estimate0`).
  /// @param tBS Body -> cam0 extrinsics (`T_BS` of `cam0/sensor.yaml`), to compare with the cam0-frame estimate.
  /// @pre Call before `runWindow` (the worker is not running yet).
  void setGroundTruth(std::vector<GroundTruthSample> groundTruth, const Sophus::SE3d& tBS);

  /// Runs the window until the user quits.
  /// @param gate Playback gate the window controls (Step / Play) and the worker waits on.
  void runWindow(PlaybackGate& gate);

  /// Replays recorded frames in the window, with no SLAM and no worker: the Playback panel seeks in them (also
  /// backwards) and the panels show the recorded numbers up to the current frame. Returns when the user quits.
  /// @pre Called instead of `runWindow`; at least one record.
  void runReplay(std::span<const SessionRecord> records);

  // ---- Worker thread ----

  /// One tracked pose T_wc (cam0 frame, the same as the --track trajectory): polyline and live ATE.
  /// @param timestampNs EuRoC timestamp [ns].
  /// @param tWC Camera -> world pose.
  void addEstimatedPose(std::int64_t timestampNs, const Sophus::SE3d& tWC);

  /// Hands the finished frame to the window: pixels and overlay are copied, the worker keeps nothing shared.
  /// @param raw Images as loaded.
  /// @param rectified Rectified images.
  /// @param index Zero-based frame index.
  /// @param count Total number of frames.
  /// @param timestampNs EuRoC timestamp [ns].
  void publish(const StereoImages& raw, const StereoImages& rectified, std::size_t index, std::size_t count,
               std::int64_t timestampNs);

  /// Converts the tracker output of this frame to the plain overlay of the viewer (the only place that knows both).
  /// Call it before `publish` of the same frame.
  /// @param map The tracker's map; the caller must hold its read lock (`SharedMap::read`) during the call.
  /// @param imageSize Size of the rectified images.
  /// @param buildMs Time of `buildFrame` [ms].
  /// @param trackMs Time of `Tracker::track` [ms].
  /// @param nLost Frames without a pose so far.
  /// @param frameIndex Zero-based frame index.
  void setTracking(const Frame& frame, const TrackingResult& result, const Map& map, cv::Size imageSize, double buildMs,
                   double trackMs, std::size_t nLost, std::size_t frameIndex);

 private:
  struct Impl;
  explicit ShowSession(std::unique_ptr<Impl> state);

  std::unique_ptr<Impl> impl;
};

}  // namespace orb::app

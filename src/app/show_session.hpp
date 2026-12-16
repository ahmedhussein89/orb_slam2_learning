#pragma once

#include "core/playback_gate.hpp"
#include "io/euroc_groundtruth.hpp"
#include "io/euroc_loader.hpp"
#include "map/frame.hpp"
#include "map/map.hpp"
#include "tracking/tracker.hpp"

#include <opencv2/core.hpp>

#include <cstddef>
#include <cstdint>
#include <expected>
#include <memory>
#include <string>
#include <string_view>
#include <vector>

namespace orb::app {

inline constexpr std::string_view kNoViewerMessage =
    "--show needs the glviz viewer: configure with ORB_BUILD_VIEWER=ON and the vcpkg feature 'viewer'";

/// The --show window. Without the glviz viewer this is a stub that fails to open, so callers have no #ifdef.
///
/// Threads: the window (GLFW, GL, the Viewer) belongs to the thread that calls `open` and `runWindow` (the main
/// thread). The frame loop runs on a worker that only calls `addEstimatedPose`, `setTracking` and `publish`. Those hand
/// the data over as immutable copies (`SnapshotBuffer<ViewerFrame>`, `EventQueue<EstimatedPose>`); no GL object is
/// touched there.
class ShowSession final {
 public:
#ifdef ORB_HAVE_VIEWER
  static constexpr bool kAvailable = true;
#else
  static constexpr bool kAvailable = false;
#endif

  [[nodiscard]] static std::expected<std::unique_ptr<ShowSession>, std::string> open(const std::string& layoutPath,
                                                                                     int lineStep,
                                                                                     const std::string& sequenceName);
  ~ShowSession();
  ShowSession(const ShowSession&) = delete;
  ShowSession& operator=(const ShowSession&) = delete;

  // ---- Main thread ----

  [[nodiscard]] std::string glVersion() const;

  /// Before `runWindow` (the worker is not running yet).
  void setGroundTruth(std::vector<GroundTruthSample> groundTruth, const Sophus::SE3d& tBS);

  /// Runs the window until the user quits.
  void runWindow(PlaybackGate& gate);

  // ---- Worker thread ----

  /// One tracked pose T_wc (cam0 frame, the same as the --track trajectory): polyline and live ATE.
  void addEstimatedPose(std::int64_t timestampNs, const Sophus::SE3d& tWC);

  /// Hands the finished frame to the window: pixels and overlay are copied, the worker keeps nothing shared.
  void publish(const StereoImages& raw, const StereoImages& rectified, std::size_t index, std::size_t count,
               std::int64_t timestampNs);

  /// Converts the tracker output of this frame to the plain overlay of the viewer (the only place that knows both).
  void setTracking(const Frame& frame, const TrackingResult& result, const Map& map, cv::Size imageSize, double buildMs,
                   double trackMs, std::size_t nLost, std::size_t frameIndex);

 private:
  struct Impl;
  explicit ShowSession(std::unique_ptr<Impl> state);

  std::unique_ptr<Impl> impl;
};

}  // namespace orb::app

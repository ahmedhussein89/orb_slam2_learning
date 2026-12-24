#include "app/show_session.hpp"

#ifdef ORB_HAVE_VIEWER
#include "app/frame_stats.hpp"
#include "core/event_queue.hpp"
#include "core/profiling.hpp"
#include "core/snapshot.hpp"
#include "core/snapshot_buffer.hpp"
#include "map/map_snapshot.hpp"
#include "viewer/viewer.hpp"

#include <opencv2/core.hpp>

#include <algorithm>
#include <memory>
#include <optional>
#include <utility>
#endif

namespace orb::app {

#ifdef ORB_HAVE_VIEWER

struct ShowSession::Impl final {
  explicit Impl(std::unique_ptr<orb::viewer::Viewer> window) : viewer(std::move(window)) {
    viewer->setMapSource(&mapSnapshots);
  }

  void setTracking(const orb::Frame& frame, const orb::TrackingResult& result, const orb::Map& map, cv::Size imageSize,
                   double buildMs, double trackMs, std::size_t nLost, std::size_t frameIndex) {
    ORB_ZONE("viewer: setTracking");
    if (!overlay) overlay.emplace();
    orb::viewer::TrackingOverlay& o = *overlay;
    o.keypoints.clear();
    o.keypoints.reserve(frame.keypoints.size());
    for (std::size_t k = 0; k < frame.keypoints.size(); ++k) {
      o.keypoints.push_back({.u = frame.keypoints[k].pt.x,
                             .v = frame.keypoints[k].pt.y,
                             .uRight = frame.uRight[k],
                             .depth = frame.depth[k]});
    }
    // The map revision goes up on every change of the map: the positions (all map points, slot order) are copied
    // only then; the in-view flags follow every frame.
    const bool mapChanged = o.mapVersion == 0 || map.revision() != mapRevision;
    if (mapChanged) {
      mapRevision = map.revision();
      ++o.mapVersion;
      o.map.clear();
      o.map.reserve(map.mapPoints().size());
      map.mapPoints().forEach([&o](orb::MapPointId, const orb::MapPoint& point) {
        o.map.push_back({.x = static_cast<float>(point.positionW.x()),
                         .y = static_cast<float>(point.positionW.y()),
                         .z = static_cast<float>(point.positionW.z())});
      });
      mapSnapshots.publish(orb::makeMapSnapshot(map, result.tcw));
    }
    bool inViewChanged = mapChanged;
    o.mapPoints.clear();
    const bool tracked = result.state == orb::TrackingState::ok;  // `tcw` is stale otherwise
    const orb::StereoCamera& cam = frame.camera;
    for (orb::viewer::OverlayMapPoint& point : o.map) {
      std::optional<orb::viewer::OverlayPoint> p;
      if (tracked) {
        const Eigen::Vector3d pc =
            result.tcw *
            Eigen::Vector3d(static_cast<double>(point.x), static_cast<double>(point.y), static_cast<double>(point.z));
        p = orb::viewer::projectToImage(pc.x(), pc.y(), pc.z(), cam.fx, cam.fy, cam.cx, cam.cy, imageSize.width,
                                        imageSize.height);
      }
      if (p) o.mapPoints.push_back(*p);
      inViewChanged |= point.inView != p.has_value();
      point.inView = p.has_value();
    }
    if (inViewChanged) ++o.inViewVersion;
    o.thDepth = static_cast<float>(frame.thDepth);
    o.stats = {.state = stateName(result.state),
               .keypointsLeft = static_cast<int>(frame.keypoints.size()),
               .keypointsRight = static_cast<int>(frame.keypointsRight.size()),
               .stereoMatches = static_cast<int>(countStereoMatches(frame)),
               .numMatches = result.numMatches,
               .numInliers = result.numInliers,
               .buildMs = buildMs,
               .trackMs = trackMs,
               .lostCount = static_cast<int>(nLost)};
    stats.push({.frameIndex = frameIndex,
                .timestampNs = frame.timestampNs,
                .status = trackStatus(result.state),
                .lostCount = static_cast<int>(nLost),
                .keypoints = o.stats.keypointsLeft,
                .stereoMatches = o.stats.stereoMatches,
                .mapMatches = o.stats.numMatches,
                .inliers = o.stats.numInliers,
                .buildMs = buildMs,
                .trackMs = trackMs});
    if (result.state == orb::TrackingState::ok) {  // the same T_wc as the --track trajectory
      const Eigen::Vector3d position = result.tcw.inverse().translation();
      o.trajectory.push_back({.x = position.x(), .z = position.z()});
    }
  }

  static orb::viewer::TrackStatus trackStatus(orb::TrackingState state) {
    switch (state) {
      case orb::TrackingState::ok:
        return orb::viewer::TrackStatus::ok;
      case orb::TrackingState::lost:
        return orb::viewer::TrackStatus::lost;
      case orb::TrackingState::notInitialized:
        break;
    }
    return orb::viewer::TrackStatus::notInitialized;
  }

  static const char* stateName(orb::TrackingState state) {
    switch (state) {
      case orb::TrackingState::notInitialized:
        return "not initialized";
      case orb::TrackingState::ok:
        return "ok";
      case orb::TrackingState::lost:
        return "lost";
    }
    return "unknown";
  }

  /// Left | right side by side, without lines (the viewer draws them as an overlay), as an owned copy.
  static orb::viewer::ViewerImage sideBySide(const orb::StereoImages& images) {
    cv::Mat pair;
    cv::hconcat(images.left, images.right, pair);
    orb::viewer::ViewerImage out;
    out.width = pair.cols;
    out.height = pair.rows;
    out.color = pair.channels() == 3;
    const std::size_t rowBytes = static_cast<std::size_t>(pair.cols) * static_cast<std::size_t>(pair.channels());
    out.stride = rowBytes;
    out.pixels.resize(rowBytes * static_cast<std::size_t>(pair.rows));
    for (int y = 0; y < pair.rows; ++y) {
      std::copy_n(pair.ptr<std::uint8_t>(y), rowBytes,
                  out.pixels.begin() + static_cast<std::ptrdiff_t>(y) * static_cast<std::ptrdiff_t>(rowBytes));
    }
    return out;
  }

  // Window side (main thread). The viewer is only used there.
  std::unique_ptr<orb::viewer::Viewer> viewer;
  // Hand-off (thread safe). The worker writes, the window reads.
  orb::SnapshotBuffer<orb::viewer::ViewerFrame> frames;
  orb::SnapshotBuffer<orb::MapSnapshot> mapSnapshots;  ///< Keyframes and edges, published when the map changed.
  orb::EventQueue<orb::viewer::EstimatedPose> poses;
  orb::EventQueue<orb::viewer::FrameStats> stats;
  // Worker side only.
  std::uint64_t mapRevision = 0;                        ///< `Map::revision` of the positions in the overlay.
  std::optional<orb::viewer::TrackingOverlay> overlay;  ///< Set once --track feeds `setTracking`.
};

std::expected<std::unique_ptr<ShowSession>, std::string> ShowSession::open(const std::string& layoutPath, int lineStep,
                                                                           const std::string& sequenceName) {
  auto viewer = orb::viewer::Viewer::create(layoutPath, lineStep, sequenceName);
  if (!viewer) {
    return std::unexpected(viewer.error());
  }
  return std::unique_ptr<ShowSession>(new ShowSession(std::make_unique<Impl>(std::move(*viewer))));
}

std::string ShowSession::glVersion() const { return impl->viewer->glVersion(); }

void ShowSession::setGroundTruth(std::vector<GroundTruthSample> groundTruth, const Sophus::SE3d& tBS) {
  impl->viewer->setGroundTruth(std::move(groundTruth), tBS);
}

void ShowSession::runWindow(PlaybackGate& gate) { impl->viewer->run(gate, impl->frames, impl->poses, impl->stats); }

void ShowSession::runReplay(std::span<const SessionRecord> records) {
  std::vector<orb::viewer::ReplayFrame> frames;
  frames.reserve(records.size());
  int lost = 0;
  for (std::size_t i = 0; i < records.size(); ++i) {
    const SessionRecord& rec = records[i];
    const bool tracked = rec.state == SessionState::ok;
    if (!tracked) {
      ++lost;
    }
    orb::viewer::ReplayFrame frame;
    frame.stats = {.frameIndex = i,
                   .timestampNs = rec.timestampNs,
                   .status = Impl::trackStatus(static_cast<orb::TrackingState>(rec.state)),
                   .lostCount = lost,
                   .keypoints = rec.numKeypoints,
                   .stereoMatches = rec.numStereoMatches,
                   .mapMatches = rec.numMatches,
                   .inliers = rec.numInliers,
                   .buildMs = rec.buildMs,
                   .trackMs = rec.trackMs};
    frame.keyFrame = rec.keyFrameInserted;
    frame.tracked = tracked;
    if (tracked) {
      frame.pose = rec.tWc;
    }
    frames.push_back(std::move(frame));
  }
  orb::viewer::ReplaySource source(std::move(frames));
  impl->viewer->runReplay(source);
}

void ShowSession::addEstimatedPose(std::int64_t timestampNs, const Sophus::SE3d& tWC) {
  impl->poses.push({.timestampNs = timestampNs, .pose = tWC});
}

void ShowSession::publish(const StereoImages& raw, const StereoImages& rectified, std::size_t index, std::size_t count,
                          std::int64_t timestampNs) {
  ORB_ZONE("viewer: publish");
  orb::viewer::ViewerFrame frame{.index = index,
                                 .count = count,
                                 .timestampNs = timestampNs,
                                 .before = Impl::sideBySide(raw),
                                 .after = Impl::sideBySide(rectified),
                                 .overlay = impl->overlay};
  impl->frames.publish(std::move(frame));
}

void ShowSession::setTracking(const Frame& frame, const TrackingResult& result, const Map& map, cv::Size imageSize,
                              double buildMs, double trackMs, std::size_t nLost, std::size_t frameIndex) {
  impl->setTracking(frame, result, map, imageSize, buildMs, trackMs, nLost, frameIndex);
}

#else

struct ShowSession::Impl final {};

std::expected<std::unique_ptr<ShowSession>, std::string> ShowSession::open(
    [[maybe_unused]] const std::string& layoutPath, [[maybe_unused]] int lineStep,
    [[maybe_unused]] const std::string& sequenceName) {
  return std::unexpected(std::string{kNoViewerMessage});
}
std::string ShowSession::glVersion() const { return {}; }
void ShowSession::setGroundTruth([[maybe_unused]] std::vector<GroundTruthSample> groundTruth,
                                 [[maybe_unused]] const Sophus::SE3d& tBS) {}
void ShowSession::runWindow([[maybe_unused]] PlaybackGate& gate) {}
void ShowSession::runReplay([[maybe_unused]] std::span<const SessionRecord> records) {}
void ShowSession::addEstimatedPose([[maybe_unused]] std::int64_t timestampNs,
                                   [[maybe_unused]] const Sophus::SE3d& tWC) {}
void ShowSession::publish([[maybe_unused]] const StereoImages& raw, [[maybe_unused]] const StereoImages& rectified,
                          [[maybe_unused]] std::size_t index, [[maybe_unused]] std::size_t count,
                          [[maybe_unused]] std::int64_t timestampNs) {}
void ShowSession::setTracking([[maybe_unused]] const Frame& frame, [[maybe_unused]] const TrackingResult& result,
                              [[maybe_unused]] const Map& map, [[maybe_unused]] cv::Size imageSize,
                              [[maybe_unused]] double buildMs, [[maybe_unused]] double trackMs,
                              [[maybe_unused]] std::size_t nLost, [[maybe_unused]] std::size_t frameIndex) {}

#endif

ShowSession::ShowSession(std::unique_ptr<Impl> state) : impl(std::move(state)) {}
ShowSession::~ShowSession() = default;

}  // namespace orb::app

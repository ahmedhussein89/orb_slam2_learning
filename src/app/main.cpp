#include "core/config.hpp"
#include "core/event_queue.hpp"
#include "core/playback_gate.hpp"
#include "core/sensor_config.hpp"
#include "core/snapshot_buffer.hpp"
#include "features/orb_extractor.hpp"
#include "io/depth_overlay.hpp"
#include "io/euroc_groundtruth.hpp"
#include "io/euroc_loader.hpp"
#include "io/stereo_rectifier.hpp"
#include "io/tum_writer.hpp"
#include "map/frame.hpp"
#include "tracking/tracker.hpp"

#include <CLI/CLI.hpp>
#include <opencv2/core.hpp>
#include <opencv2/imgcodecs.hpp>
#include <opencv2/imgproc.hpp>
#include <spdlog/spdlog.h>

#include <algorithm>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <exception>
#include <expected>
#include <filesystem>
#include <format>
#include <memory>
#include <optional>
#include <string>
#include <string_view>
#include <system_error>
#include <thread>
#include <utility>
#include <vector>

/// The --show window. Without the glviz viewer this is a stub that fails to open, so `run` has no #ifdef.
///
/// Threads: the window (GLFW, GL, the Viewer) belongs to the thread that calls `open` and `runWindow` (the main
/// thread). The frame loop runs on a worker that only calls `addEstimatedPose`, `setTracking` and `publish`. Those hand
/// the data over as immutable copies (`SnapshotBuffer<ViewerFrame>`, `EventQueue<EstimatedPose>`); no GL object is
/// touched there.
#ifdef ORB_HAVE_VIEWER
#include "viewer/viewer.hpp"

namespace {

class ShowSession final {
 public:
  static constexpr bool kAvailable = true;

  [[nodiscard]] static std::expected<std::unique_ptr<ShowSession>, std::string> open(const std::string& layoutPath,
                                                                                     int lineStep,
                                                                                     const std::string& sequenceName) {
    auto viewer = orb::viewer::Viewer::create(layoutPath, lineStep, sequenceName);
    if (!viewer) {
      return std::unexpected(viewer.error());
    }
    return std::unique_ptr<ShowSession>(new ShowSession(std::move(*viewer)));
  }

  // ---- Main thread ----

  [[nodiscard]] std::string glVersion() const { return viewer_->glVersion(); }

  /// Before `runWindow` (the worker is not running yet).
  void setGroundTruth(std::vector<orb::GroundTruthSample> groundTruth, const Sophus::SE3d& T_BS) {
    viewer_->setGroundTruth(std::move(groundTruth), T_BS);
  }

  /// Runs the window until the user quits.
  void runWindow(orb::PlaybackGate& gate) { viewer_->run(gate, frames_, poses_, stats_); }

  // ---- Worker thread ----

  /// One tracked pose T_wc (cam0 frame, the same as the --track trajectory): polyline and live ATE.
  void addEstimatedPose(std::int64_t timestampNs, const Sophus::SE3d& T_W_C) { poses_.push({timestampNs, T_W_C}); }

  /// Hands the finished frame to the window: pixels and overlay are copied, the worker keeps nothing shared.
  void publish(const orb::StereoImages& raw, const orb::StereoImages& rectified, std::size_t index, std::size_t count,
               std::int64_t timestampNs) {
    orb::viewer::ViewerFrame frame{.index = index,
                                   .count = count,
                                   .timestampNs = timestampNs,
                                   .before = sideBySide(raw),
                                   .after = sideBySide(rectified),
                                   .overlay = overlay_};
    frames_.publish(std::move(frame));
  }

  /// Converts the tracker output of this frame to the plain overlay of the viewer (the only place that knows both).
  void setTracking(const orb::Frame& frame, const orb::TrackingResult& result, const orb::VoMap& map,
                   cv::Size imageSize, double buildMs, double trackMs, std::size_t nLost, std::size_t frameIndex) {
    if (!overlay_) overlay_.emplace();
    orb::viewer::TrackingOverlay& o = *overlay_;
    o.keypoints.clear();
    o.keypoints.reserve(frame.keypoints.size());
    for (std::size_t k = 0; k < frame.keypoints.size(); ++k) {
      o.keypoints.push_back({.u = frame.keypoints[k].pt.x,
                             .v = frame.keypoints[k].pt.y,
                             .uRight = frame.uRight[k],
                             .depth = frame.depth[k]});
    }
    // VoMap has no version, but its points never move: they are only appended (new) and removed (old), so the size
    // plus the first and the last position change whenever the map does (an add + remove of equal count changes the
    // last point). The positions are copied only then; the in-view flags follow every frame.
    const MapSignature signature{.size = map.size(),
                                 .first = map.empty() ? Eigen::Vector3d::Zero().eval() : map.positions.front(),
                                 .last = map.empty() ? Eigen::Vector3d::Zero().eval() : map.positions.back()};
    const bool mapChanged = o.mapVersion == 0 || !(signature == mapSignature_);
    if (mapChanged) {
      mapSignature_ = signature;
      ++o.mapVersion;
      o.map.resize(map.size());
      for (std::size_t i = 0; i < map.size(); ++i) {
        o.map[i] = {.x = static_cast<float>(map.positions[i].x()),
                    .y = static_cast<float>(map.positions[i].y()),
                    .z = static_cast<float>(map.positions[i].z())};
      }
    }
    bool inViewChanged = mapChanged;
    o.mapPoints.clear();
    const bool tracked = result.state == orb::TrackingState::ok;  // `tcw` is stale otherwise
    const orb::StereoCamera& cam = frame.camera;
    for (std::size_t i = 0; i < map.size(); ++i) {
      std::optional<orb::viewer::OverlayPoint> p;
      if (tracked) {
        const Eigen::Vector3d pc = result.tcw * map.positions[i];
        p = orb::viewer::projectToImage(pc.x(), pc.y(), pc.z(), cam.fx, cam.fy, cam.cx, cam.cy, imageSize.width,
                                        imageSize.height);
      }
      if (p) o.mapPoints.push_back(*p);
      inViewChanged |= o.map[i].inView != p.has_value();
      o.map[i].inView = p.has_value();
    }
    if (inViewChanged) ++o.inViewVersion;
    o.thDepth = static_cast<float>(frame.thDepth);
    o.stats = {.state = stateName(result.state),
               .keypointsLeft = static_cast<int>(frame.keypoints.size()),
               .keypointsRight = static_cast<int>(frame.keypointsRight.size()),
               .stereoMatches = static_cast<int>(std::ranges::count_if(frame.depth, [](float d) { return d > 0.0F; })),
               .numMatches = result.numMatches,
               .numInliers = result.numInliers,
               .buildMs = buildMs,
               .trackMs = trackMs,
               .lostCount = static_cast<int>(nLost)};
    stats_.push({.frameIndex = frameIndex,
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

 private:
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

  struct MapSignature {
    std::size_t size = 0;
    Eigen::Vector3d first = Eigen::Vector3d::Zero();
    Eigen::Vector3d last = Eigen::Vector3d::Zero();
    bool operator==(const MapSignature&) const = default;
  };

  explicit ShowSession(std::unique_ptr<orb::viewer::Viewer> viewer) : viewer_(std::move(viewer)) {}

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
  std::unique_ptr<orb::viewer::Viewer> viewer_;
  // Hand-off (thread safe). The worker writes, the window reads.
  orb::SnapshotBuffer<orb::viewer::ViewerFrame> frames_;
  orb::EventQueue<orb::viewer::EstimatedPose> poses_;
  orb::EventQueue<orb::viewer::FrameStats> stats_;
  // Worker side only.
  MapSignature mapSignature_;
  std::optional<orb::viewer::TrackingOverlay> overlay_;  ///< Set once --track feeds `setTracking`.
};

}  // namespace
#else
namespace {

class ShowSession final {
 public:
  static constexpr bool kAvailable = false;

  [[nodiscard]] static std::expected<std::unique_ptr<ShowSession>, std::string> open(const std::string&, int,
                                                                                     const std::string&) {
    return std::unexpected(
        "--show needs the glviz viewer: configure with ORB_BUILD_VIEWER=ON and the vcpkg feature 'viewer'");
  }
  [[nodiscard]] std::string glVersion() const { return {}; }
  void setGroundTruth(const std::vector<orb::GroundTruthSample>&, const Sophus::SE3d&) {}
  void runWindow(orb::PlaybackGate&) {}
  void addEstimatedPose(std::int64_t, const Sophus::SE3d&) {}
  void publish(const orb::StereoImages&, const orb::StereoImages&, std::size_t, std::size_t, std::int64_t) {}
  void setTracking(const orb::Frame&, const orb::TrackingResult&, const orb::VoMap&, cv::Size, double, double,
                   std::size_t, std::size_t) {}
};

}  // namespace
#endif

namespace {

struct Options final {
  std::filesystem::path settingsPath;
  std::filesystem::path sequenceDir;
  std::filesystem::path outputDir;
  std::filesystem::path depthDir;                              ///< Empty = no depth overlay dump.
  std::filesystem::path trajectoryPath{"trajectory_tum.txt"};  ///< TUM output of --track.
  std::size_t maxFrames = 0;                                   ///< 0 = all frames.
  std::size_t saveEvery = 50;
  int lineStep = 20;
  bool verbose = false;
  std::string layoutPath;  ///< ImGui layout file of --show (UTF-8). Empty = the layout is not saved.
  bool show = false;
  bool autoplay = false;  ///< --show: start playing without pressing P.
  bool track = false;
};

/// Parses the command line. On `--help` or a bad flag the error is the exit code to return (0 for `--help`).
[[nodiscard]] std::expected<Options, int> parseOptions(int argc, char* argv[]) {
  CLI::App app{"ORB-SLAM2 stereo on EuRoC MAV"};
  Options o;

  app.add_option("-s,--settings", o.settingsPath, "ORB-SLAM2 settings file (EuRoC.yaml)")
      ->required()
      ->check(CLI::ExistingFile);
  app.add_option("-d,--sequence", o.sequenceDir, "EuRoC sequence directory (contains mav0/)")
      ->required()
      ->check(CLI::ExistingDirectory);
  app.add_option("-o,--output", o.outputDir, "Save side-by-side rectified pairs with row lines into this directory");
  app.add_option("--dump-depth", o.depthDir,
                 "Extract ORB features, match stereo and save a depth overlay of every --save-every-th pair here");
  app.add_flag("--track", o.track,
               "Run the visual odometry (stereo, motion model + pose optimization) and write the camera trajectory");
  app.add_option("--trajectory", o.trajectoryPath,
                 "TUM trajectory written by --track: cam0 pose T_wc per tracked frame (cam0 frame, not the IMU body "
                 "frame: convert with T_BS before evo, see tools/eval)");
  app.add_option("--max-frames", o.maxFrames, "Stop after this many frames (0 = all)");
  app.add_option("--save-every", o.saveEvery, "Save every N-th pair to --output and --dump-depth")
      ->check(CLI::PositiveNumber);
  app.add_option("--line-step", o.lineStep, "Row spacing of the check lines [px]")->check(CLI::PositiveNumber);
  app.add_flag("--show", o.show, "Show raw vs rectified pairs in a window (Space: next, P: play, Esc: quit)");
  app.add_flag("--autoplay", o.autoplay, "With --show: start playing at once instead of paused (no P needed)")
      ->needs("--show");
  app.add_option("--layout", o.layoutPath, "Viewer window layout file (imgui.ini format), saved on exit with --show")
      ->needs("--show");
  app.add_flag("-v,--verbose", o.verbose, "Per-frame debug logging");

  try {
    app.parse(argc, argv);
  } catch (const CLI::ParseError& e) {
    return std::unexpected(app.exit(e));
  }
  return o;
}

/// The SLAM code downstream expects same-size grayscale images. Returns the problem as text.
[[nodiscard]] std::expected<void, std::string> validate(const orb::StereoImages& pair, cv::Size expectedSize) {
  if (pair.left.empty() || pair.right.empty()) {
    return std::unexpected("rectified images are empty");
  }
  if (pair.left.size() != expectedSize || pair.right.size() != expectedSize) {
    return std::unexpected(std::format("rectified size left {}x{}, right {}x{}, expected {}x{}", pair.left.cols,
                                       pair.left.rows, pair.right.cols, pair.right.rows, expectedSize.width,
                                       expectedSize.height));
  }
  if (pair.left.type() != CV_8UC1 || pair.right.type() != CV_8UC1) {
    return std::unexpected("rectified images must be CV_8UC1 (grayscale)");
  }
  return {};
}

/// Left | right side by side, with green horizontal lines every `line_step` rows.
/// After correct rectification a scene point lies on the same row in both halves.
[[nodiscard]] cv::Mat makeRowCheckImage(const cv::Mat& left, const cv::Mat& right, int lineStep) {
  cv::Mat pair;
  cv::hconcat(left, right, pair);
  cv::Mat color;
  cv::cvtColor(pair, color, cv::COLOR_GRAY2BGR);
  const cv::Scalar green{0, 255, 0};
  for (int y = lineStep; y < color.rows; y += lineStep) {
    cv::line(color, cv::Point{0, y}, cv::Point{color.cols - 1, y}, green, 1);
  }
  return color;
}

/// Writes the row-check image as `<output_dir>/<timestamp_ns>.png`. Returns the file name.
[[nodiscard]] std::expected<std::filesystem::path, std::string> saveCheckImage(const std::filesystem::path& outputDir,
                                                                               std::int64_t timestampNs,
                                                                               const orb::StereoImages& pair,
                                                                               int lineStep) {
  auto file = outputDir / (std::to_string(timestampNs) + ".png");
  if (!cv::imwrite(file.string(), makeRowCheckImage(pair.left, pair.right, lineStep))) {
    return std::unexpected(std::format("cannot write {}", file.string()));
  }
  return file;
}

/// Writes the depth overlay of `frame` (built from the rectified left image `left`) as `<depthDir>/<timestamp_ns>.png`.
/// Logs the keypoint and stereo match counts.
[[nodiscard]] std::expected<void, std::string> dumpDepthOverlay(const std::filesystem::path& depthDir,
                                                                std::int64_t timestampNs, const cv::Mat& left,
                                                                const orb::Frame& frame) {
  const auto nMatched = static_cast<std::size_t>(std::ranges::count_if(frame.depth, [](float d) { return d > 0.0F; }));
  spdlog::info("t={} keypoints L/R {}/{}, stereo matches {} ({:.0f} %)", timestampNs, frame.keypoints.size(),
               frame.keypointsRight.size(), nMatched,
               frame.keypoints.empty()
                   ? 0.0
                   : 100.0 * static_cast<double>(nMatched) / static_cast<double>(frame.keypoints.size()));

  const auto file = depthDir / (std::to_string(timestampNs) + ".png");
  if (const auto written = orb::writeDepthOverlay(file, left, frame.keypoints, frame.depth); !written) {
    return std::unexpected(written.error().message);
  }
  return {};
}

/// Loads the EuRoC ground truth and T_BS of cam0 for the viewer's trajectory and ATE. Missing files are not fatal:
/// the trajectory is then drawn without ground truth and the ATE reads "n/a".
void loadGroundTruth(const std::filesystem::path& sequenceDir, ShowSession& viewer) {
  const auto groundTruth = orb::loadEurocGroundTruth(sequenceDir / "mav0" / "state_groundtruth_estimate0" / "data.csv");
  if (!groundTruth) {
    spdlog::warn("no ground truth for the viewer: {}", groundTruth.error().message);
    return;
  }
  const auto sensor = orb::load_sensor_config(sequenceDir / "mav0" / "cam0" / "sensor.yaml");
  if (!sensor) {
    spdlog::warn("no ground truth for the viewer: {}", sensor.error().message);
    return;
  }
  spdlog::info("ground truth: {} samples", groundTruth->size());
  viewer.setGroundTruth(*groundTruth, sensor->T_BS);
}

/// Everything the frame loop needs and keeps: load, rectify, (build a frame, track), optionally hand the result to the
/// window. The same `processFrame` serves the plain loop and the worker thread of --show, so the output is the same.
class Pipeline final {
 public:
  const Options& opts;
  const std::vector<orb::StereoPairPaths>& pairs;
  const orb::StereoRectifier& rectifier;
  const orb::StereoCamera& stereoCamera;
  const orb::FrameParams& frameParams;
  const orb::OrbExtractor& extractor;
  cv::Size expectedSize;
  std::size_t nFrames = 0;
  ShowSession* show = nullptr;  ///< Null without --show.

  Pipeline(const Options& options, const std::vector<orb::StereoPairPaths>& pairPaths,
           const orb::StereoRectifier& stereoRectifier, const orb::StereoCamera& camera, const orb::FrameParams& params,
           const orb::OrbExtractor& orbExtractor, cv::Size size, std::size_t frames, ShowSession* showSession)
      : opts(options),
        pairs(pairPaths),
        rectifier(stereoRectifier),
        stereoCamera(camera),
        frameParams(params),
        extractor(orbExtractor),
        expectedSize(size),
        nFrames(frames),
        show(showSession) {}

  double totalMs = 0.0;
  std::size_t processed = 0;

  // Visual odometry (--track): one tracker for the whole sequence; poses are collected and written at the end.
  orb::Tracker tracker;
  std::vector<orb::TimedPose> trajectory;
  std::size_t nLost = 0;
  double buildMs = 0.0;  // buildFrame: features + stereo matching
  double trackMs = 0.0;  // Tracker::track only

  /// Handles frame `i`. Returns false after a fatal error (already logged).
  [[nodiscard]] bool processFrame(std::size_t i) {
    const orb::StereoPairPaths& paths = pairs[i];

    const auto images = orb::load_stereo_images(paths);
    if (!images) {
      spdlog::error("{}", images.error().message);
      return false;
    }

    const auto start = std::chrono::steady_clock::now();
    const auto rectified = rectifier.rectify(*images);
    const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - start).count();
    if (!rectified) {
      spdlog::error("frame {} (t={}): {}", i, paths.timestamp_ns, rectified.error().message);
      return false;
    }

    if (const auto valid = validate(*rectified, expectedSize); !valid) {
      spdlog::error("frame {} (t={}): {}", i, paths.timestamp_ns, valid.error());
      return false;
    }

    totalMs += ms;
    ++processed;
    spdlog::debug("frame {} t={} rectify {:.3f} ms", i, paths.timestamp_ns, ms);

    if (!opts.outputDir.empty() && i % opts.saveEvery == 0) {
      const auto saved = saveCheckImage(opts.outputDir, paths.timestamp_ns, *rectified, opts.lineStep);
      if (!saved) {
        spdlog::error("{}", saved.error());
        return false;
      }
      spdlog::debug("saved {}", saved->string());
    }

    // One frame (features + stereo depth) serves both the depth dump and the tracker.
    const bool dumpDepth = !opts.depthDir.empty() && i % opts.saveEvery == 0;
    std::optional<orb::Frame> frame;
    double frameBuildMs = 0.0;
    if (dumpDepth || opts.track) {
      const auto buildStart = std::chrono::steady_clock::now();
      frame.emplace(
          orb::buildFrame(rectified->left, rectified->right, paths.timestamp_ns, stereoCamera, extractor, frameParams));
      frameBuildMs = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - buildStart).count();
      buildMs += frameBuildMs;
    }

    if (dumpDepth) {
      if (const auto dumped = dumpDepthOverlay(opts.depthDir, paths.timestamp_ns, rectified->left, *frame); !dumped) {
        spdlog::error("{}", dumped.error());
        return false;
      }
    }

    if (opts.track) {
      const auto trackStart = std::chrono::steady_clock::now();
      const orb::TrackingResult result = tracker.track(*frame);
      const double frameTrackMs =
          std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - trackStart).count();
      trackMs += frameTrackMs;
      if (result.state == orb::TrackingState::ok) {
        // The trajectory is T_wc (camera center and orientation in the world), as evo expects.
        trajectory.push_back({.timestamp_ns = paths.timestamp_ns, .pose = result.tcw.inverse()});
        if (show != nullptr) show->addEstimatedPose(paths.timestamp_ns, trajectory.back().pose);
      } else {
        ++nLost;
      }
      if (show != nullptr) {
        show->setTracking(*frame, result, tracker.map(), expectedSize, frameBuildMs, frameTrackMs, nLost, i);
      }
    }

    if (show != nullptr) show->publish(*images, *rectified, i, nFrames, paths.timestamp_ns);
    return true;
  }

  /// Logs the totals and writes the --track trajectory. Returns the process exit code.
  [[nodiscard]] int finish() const {
    if (processed > 0) {
      spdlog::info("rectified {} pairs, mean {:.3f} ms per pair", processed, totalMs / static_cast<double>(processed));
    }
    if (opts.track) {
      const double perFrame = processed > 0 ? 1.0 / static_cast<double>(processed) : 0.0;
      spdlog::info(
          "tracked {} of {} frames ({} without pose), mean per frame: {:.1f} ms buildFrame, {:.1f} ms tracking",
          trajectory.size(), processed, nLost, buildMs * perFrame, trackMs * perFrame);
      if (const auto written = orb::write_tum_trajectory(opts.trajectoryPath, trajectory); !written) {
        spdlog::error("{}", written.error().message);
        return EXIT_FAILURE;
      }
      spdlog::info("trajectory written to {}", opts.trajectoryPath.string());
    }
    return EXIT_SUCCESS;
  }
};

/// --show: the window runs here (main thread), the frame loop on a worker `std::jthread`. The worker publishes each
/// frame, then waits on the gate (paused at the start: Step or Play advances). Closing the window requests a stop,
/// which wakes the worker wherever it waits; it is joined before the trajectory is written.
[[nodiscard]] bool runShown(Pipeline& pipeline, ShowSession& session) {
  orb::PlaybackGate gate(pipeline.opts.autoplay);  // paused at the start unless --autoplay
  bool failed = false;                             // written by the worker, read after join()
  std::jthread worker([&](const std::stop_token& stop) {
    for (std::size_t i = 0; i < pipeline.nFrames && !stop.stop_requested(); ++i) {
      if (!pipeline.processFrame(i)) {
        failed = true;
        break;
      }
      if (i + 1 < pipeline.nFrames && !gate.waitForNext(stop)) break;
    }
    gate.finish();
  });
  session.runWindow(gate);
  worker.request_stop();
  worker.join();
  return !failed;
}

/// Runs the whole pipeline. Returns the process exit code.
[[nodiscard]] int run(const Options& opts) {
  if (opts.show && !ShowSession::kAvailable) {  // before any work: the build cannot honour the flag
    spdlog::error("--show needs the glviz viewer: configure with ORB_BUILD_VIEWER=ON and the vcpkg feature 'viewer'");
    return EXIT_FAILURE;
  }
  if (opts.verbose) {
    spdlog::set_level(spdlog::level::debug);
  }

  const auto config = orb::load_config(opts.settingsPath);
  if (!config) {
    spdlog::error("{}", config.error().message);
    return EXIT_FAILURE;
  }
  const orb::Config& cfg = *config;

  const auto pairs = orb::load_euroc_pairs(opts.sequenceDir);
  if (!pairs) {
    spdlog::error("{}", pairs.error().message);
    return EXIT_FAILURE;
  }

  spdlog::info("{} stereo pairs in {}", pairs->size(), opts.sequenceDir.string());
  spdlog::info("rectified camera: {}x{}, fx={:.4f}, cx={:.4f}, cy={:.4f}, baseline={:.4f} m", cfg.camera.width,
               cfg.camera.height, cfg.camera.fx, cfg.camera.cx, cfg.camera.cy, cfg.camera.baseline());

  if (!opts.outputDir.empty()) {
    std::error_code errorCode;
    std::filesystem::create_directories(opts.outputDir, errorCode);
    if (errorCode) {
      spdlog::error("cannot create output directory {}: {}", opts.outputDir.string(), errorCode.message());
      return EXIT_FAILURE;
    }
  }

  const cv::Size expectedSize{cfg.camera.width, cfg.camera.height};
  const auto rectifier = orb::StereoRectifier::create(cfg.left, cfg.right, expectedSize);
  if (!rectifier) {
    spdlog::error("{}", rectifier.error().message);
    return EXIT_FAILURE;
  }

  if (!opts.depthDir.empty()) {
    std::error_code errorCode;
    std::filesystem::create_directories(opts.depthDir, errorCode);
    if (errorCode) {
      spdlog::error("cannot create depth directory {}: {}", opts.depthDir.string(), errorCode.message());
      return EXIT_FAILURE;
    }
  }
  const orb::StereoCamera stereoCamera{
      .fx = cfg.camera.fx, .fy = cfg.camera.fy, .cx = cfg.camera.cx, .cy = cfg.camera.cy, .bf = cfg.camera.bf};
  // `ThDepth` in the settings file is a factor of the baseline (35 in EuRoC.yaml), like FrameParams::thDepthFactor.
  const orb::FrameParams frameParams{.thDepthFactor = cfg.th_depth};
  const orb::OrbExtractor extractor({.nFeatures = cfg.orb.n_features,
                                     .scaleFactor = cfg.orb.scale_factor,
                                     .nLevels = cfg.orb.n_levels,
                                     .iniThFast = cfg.orb.ini_th_fast,
                                     .minThFast = cfg.orb.min_th_fast});

  const std::size_t nFrames = opts.maxFrames == 0 ? pairs->size() : std::min(opts.maxFrames, pairs->size());

  std::unique_ptr<ShowSession> session;
  if (opts.show) {
    // "data/V1_01_easy/" has an empty filename(): fall back to its parent_path().
    const std::filesystem::path name =
        opts.sequenceDir.has_filename() ? opts.sequenceDir.filename() : opts.sequenceDir.parent_path().filename();
    auto opened = ShowSession::open(opts.layoutPath, opts.lineStep, name.string());
    if (!opened) {
      spdlog::error("cannot open the viewer: {}", opened.error());
      return EXIT_FAILURE;
    }
    session = std::move(*opened);
    spdlog::info("viewer: OpenGL {}", session->glVersion());
    if (opts.track) loadGroundTruth(opts.sequenceDir, *session);
  }

  Pipeline pipeline(opts, *pairs, *rectifier, stereoCamera, frameParams, extractor, expectedSize, nFrames,
                    session.get());

  if (session) {
    if (!runShown(pipeline, *session)) return EXIT_FAILURE;
  } else {
    // No window: the plain single-thread loop, nothing is handed to another thread.
    for (std::size_t i = 0; i < nFrames; ++i) {
      if (!pipeline.processFrame(i)) return EXIT_FAILURE;
    }
  }
  return pipeline.finish();
}

}  // namespace

int main(int argc, char* argv[]) {
  try {
    const auto options = parseOptions(argc, argv);
    if (!options) {
      return options.error();
    }
    return run(*options);
  } catch (...) {
    // Same outcome as before the catch: an uncaught exception terminates the process.
    std::terminate();
  }
}

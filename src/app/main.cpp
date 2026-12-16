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
#include "map/map.hpp"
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

namespace {

constexpr std::string_view kNoViewerMessage =
    "--show needs the glviz viewer: configure with ORB_BUILD_VIEWER=ON and the vcpkg feature 'viewer'";

/// Keypoints of `frame` with a stereo match (positive depth).
[[nodiscard]] std::size_t countStereoMatches(const orb::Frame& frame) {
  return static_cast<std::size_t>(std::ranges::count_if(frame.depth, [](float d) { return d > 0.0F; }));
}

}  // namespace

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

  [[nodiscard]] std::string glVersion() const { return viewer->glVersion(); }

  /// Before `runWindow` (the worker is not running yet).
  void setGroundTruth(std::vector<orb::GroundTruthSample> groundTruth, const Sophus::SE3d& tBS) {
    viewer->setGroundTruth(std::move(groundTruth), tBS);
  }

  /// Runs the window until the user quits.
  void runWindow(orb::PlaybackGate& gate) { viewer->run(gate, frames, poses, stats); }

  // ---- Worker thread ----

  /// One tracked pose T_wc (cam0 frame, the same as the --track trajectory): polyline and live ATE.
  void addEstimatedPose(std::int64_t timestampNs, const Sophus::SE3d& tWC) {
    poses.push({.timestampNs = timestampNs, .pose = tWC});
  }

  /// Hands the finished frame to the window: pixels and overlay are copied, the worker keeps nothing shared.
  void publish(const orb::StereoImages& raw, const orb::StereoImages& rectified, std::size_t index, std::size_t count,
               std::int64_t timestampNs) {
    orb::viewer::ViewerFrame frame{.index = index,
                                   .count = count,
                                   .timestampNs = timestampNs,
                                   .before = sideBySide(raw),
                                   .after = sideBySide(rectified),
                                   .overlay = overlay};
    frames.publish(std::move(frame));
  }

  /// Converts the tracker output of this frame to the plain overlay of the viewer (the only place that knows both).
  void setTracking(const orb::Frame& frame, const orb::TrackingResult& result, const orb::Map& map, cv::Size imageSize,
                   double buildMs, double trackMs, std::size_t nLost, std::size_t frameIndex) {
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
    }
    bool inViewChanged = mapChanged;
    o.mapPoints.clear();
    const bool tracked = result.state == orb::TrackingState::ok;  // `tcw` is stale otherwise
    const orb::StereoCamera& cam = frame.camera;
    for (orb::viewer::OverlayMapPoint& point : o.map) {
      std::optional<orb::viewer::OverlayPoint> p;
      if (tracked) {
        const Eigen::Vector3d pc = result.tcw * Eigen::Vector3d(point.x, point.y, point.z);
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

  explicit ShowSession(std::unique_ptr<orb::viewer::Viewer> window) : viewer(std::move(window)) {}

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
  orb::EventQueue<orb::viewer::EstimatedPose> poses;
  orb::EventQueue<orb::viewer::FrameStats> stats;
  // Worker side only.
  std::uint64_t mapRevision = 0;                        ///< `Map::revision` of the positions in the overlay.
  std::optional<orb::viewer::TrackingOverlay> overlay;  ///< Set once --track feeds `setTracking`.
};

}  // namespace
#else
namespace {

class ShowSession final {
 public:
  static constexpr bool kAvailable = false;

  [[nodiscard]] static std::expected<std::unique_ptr<ShowSession>, std::string> open(const std::string&, int,
                                                                                     const std::string&) {
    return std::unexpected(std::string{kNoViewerMessage});
  }
  [[nodiscard]] std::string glVersion() const { return {}; }
  void setGroundTruth(const std::vector<orb::GroundTruthSample>&, const Sophus::SE3d&) {}
  void runWindow(orb::PlaybackGate&) {}
  void addEstimatedPose(std::int64_t, const Sophus::SE3d&) {}
  void publish(const orb::StereoImages&, const orb::StereoImages&, std::size_t, std::size_t, std::int64_t) {}
  void setTracking(const orb::Frame&, const orb::TrackingResult&, const orb::Map&, cv::Size, double, double,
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
               "Run stereo tracking (motion model, local map, keyframes; no local mapping yet) and write the camera "
               "trajectory");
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
  const std::size_t nMatched = countStereoMatches(frame);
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

/// Milliseconds since `start` on the steady clock.
[[nodiscard]] double elapsedMs(std::chrono::steady_clock::time_point start) {
  return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - start).count();
}

/// Creates `dir` and its parents. An empty path means the option was not given: nothing to do. `what` names the
/// directory in the error ("output", "depth").
[[nodiscard]] std::expected<void, std::string> ensureDirectory(const std::filesystem::path& dir,
                                                               std::string_view what) {
  if (dir.empty()) {
    return {};
  }
  std::error_code errorCode;
  std::filesystem::create_directories(dir, errorCode);
  if (errorCode) {
    return std::unexpected(std::format("cannot create {} directory {}: {}", what, dir.string(), errorCode.message()));
  }
  return {};
}

/// The last component of the sequence directory, for the window title. "data/V1_01_easy/" has an empty filename():
/// fall back to its parent_path().
[[nodiscard]] std::string sequenceName(const std::filesystem::path& sequenceDir) {
  const std::filesystem::path name =
      sequenceDir.has_filename() ? sequenceDir.filename() : sequenceDir.parent_path().filename();
  return name.string();
}

/// Everything loaded and built once before the frame loop. The pipeline references it, so it must outlive the pipeline.
struct Setup final {
  std::vector<orb::StereoPairPaths> pairs;
  orb::StereoRectifier rectifier;
  orb::StereoCamera stereoCamera;
  orb::FrameParams frameParams;
  orb::OrbExtractor extractor;
  cv::Size expectedSize;  ///< Size of the rectified images.
  std::size_t nFrames = 0;
};

/// Loads the settings and the sequence, creates the output directories and builds the rectifier and the extractor.
/// Logs the sequence and camera summary. The error is the message to log.
[[nodiscard]] std::expected<Setup, std::string> loadSetup(const Options& opts) {
  const auto config = orb::load_config(opts.settingsPath);
  if (!config) {
    return std::unexpected(config.error().message);
  }
  const orb::Config& cfg = *config;

  auto pairs = orb::load_euroc_pairs(opts.sequenceDir);
  if (!pairs) {
    return std::unexpected(pairs.error().message);
  }

  spdlog::info("{} stereo pairs in {}", pairs->size(), opts.sequenceDir.string());
  spdlog::info("rectified camera: {}x{}, fx={:.4f}, cx={:.4f}, cy={:.4f}, baseline={:.4f} m", cfg.camera.width,
               cfg.camera.height, cfg.camera.fx, cfg.camera.cx, cfg.camera.cy, cfg.camera.baseline());

  if (auto created = ensureDirectory(opts.outputDir, "output"); !created) {
    return std::unexpected(std::move(created.error()));
  }

  const cv::Size expectedSize{cfg.camera.width, cfg.camera.height};
  auto rectifier = orb::StereoRectifier::create(cfg.left, cfg.right, expectedSize);
  if (!rectifier) {
    return std::unexpected(rectifier.error().message);
  }

  if (auto created = ensureDirectory(opts.depthDir, "depth"); !created) {
    return std::unexpected(std::move(created.error()));
  }

  const std::size_t nFrames = opts.maxFrames == 0 ? pairs->size() : std::min(opts.maxFrames, pairs->size());
  return Setup{
      .pairs = std::move(*pairs),
      .rectifier = std::move(*rectifier),
      .stereoCamera =
          {.fx = cfg.camera.fx, .fy = cfg.camera.fy, .cx = cfg.camera.cx, .cy = cfg.camera.cy, .bf = cfg.camera.bf},
      // `ThDepth` in the settings file is a factor of the baseline (35 in EuRoC.yaml), like FrameParams::thDepthFactor.
      .frameParams = {.thDepthFactor = cfg.th_depth},
      .extractor = orb::OrbExtractor({.nFeatures = cfg.orb.n_features,
                                      .scaleFactor = cfg.orb.scale_factor,
                                      .nLevels = cfg.orb.n_levels,
                                      .iniThFast = cfg.orb.ini_th_fast,
                                      .minThFast = cfg.orb.min_th_fast}),
      .expectedSize = expectedSize,
      .nFrames = nFrames,
  };
}

/// --show: opens the window and, with --track, hands it the ground truth. The error is the message to log.
[[nodiscard]] std::expected<std::unique_ptr<ShowSession>, std::string> openShowSession(const Options& opts) {
  auto opened = ShowSession::open(opts.layoutPath, opts.lineStep, sequenceName(opts.sequenceDir));
  if (!opened) {
    return std::unexpected(std::format("cannot open the viewer: {}", opened.error()));
  }
  std::unique_ptr<ShowSession> session = std::move(*opened);
  spdlog::info("viewer: OpenGL {}", session->glVersion());
  if (opts.track) loadGroundTruth(opts.sequenceDir, *session);
  return session;
}

/// Everything the frame loop needs and keeps: load, rectify, (build a frame, track), optionally hand the result to the
/// window. The same `processFrame` serves the plain loop and the worker thread of --show, so the output is the same.
class Pipeline final {
 public:
  const Options& opts;
  const Setup& setup;
  ShowSession* show = nullptr;  ///< Null without --show.

  Pipeline(const Options& options, const Setup& loaded, ShowSession* showSession)
      : opts(options), setup(loaded), show(showSession) {}

  double totalMs = 0.0;
  std::size_t processed = 0;

  // Tracking (--track): one tracker for the whole sequence; poses are collected and written at the end.
  orb::Tracker tracker;
  std::vector<orb::TimedPose> trajectory;
  std::size_t nLost = 0;
  double buildMs = 0.0;  // buildFrame: features + stereo matching
  double trackMs = 0.0;  // Tracker::track only

  /// Handles frame `i`. The error is the message to log; the caller stops the loop on it.
  [[nodiscard]] std::expected<void, std::string> processFrame(std::size_t i) {
    const orb::StereoPairPaths& paths = setup.pairs[i];

    const auto images = orb::load_stereo_images(paths);
    if (!images) {
      return std::unexpected(images.error().message);
    }

    const auto rectified = rectify(i, paths.timestamp_ns, *images);
    if (!rectified) {
      return std::unexpected(rectified.error());
    }

    const bool saveThisFrame = i % opts.saveEvery == 0;
    if (!opts.outputDir.empty() && saveThisFrame) {
      const auto saved = saveCheckImage(opts.outputDir, paths.timestamp_ns, *rectified, opts.lineStep);
      if (!saved) {
        return std::unexpected(saved.error());
      }
      spdlog::debug("saved {}", saved->string());
    }

    const bool dumpDepth = !opts.depthDir.empty() && saveThisFrame;
    if (dumpDepth || opts.track) {
      if (auto analyzed = analyze(i, paths.timestamp_ns, *rectified, dumpDepth); !analyzed) {
        return analyzed;
      }
    }

    if (show != nullptr) show->publish(*images, *rectified, i, setup.nFrames, paths.timestamp_ns);
    return {};
  }

  /// Logs the totals and writes the --track trajectory. The error is the message to log.
  [[nodiscard]] std::expected<void, std::string> finish() const {
    if (processed > 0) {
      spdlog::info("rectified {} pairs, mean {:.3f} ms per pair", processed, totalMs / static_cast<double>(processed));
    }
    if (!opts.track) {
      return {};
    }
    const double perFrame = processed > 0 ? 1.0 / static_cast<double>(processed) : 0.0;
    spdlog::info("tracked {} of {} frames ({} without pose), mean per frame: {:.1f} ms buildFrame, {:.1f} ms tracking",
                 trajectory.size(), processed, nLost, buildMs * perFrame, trackMs * perFrame);
    if (const auto written = orb::write_tum_trajectory(opts.trajectoryPath, trajectory); !written) {
      return std::unexpected(written.error().message);
    }
    spdlog::info("trajectory written to {}", opts.trajectoryPath.string());
    return {};
  }

  /// Rectifies and validates the raw pair of frame `i` and adds the rectification time to the totals. The error
  /// names the frame.
  [[nodiscard]] std::expected<orb::StereoImages, std::string> rectify(std::size_t i, std::int64_t timestampNs,
                                                                      const orb::StereoImages& images) {
    const auto start = std::chrono::steady_clock::now();
    auto rectified = setup.rectifier.rectify(images);
    const double ms = elapsedMs(start);
    if (!rectified) {
      return std::unexpected(std::format("frame {} (t={}): {}", i, timestampNs, rectified.error().message));
    }
    if (const auto valid = validate(*rectified, setup.expectedSize); !valid) {
      return std::unexpected(std::format("frame {} (t={}): {}", i, timestampNs, valid.error()));
    }

    totalMs += ms;
    ++processed;
    spdlog::debug("frame {} t={} rectify {:.3f} ms", i, timestampNs, ms);
    return std::move(*rectified);
  }

  /// Builds the frame of the rectified pair (features + stereo depth) once; it serves both the depth dump and the
  /// tracker. The error is the message to log.
  [[nodiscard]] std::expected<void, std::string> analyze(std::size_t i, std::int64_t timestampNs,
                                                         const orb::StereoImages& rectified, bool dumpDepth) {
    const auto buildStart = std::chrono::steady_clock::now();
    const orb::Frame frame = orb::buildFrame(rectified.left, rectified.right, timestampNs, setup.stereoCamera,
                                             setup.extractor, setup.frameParams);
    const double frameBuildMs = elapsedMs(buildStart);
    buildMs += frameBuildMs;

    if (dumpDepth) {
      if (auto dumped = dumpDepthOverlay(opts.depthDir, timestampNs, rectified.left, frame); !dumped) {
        return dumped;
      }
    }
    if (opts.track) {
      track(i, timestampNs, frame, frameBuildMs);
    }
    return {};
  }

  /// --track: tracks `frame`, records its pose T_wc (or counts it lost) and hands the result to the window.
  void track(std::size_t i, std::int64_t timestampNs, const orb::Frame& frame, double frameBuildMs) {
    const auto trackStart = std::chrono::steady_clock::now();
    const orb::TrackingResult result = tracker.track(frame);
    const double frameTrackMs = elapsedMs(trackStart);
    trackMs += frameTrackMs;
    if (result.state == orb::TrackingState::ok) {
      // The trajectory is T_wc (camera center and orientation in the world), as evo expects.
      trajectory.push_back({.timestamp_ns = timestampNs, .pose = result.tcw.inverse()});
      if (show != nullptr) show->addEstimatedPose(timestampNs, trajectory.back().pose);
    } else {
      ++nLost;
    }
    if (show != nullptr) {
      // Under the map's read lock: the overlay copies what it needs from the map and keeps no reference to it.
      tracker.map().read([&](const orb::Map& map) {
        show->setTracking(frame, result, map, setup.expectedSize, frameBuildMs, frameTrackMs, nLost, i);
      });
    }
  }
};

/// No window: the plain single-thread loop, nothing is handed to another thread. Returns false after a fatal error
/// (already logged).
[[nodiscard]] bool runPlain(Pipeline& pipeline) {
  for (std::size_t i = 0; i < pipeline.setup.nFrames; ++i) {
    if (const auto done = pipeline.processFrame(i); !done) {
      spdlog::error("{}", done.error());
      return false;
    }
  }
  return true;
}

/// --show: the window runs here (main thread), the frame loop on a worker `std::jthread`. The worker publishes each
/// frame, then waits on the gate (paused at the start: Step or Play advances). Closing the window requests a stop,
/// which wakes the worker wherever it waits; it is joined before the trajectory is written.
[[nodiscard]] bool runShown(Pipeline& pipeline, ShowSession& session) {
  orb::PlaybackGate gate(pipeline.opts.autoplay);  // paused at the start unless --autoplay
  bool failed = false;                             // written by the worker, read after join()
  std::jthread worker([&](const std::stop_token& stop) {
    const std::size_t nFrames = pipeline.setup.nFrames;
    for (std::size_t i = 0; i < nFrames && !stop.stop_requested(); ++i) {
      if (const auto done = pipeline.processFrame(i); !done) {
        spdlog::error("{}", done.error());
        failed = true;
        break;
      }
      if (i + 1 < nFrames && !gate.waitForNext(stop)) break;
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
    spdlog::error("{}", kNoViewerMessage);
    return EXIT_FAILURE;
  }
  if (opts.verbose) {
    spdlog::set_level(spdlog::level::debug);
  }

  const auto setup = loadSetup(opts);
  if (!setup) {
    spdlog::error("{}", setup.error());
    return EXIT_FAILURE;
  }

  std::unique_ptr<ShowSession> session;
  if (opts.show) {
    auto opened = openShowSession(opts);
    if (!opened) {
      spdlog::error("{}", opened.error());
      return EXIT_FAILURE;
    }
    session = std::move(*opened);
  }

  Pipeline pipeline(opts, *setup, session.get());
  const bool completed = session ? runShown(pipeline, *session) : runPlain(pipeline);
  if (!completed) {
    return EXIT_FAILURE;
  }

  if (const auto finished = pipeline.finish(); !finished) {
    spdlog::error("{}", finished.error());
    return EXIT_FAILURE;
  }
  return EXIT_SUCCESS;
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

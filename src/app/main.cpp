#include "core/config.hpp"
#include "features/orb_extractor.hpp"
#include "io/depth_overlay.hpp"
#include "io/euroc_loader.hpp"
#include "io/stereo_rectifier.hpp"
#include "io/tum_writer.hpp"
#include "map/frame.hpp"
#include "tracking/tracker.hpp"

#include <CLI/CLI.hpp>
#ifdef ORB_HAVE_VIEWER
#include <glviz/image_widget.hpp>
#include <glviz/texture.hpp>
#include <glviz/window.hpp>
#include <imgui.h>
#endif
#include <opencv2/core.hpp>
#include <opencv2/imgcodecs.hpp>
#include <opencv2/imgproc.hpp>
#include <spdlog/spdlog.h>

#include <algorithm>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <expected>
#include <filesystem>
#include <format>
#include <optional>
#include <string>
#include <string_view>
#include <system_error>
#include <utility>
#include <vector>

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
  bool show = false;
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

#ifdef ORB_HAVE_VIEWER
constexpr const char* kBeforeWindow = "Before rectification (left | right)";
constexpr const char* kAfterWindow = "After rectification (left | right)";

/// Viewer state that lives across frames.
struct ViewerControls final {
  bool playing = false;
  bool rowLines = true;
  int lineStep = 20;
};

/// Left | right side by side, without lines (the viewer draws them as an overlay).
glviz::Texture& uploadPair(glviz::Texture& texture, const cv::Mat& left, const cv::Mat& right) {
  cv::Mat pair;
  cv::hconcat(left, right, pair);
  const glviz::ImageView view{.data = pair.data,
                              .width = pair.cols,
                              .height = pair.rows,
                              .stride = pair.step,
                              .format = pair.channels() == 3 ? glviz::PixelFormat::kBgr8 : glviz::PixelFormat::kGray8};
  if (!texture.upload(view)) {
    spdlog::error("texture upload failed: {}x{} stride {} bytes", view.width, view.height, view.stride);
  }
  return texture;
}

/// Shows the raw pair (before) and the rectified pair (after) and renders until the user steps on.
/// Space: next frame, P: play/pause, Esc or closing the window: quit (returns false).
bool showBeforeAfter(glviz::Window& window, const glviz::Texture& before, const glviz::Texture& after,
                     ViewerControls& controls, std::size_t index, std::size_t count, std::int64_t timestampNs) {
  while (window.beginFrame()) {
    bool next = controls.playing;
    bool quit = false;

    if (ImGui::BeginMainMenuBar()) {
      ImGui::TextUnformatted(std::format("frame {} / {}   t = {} ns", index + 1, count, timestampNs).c_str());
      ImGui::Separator();
      if (ImGui::Button(controls.playing ? "Pause (P)" : "Play (P)")) controls.playing = !controls.playing;
      if (ImGui::Button("Next (Space)")) next = true;
      ImGui::Checkbox("Row lines", &controls.rowLines);
      ImGui::SetNextItemWidth(120.0F);
      ImGui::SliderInt("step [px]", &controls.lineStep, 2, 100);
      if (ImGui::Button("Quit (Esc)")) quit = true;
      ImGui::EndMainMenuBar();
    }
    if (ImGui::IsKeyPressed(ImGuiKey_Space)) next = true;
    if (ImGui::IsKeyPressed(ImGuiKey_P, false)) controls.playing = !controls.playing;
    if (ImGui::IsKeyPressed(ImGuiKey_Escape, false)) quit = true;

    const glviz::ImageOptions options{.rowLineStep = controls.rowLines ? controls.lineStep : 0};
    if (ImGui::Begin(kBeforeWindow)) glviz::image(before, options);
    ImGui::End();
    if (ImGui::Begin(kAfterWindow)) glviz::image(after, options);
    ImGui::End();

    window.endFrame();
    if (quit) return false;
    if (next) return true;
  }
  return false;
}

/// The window, its textures and the controls. The window is declared first so that it is destroyed last:
/// the textures need the GL context while they are destroyed.
struct Viewer final {
  Viewer(glviz::Window&& w, int lineStep) : window(std::move(w)), controls{.lineStep = lineStep} {}

  /// Shows one frame (raw and rectified). Returns false when the user quits.
  bool show(const orb::StereoImages& raw, const orb::StereoImages& rectified, std::size_t index, std::size_t count,
            std::int64_t timestampNs) {
    return showBeforeAfter(window, uploadPair(before, raw.left, raw.right),
                           uploadPair(after, rectified.left, rectified.right), controls, index, count, timestampNs);
  }

  glviz::Window window;
  glviz::Texture before;
  glviz::Texture after;
  ViewerControls controls;
};
#endif

/// Runs the whole pipeline. Returns the process exit code.
[[nodiscard]] int run(const Options& opts) {
  if (opts.verbose) {
    spdlog::set_level(spdlog::level::debug);
  }
#ifndef ORB_HAVE_VIEWER
  if (opts.show) {
    spdlog::error("--show needs the glviz viewer: configure with ORB_BUILD_VIEWER=ON and the vcpkg feature 'viewer'");
    return EXIT_FAILURE;
  }
#endif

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

#ifdef ORB_HAVE_VIEWER
  std::optional<Viewer> viewer;
  if (opts.show) {
    auto window = glviz::Window::create({.title = "stereo_euroc: rectification check",
                                         .dockRows = {kBeforeWindow, kAfterWindow},
                                         .log = [](std::string_view message) { spdlog::warn("glviz: {}", message); }});
    if (!window) {
      spdlog::error("cannot open the viewer: {}", window.error().message);
      return EXIT_FAILURE;
    }
    viewer.emplace(std::move(*window), opts.lineStep);
    spdlog::info("viewer: OpenGL {}", viewer->window.glVersion());
  }
#endif

  double totalMs = 0.0;
  std::size_t processed = 0;

  // Visual odometry (--track): one tracker for the whole sequence; poses are collected and written at the end.
  orb::Tracker tracker;
  std::vector<orb::TimedPose> trajectory;
  std::size_t nLost = 0;
  double buildMs = 0.0;  // buildFrame: features + stereo matching
  double trackMs = 0.0;  // Tracker::track only

  for (std::size_t i = 0; i < nFrames; ++i) {
    const orb::StereoPairPaths& paths = (*pairs)[i];

    const auto images = orb::load_stereo_images(paths);
    if (!images) {
      spdlog::error("{}", images.error().message);
      return EXIT_FAILURE;
    }

    const auto start = std::chrono::steady_clock::now();
    const auto rectified = rectifier->rectify(*images);
    const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - start).count();
    if (!rectified) {
      spdlog::error("frame {} (t={}): {}", i, paths.timestamp_ns, rectified.error().message);
      return EXIT_FAILURE;
    }

    if (const auto valid = validate(*rectified, expectedSize); !valid) {
      spdlog::error("frame {} (t={}): {}", i, paths.timestamp_ns, valid.error());
      return EXIT_FAILURE;
    }

    totalMs += ms;
    ++processed;
    spdlog::debug("frame {} t={} rectify {:.3f} ms", i, paths.timestamp_ns, ms);

    if (!opts.outputDir.empty() && i % opts.saveEvery == 0) {
      const auto saved = saveCheckImage(opts.outputDir, paths.timestamp_ns, *rectified, opts.lineStep);
      if (!saved) {
        spdlog::error("{}", saved.error());
        return EXIT_FAILURE;
      }
      spdlog::debug("saved {}", saved->string());
    }

    // One frame (features + stereo depth) serves both the depth dump and the tracker.
    const bool dumpDepth = !opts.depthDir.empty() && i % opts.saveEvery == 0;
    std::optional<orb::Frame> frame;
    if (dumpDepth || opts.track) {
      const auto buildStart = std::chrono::steady_clock::now();
      frame.emplace(
          orb::buildFrame(rectified->left, rectified->right, paths.timestamp_ns, stereoCamera, extractor, frameParams));
      buildMs += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - buildStart).count();
    }

    if (dumpDepth) {
      if (const auto dumped = dumpDepthOverlay(opts.depthDir, paths.timestamp_ns, rectified->left, *frame); !dumped) {
        spdlog::error("{}", dumped.error());
        return EXIT_FAILURE;
      }
    }

    if (opts.track) {
      const auto trackStart = std::chrono::steady_clock::now();
      const orb::TrackingResult result = tracker.track(*frame);
      trackMs += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - trackStart).count();
      if (result.state == orb::TrackingState::ok) {
        // The trajectory is T_wc (camera center and orientation in the world), as evo expects.
        trajectory.push_back({.timestamp_ns = paths.timestamp_ns, .pose = result.tcw.inverse()});
      } else {
        ++nLost;
      }
    }

#ifdef ORB_HAVE_VIEWER
    if (viewer && !viewer->show(*images, *rectified, i, nFrames, paths.timestamp_ns)) {
      break;
    }
#endif
  }

  if (processed > 0) {
    spdlog::info("rectified {} pairs, mean {:.3f} ms per pair", processed, totalMs / static_cast<double>(processed));
  }
  if (opts.track) {
    const double perFrame = processed > 0 ? 1.0 / static_cast<double>(processed) : 0.0;
    spdlog::info("tracked {} of {} frames ({} without pose), mean per frame: {:.1f} ms buildFrame, {:.1f} ms tracking",
                 trajectory.size(), processed, nLost, buildMs * perFrame, trackMs * perFrame);
    if (const auto written = orb::write_tum_trajectory(opts.trajectoryPath, trajectory); !written) {
      spdlog::error("{}", written.error().message);
      return EXIT_FAILURE;
    }
    spdlog::info("trajectory written to {}", opts.trajectoryPath.string());
  }
  return EXIT_SUCCESS;
}

}  // namespace

int main(int argc, char* argv[]) {
  const auto options = parseOptions(argc, argv);
  if (!options) {
    return options.error();
  }
  return run(*options);
}

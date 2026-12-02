#include "core/config.hpp"
#include "io/euroc_loader.hpp"

#include <CLI/CLI.hpp>
#ifdef ORB_HAVE_VIEWER
#include <glviz/image_widget.hpp>
#include <glviz/texture.hpp>
#include <glviz/window.hpp>
#include <imgui.h>
#endif
#include <opencv2/calib3d.hpp>
#include <opencv2/core.hpp>
#include <opencv2/imgcodecs.hpp>
#include <opencv2/imgproc.hpp>
#include <spdlog/spdlog.h>

#include <Eigen/Core>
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
#include <system_error>
#include <utility>

namespace {

struct Options final {
  std::filesystem::path settingsPath;
  std::filesystem::path sequenceDir;
  std::filesystem::path outputDir;
  std::size_t maxFrames = 0;  ///< 0 = all frames.
  std::size_t saveEvery = 50;
  int lineStep = 20;
  bool verbose = false;
  bool show = false;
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
  app.add_option("--max-frames", o.maxFrames, "Stop after this many frames (0 = all)");
  app.add_option("--save-every", o.saveEvery, "Save every N-th pair to --output")->check(CLI::PositiveNumber);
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

/// Where to sample the raw image for every pixel of the rectified one.
struct RectifyMaps final {
  cv::Mat x;
  cv::Mat y;
};

struct StereoMaps final {
  RectifyMaps left;
  RectifyMaps right;
};

struct RectifiedPair final {
  cv::Mat left;
  cv::Mat right;
};

[[nodiscard]] cv::Mat toCv(const auto& m) {
  cv::Mat out(static_cast<int>(m.rows()), static_cast<int>(m.cols()), CV_64F);
  for (int r = 0; r < out.rows; ++r) {
    for (int c = 0; c < out.cols; ++c) {
      out.at<double>(r, c) = m(r, c);
    }
  }
  return out;
}

/// Builds the rectification maps of one camera. Done once, before the frame loop.
[[nodiscard]] RectifyMaps buildMaps(const orb::RectificationConfig& cam, cv::Size size) {
  RectifyMaps maps;
  // Your code begin here
  // For every pixel (u, v) of the rectified image, map_x/map_y store where to sample in the raw image.
  // initUndistortRectifyMap inverts the chain raw -> undistort (K, D) -> rotate (R) -> project with the shared
  // rectified camera (left 3x3 of P), so remap only has to look up and interpolate.
  const cv::Mat distortion(cam.D, true);  // k1, k2, p1, p2[, k3] as an Nx1 column
  const Eigen::Matrix3d newK = cam.P.leftCols<3>();
  cv::initUndistortRectifyMap(toCv(cam.K), distortion, toCv(cam.R), toCv(newK), size, CV_32F, maps.x, maps.y);
  // Your code end here
  return maps;
}

/// Rectifies one stereo pair. This is the per-frame hot path.
[[nodiscard]] RectifiedPair rectify(const orb::StereoImages& images, const StereoMaps& maps) {
  RectifiedPair out;
  // Your code begin here
  // Rectify: each output pixel samples the raw image at (map_x, map_y), bilinear interpolation.
  cv::remap(images.left, out.left, maps.left.x, maps.left.y, cv::INTER_LINEAR);
  cv::remap(images.right, out.right, maps.right.x, maps.right.y, cv::INTER_LINEAR);
  // Your code end here
  return out;
}

/// The SLAM code downstream expects same-size grayscale images. Returns the problem as text.
[[nodiscard]] std::expected<void, std::string> validate(const RectifiedPair& pair, cv::Size expectedSize) {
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
                                                                               const RectifiedPair& pair,
                                                                               int lineStep) {
  auto file = outputDir / (std::to_string(timestampNs) + ".png");
  if (!cv::imwrite(file.string(), makeRowCheckImage(pair.left, pair.right, lineStep))) {
    return std::unexpected(std::format("cannot write {}", file.string()));
  }
  return file;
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
  texture.upload(
      glviz::ImageView{.data = pair.data,
                       .width = pair.cols,
                       .height = pair.rows,
                       .stride = pair.step,
                       .format = pair.channels() == 3 ? glviz::PixelFormat::kBgr8 : glviz::PixelFormat::kGray8});
  return texture;
}

/// Shows the raw pair (before) and the rectified pair (after) and renders until the user steps on.
/// Space: next frame, P: play/pause, Esc or closing the window: quit (returns false).
bool showBeforeAfter(glviz::Window& window, const glviz::Texture& before, const glviz::Texture& after,
                     ViewerControls& controls, std::size_t index, std::size_t count, std::int64_t timestampNs) {
  while (window.begin_frame()) {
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

    const glviz::ImageOptions options{.row_line_step = controls.rowLines ? controls.lineStep : 0};
    if (ImGui::Begin(kBeforeWindow)) glviz::image(before, options);
    ImGui::End();
    if (ImGui::Begin(kAfterWindow)) glviz::image(after, options);
    ImGui::End();

    window.end_frame();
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
  bool show(const orb::StereoImages& raw, const RectifiedPair& rectified, std::size_t index, std::size_t count,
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
  const StereoMaps maps{.left = buildMaps(cfg.left, expectedSize), .right = buildMaps(cfg.right, expectedSize)};

  const std::size_t nFrames = opts.maxFrames == 0 ? pairs->size() : std::min(opts.maxFrames, pairs->size());

#ifdef ORB_HAVE_VIEWER
  std::optional<Viewer> viewer;
  if (opts.show) {
    auto window = glviz::Window::create(
        {.title = "stereo_euroc: rectification check", .dock_rows = {kBeforeWindow, kAfterWindow}});
    if (!window) {
      spdlog::error("cannot open the viewer: {}", window.error().message);
      return EXIT_FAILURE;
    }
    viewer.emplace(std::move(*window), opts.lineStep);
    spdlog::info("viewer: OpenGL {}", viewer->window.gl_version());
  }
#endif

  double totalMs = 0.0;
  std::size_t processed = 0;

  for (std::size_t i = 0; i < nFrames; ++i) {
    const orb::StereoPairPaths& paths = (*pairs)[i];

    const auto images = orb::load_stereo_images(paths);
    if (!images) {
      spdlog::error("{}", images.error().message);
      return EXIT_FAILURE;
    }

    const auto start = std::chrono::steady_clock::now();
    const RectifiedPair rectified = rectify(*images, maps);
    const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - start).count();

    if (const auto valid = validate(rectified, expectedSize); !valid) {
      spdlog::error("frame {} (t={}): {}", i, paths.timestamp_ns, valid.error());
      return EXIT_FAILURE;
    }

    totalMs += ms;
    ++processed;
    spdlog::debug("frame {} t={} rectify {:.3f} ms", i, paths.timestamp_ns, ms);

    if (!opts.outputDir.empty() && i % opts.saveEvery == 0) {
      const auto saved = saveCheckImage(opts.outputDir, paths.timestamp_ns, rectified, opts.lineStep);
      if (!saved) {
        spdlog::error("{}", saved.error());
        return EXIT_FAILURE;
      }
      spdlog::debug("saved {}", saved->string());
    }

#ifdef ORB_HAVE_VIEWER
    if (viewer && !viewer->show(*images, rectified, i, nFrames, paths.timestamp_ns)) {
      break;
    }
#endif
  }

  if (processed > 0) {
    spdlog::info("rectified {} pairs, mean {:.3f} ms per pair", processed, totalMs / static_cast<double>(processed));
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

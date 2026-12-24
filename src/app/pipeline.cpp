#include "app/pipeline.hpp"

#include "app/frame_stats.hpp"
#include "app/options.hpp"
#include "bow/vocabulary.hpp"
#include "core/config.hpp"
#include "core/playback_gate.hpp"
#include "core/profiling.hpp"
#include "features/orb_extractor.hpp"
#include "io/depth_overlay.hpp"
#include "io/euroc_loader.hpp"
#include "io/map_file.hpp"
#include "io/session_file.hpp"
#include "io/stereo_rectifier.hpp"
#include "io/tum_writer.hpp"
#include "map/frame.hpp"
#include "map/keyframe.hpp"
#include "map/map.hpp"
#include "tracking/tracker.hpp"

#include <opencv2/core.hpp>
#include <opencv2/core/hal/interface.h>
#include <opencv2/core/types.hpp>
#include <opencv2/imgcodecs.hpp>
#include <opencv2/imgproc.hpp>
#include <spdlog/spdlog.h>

#include <algorithm>
#include <cassert>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <expected>
#include <filesystem>
#include <format>
#include <memory>
#include <ratio>
#include <stop_token>
#include <string>
#include <string_view>
#include <system_error>
#include <thread>
#include <utility>
#include <vector>

namespace orb::app {

namespace {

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
  for (int row = lineStep; row < color.rows; row += lineStep) {
    cv::line(color, cv::Point{0, row}, cv::Point{color.cols - 1, row}, green, 1);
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

}  // namespace

std::expected<Setup, std::string> loadSetup(const Options& opts) {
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

  std::shared_ptr<const orb::Vocabulary> vocabulary;
  if (!opts.vocabPath.empty()) {
    auto loaded = orb::Vocabulary::load(opts.vocabPath);
    if (!loaded) {
      return std::unexpected(loaded.error().message);
    }
    spdlog::info("vocabulary: k={} L={}, {} words", loaded->branching(), loaded->levels(), loaded->wordCount());
    vocabulary = std::make_shared<const orb::Vocabulary>(std::move(*loaded));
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
      .vocabulary = std::move(vocabulary),
      .nFrames = nFrames,
  };
}

std::expected<void, std::string> Pipeline::processFrame(std::size_t frameIndex) {
  ORB_ZONE("processFrame");
  assert(frameIndex < setup.nFrames);
  const orb::StereoPairPaths& stereoPaths = setup.pairs.at(frameIndex);

  const auto stereoImages = orb::load_stereo_images(stereoPaths);
  if (!stereoImages) {
    return std::unexpected(stereoImages.error().message);
  }

  auto rectifiedImages = rectify(frameIndex, stereoPaths.timestamp_ns, *stereoImages);
  if (!rectifiedImages) {
    return std::unexpected(rectifiedImages.error());
  }

  if (opts.dropCount > 0 && frameIndex >= opts.dropStart && frameIndex - opts.dropStart < opts.dropCount) {
    // --drop-frames: the camera is "covered" for these frames (black images, no keypoints), not skipped.
    rectifiedImages->left = cv::Mat::zeros(rectifiedImages->left.size(), CV_8UC1);
    rectifiedImages->right = cv::Mat::zeros(rectifiedImages->right.size(), CV_8UC1);
  }

  const bool saveThisFrame = frameIndex % opts.saveEvery == 0;
  if (!opts.outputDir.empty() && saveThisFrame) {
    const auto saved = saveCheckImage(opts.outputDir, stereoPaths.timestamp_ns, *rectifiedImages, opts.lineStep);
    if (!saved) {
      return std::unexpected(saved.error());
    }
    spdlog::debug("saved {}", saved->string());
  }

  const bool dumpDepth = !opts.depthDir.empty() && saveThisFrame;
  if (dumpDepth || opts.track) {
    if (auto analyzed = analyze(frameIndex, stereoPaths.timestamp_ns, *rectifiedImages, dumpDepth); !analyzed) {
      return analyzed;
    }
  }

  if (show != nullptr) {
    show->publish(*stereoImages, *rectifiedImages, frameIndex, setup.nFrames, stereoPaths.timestamp_ns);
  }
  ORB_FRAME_MARK;
  return {};
}

std::expected<void, std::string> Pipeline::finish() const {
  if (processed > 0) {
    spdlog::info("rectified {} pairs, mean {:.3f} ms per pair", processed, totalMs / static_cast<double>(processed));
  }
  if (!opts.track) {
    return {};
  }
  const double perFrame = processed > 0 ? 1.0 / static_cast<double>(processed) : 0.0;
  spdlog::info("tracked {} of {} frames ({} without pose), mean per frame: {:.1f} ms buildFrame, {:.1f} ms tracking",
               trajectory.size(), processed, nLost, buildMs * perFrame, trackMs * perFrame);
  tracker.finish();  // the local mapping thread (--threaded) may still be working on the last keyframes
  const auto [nKeyFrames, nPoints] =
      tracker.map().read([](const Map& map) { return std::pair{map.keyFrames().size(), map.mapPoints().size()}; });
  if (!opts.vocabPath.empty()) {
    spdlog::info("relocalized {} times", nRelocalized);
  }
  spdlog::info("final map: {} keyframes, {} map points", nKeyFrames, nPoints);
  std::vector<TimedPose> finalTrajectory = trajectory;
  if (opts.loopClosing) {
    // Every frame follows its reference keyframe to the corrected map; a culled reference is replaced by the keyframe
    // that took its place (the pose relative to it was stored at culling time). A frame without any survivor keeps its
    // pose.
    finalTrajectory = tracker.map().read([&](const Map& map) {
      std::vector<TimedPose> poses = trajectory;
      for (std::size_t i = 0; i < tracked.size() && i < poses.size(); ++i) {
        const auto resolved = map.resolveReference(tracked.at(i).reference);
        const KeyFrame* alive = resolved ? map.keyFrame(resolved->alive) : nullptr;
        if (alive != nullptr) {
          poses.at(i).pose = (tracked.at(i).tcr * resolved->trelative * alive->tcw).inverse();
        }
      }
      return poses;
    });
    spdlog::info("loops closed: {}", nLoops);
    auto onlinePath = opts.trajectoryPath;
    onlinePath.replace_extension(".online.tum");
    if (const auto written = orb::write_tum_trajectory(onlinePath, trajectory); !written) {
      return std::unexpected(written.error().message);
    }
    spdlog::info("per-frame (uncorrected) trajectory written to {}", onlinePath.string());
  }
  if (const auto written = orb::write_tum_trajectory(opts.trajectoryPath, finalTrajectory); !written) {
    return std::unexpected(written.error().message);
  }
  if (!opts.saveMapPath.empty()) {
    if (const auto saved = tracker.map().read([&](const Map& map) { return orb::saveMap(opts.saveMapPath, map); });
        !saved) {
      return std::unexpected(saved.error().message);
    }
    spdlog::info("map written to {}", opts.saveMapPath.string());
  }
  if (!opts.sessionPath.empty()) {
    if (const auto saved = orb::writeSession(opts.sessionPath, session); !saved) {
      return std::unexpected(saved.error().message);
    }
    spdlog::info("session written to {}", opts.sessionPath.string());
  }
  spdlog::info("trajectory written to {}", opts.trajectoryPath.string());
  return {};
}

std::expected<StereoImages, std::string> Pipeline::rectify(std::size_t frameIndex, std::int64_t timestampNs,
                                                           const StereoImages& images) {
  ORB_ZONE("rectify");
  const auto start = std::chrono::steady_clock::now();
  auto rectified = setup.rectifier.rectify(images);
  const double elapsed = elapsedMs(start);
  if (!rectified) {
    return std::unexpected(std::format("frame {} (t={}): {}", frameIndex, timestampNs, rectified.error().message));
  }
  if (const auto valid = validate(*rectified, setup.expectedSize); !valid) {
    return std::unexpected(std::format("frame {} (t={}): {}", frameIndex, timestampNs, valid.error()));
  }

  totalMs += elapsed;
  ++processed;
  spdlog::debug("frame {} t={} rectify {:.3f} elapsed", frameIndex, timestampNs, elapsed);
  return std::move(*rectified);
}

std::expected<void, std::string> Pipeline::analyze(std::size_t frameIndex, std::int64_t timestampNs,
                                                   const StereoImages& rectified, bool dumpDepth) {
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
    track(frameIndex, timestampNs, frame, frameBuildMs);
  }
  return {};
}

void Pipeline::track(std::size_t frameIndex, std::int64_t timestampNs, const Frame& frame, double frameBuildMs) {
  const auto trackStart = std::chrono::steady_clock::now();
  const orb::TrackingResult result = tracker.track(frame);
  const double frameTrackMs = elapsedMs(trackStart);
  trackMs += frameTrackMs;
  session.push_back({.timestampNs = timestampNs,
                     .state = static_cast<orb::SessionState>(result.state),
                     .tWc = result.tcw.inverse(),
                     .numKeypoints = static_cast<std::int32_t>(frame.keypoints.size()),
                     .numStereoMatches = static_cast<std::int32_t>(countStereoMatches(frame)),
                     .numMatches = result.numMatches,
                     .numInliers = result.numInliers,
                     .keyFrameInserted = result.keyFrameInserted,
                     .buildMs = frameBuildMs,
                     .trackMs = frameTrackMs});
  if (result.relocalized) {
    ++nRelocalized;
    spdlog::info("frame {} (t={}): relocalized", frameIndex, timestampNs);
  }
  if (result.state == orb::TrackingState::ok) {
    // The trajectory is T_wc (camera center and orientation in the world), as evo expects.
    trajectory.push_back({.timestamp_ns = timestampNs, .pose = result.tcw.inverse()});
    tracked.push_back({.timestampNs = timestampNs, .reference = result.referenceKeyFrame, .tcr = result.tcr});
    if (result.loopClosed) {
      ++nLoops;
    }
    if (show != nullptr) {
      show->addEstimatedPose(timestampNs, trajectory.back().pose);
    }
  } else {
    ++nLost;
  }
  if (show != nullptr) {
    // Under the map's read lock: the overlay copies what it needs from the map and keeps no reference to it.
    tracker.map().read([&](const orb::Map& map) {
      show->setTracking(frame, result, map, setup.expectedSize, frameBuildMs, frameTrackMs, nLost, frameIndex);
    });
  }
}

bool runPlain(Pipeline& pipeline) {
  for (std::size_t index = 0; index < pipeline.frameCount(); ++index) {
    if (const auto done = pipeline.processFrame(index); !done) {
      spdlog::error("{}", done.error());
      return false;
    }
  }
  return true;
}

/// --show: the window runs here (main thread), the frame loop on a worker `std::jthread`. The worker publishes each
/// frame, then waits on the gate (paused at the start: Step or Play advances). Closing the window requests a stop,
/// which wakes the worker wherever it waits; it is joined before the trajectory is written.
bool runShown(Pipeline& pipeline, ShowSession& session) {
  orb::PlaybackGate gate(pipeline.autoplay());  // paused at the start unless --autoplay
  bool failed = false;                          // written by the worker, read after join()
  std::jthread worker([&](const std::stop_token& stop) {
    const std::size_t nFrames = pipeline.frameCount();
    for (std::size_t index = 0; index < nFrames && !stop.stop_requested(); ++index) {
      if (const auto done = pipeline.processFrame(index); !done) {
        spdlog::error("{}", done.error());
        failed = true;
        break;
      }
      if (index + 1 < nFrames && !gate.waitForNext(stop)) {
        break;
      }
    }
    gate.finish();
  });
  session.runWindow(gate);
  worker.request_stop();
  worker.join();
  return !failed;
}

}  // namespace orb::app

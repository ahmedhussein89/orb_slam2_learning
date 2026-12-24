/// @file
/// The frame loop of `stereo_euroc`: one-time `Setup`, the per-frame `Pipeline`, and the plain and window runners.
#pragma once

#include "app/options.hpp"
#include "app/show_session.hpp"
#include "core/playback_gate.hpp"
#include "features/orb_extractor.hpp"
#include "io/euroc_loader.hpp"
#include "io/session_file.hpp"
#include "io/stereo_rectifier.hpp"
#include "io/tum_writer.hpp"
#include "map/frame.hpp"
#include "tracking/tracker.hpp"

#include <opencv2/core.hpp>

#include <cstddef>
#include <cstdint>
#include <expected>
#include <memory>
#include <string>
#include <vector>

namespace orb::app {

/// Everything loaded and built once before the frame loop. The pipeline references it, so it must outlive the pipeline.
struct Setup final {
  std::vector<orb::StereoPairPaths> pairs;  ///< Image paths and timestamps, in time order.
  orb::StereoRectifier rectifier;           ///< Rectification maps of the sequence.
  orb::StereoCamera stereoCamera;           ///< Rectified camera.
  orb::FrameParams frameParams;
  orb::OrbExtractor extractor;
  cv::Size expectedSize;                              ///< Size of the rectified images.
  std::shared_ptr<const orb::Vocabulary> vocabulary;  ///< --vocab, or null.
  std::size_t nFrames = 0;  ///< Number of frames to process (`pairs.size()` limited by `Options::maxFrames`).
};

/// Loads the settings and the sequence, creates the output directories and builds the rectifier and the extractor.
/// Logs the sequence and camera summary. The error is the message to log.
/// @param opts Parsed options.
[[nodiscard]] std::expected<Setup, std::string> loadSetup(const Options& opts);

/// Everything the frame loop needs and keeps: load, rectify, (build a frame, track), optionally hand the result to the
/// window. The same `processFrame` serves the plain loop and the worker thread of --show, so the output is the same.
class Pipeline final {
  static TrackerParams trackerParams(const Options& options, const Setup& loaded) {
    TrackerParams params;
    params.vocabulary = loaded.vocabulary;
    params.localBa = options.localBa;
    params.localMapping = options.localMapping;
    params.loopClosing = options.loopClosing;
    params.loopClosingParams.threadedGlobalBa = options.threadedGlobalBa;
    params.threaded = options.threaded;
    return params;
  }

 public:
  /// @param options Parsed options.
  /// @param loaded Result of `loadSetup`.
  /// @param showSession The window, or null.
  Pipeline(const Options& options, const Setup& loaded, ShowSession* showSession)
      : opts(options), setup(loaded), show(showSession), tracker(trackerParams(options, loaded)) {}

  /// Number of frames the loop processes (`Setup::nFrames`).
  [[nodiscard]] std::size_t frameCount() const { return setup.nFrames; }

  /// True when --autoplay is set (the window starts playing instead of paused).
  [[nodiscard]] bool autoplay() const { return opts.autoplay; }

  /// Handles frame `frameIndex`. The error is the message to log; the caller stops the loop on it.
  /// @pre Frames are processed in order, from one thread at a time.
  [[nodiscard]] std::expected<void, std::string> processFrame(std::size_t frameIndex);

  /// Logs the totals and writes the --track trajectory. The error is the message to log.
  [[nodiscard]] std::expected<void, std::string> finish() const;

 private:
  const Options& opts;          ///< Not owned; must outlive the pipeline.
  const Setup& setup;           ///< Not owned; must outlive the pipeline.
  ShowSession* show = nullptr;  ///< Not owned. Null without --show.

  /// Rectifies and validates the raw pair of frame `frameIndex` and adds the rectification time to the totals. The
  /// error names the frame.
  /// @param images Raw pair as loaded.
  [[nodiscard]] std::expected<StereoImages, std::string> rectify(std::size_t frameIndex, std::int64_t timestampNs,
                                                                 const StereoImages& images);

  /// Builds the frame of the rectified pair (features + stereo depth) once; it serves both the depth dump and the
  /// tracker. The error is the message to log.
  /// @param dumpDepth Also save the depth overlay to `Options::depthDir`.
  [[nodiscard]] std::expected<void, std::string> analyze(std::size_t frameIndex, std::int64_t timestampNs,
                                                         const StereoImages& rectified, bool dumpDepth);

  /// --track: tracks `frame`, records its pose T_wc (or counts it lost) and hands the result to the window.
  /// @param frameBuildMs Time of `buildFrame` for this frame [ms].
  void track(std::size_t frameIndex, std::int64_t timestampNs, const Frame& frame, double frameBuildMs);

  double totalMs = 0.0;       // Sum of the per-frame rectification times [ms].
  std::size_t processed = 0;  // Frames rectified so far.

  // Tracking (--track): one tracker for the whole sequence; poses are collected and written at the end.
  Tracker tracker;
  std::vector<TimedPose> trajectory;
  /// One entry per tracked frame: where it sat relative to its reference keyframe (--loop-closing rebuilds the
  /// trajectory from the final keyframe poses).
  struct TrackedFrame final {
    std::int64_t timestampNs = 0;
    KeyFrameId reference;
    Sophus::SE3d tcr;
  };
  std::vector<TrackedFrame> tracked;
  std::size_t nLoops = 0;
  std::vector<SessionRecord> session;  // one record per tracked frame, written by finish()
  std::size_t nLost = 0;
  std::size_t nRelocalized = 0;  // frames whose pose came from relocalization
  double buildMs = 0.0;          // buildFrame: features + stereo matching
  double trackMs = 0.0;          // Tracker::track only
};

/// No window: the plain single-thread loop, nothing is handed to another thread. Returns false after a fatal error
/// (already logged).
[[nodiscard]] bool runPlain(Pipeline& pipeline);

/// --show: the window runs here (main thread), the frame loop on a worker `std::jthread`. The worker publishes each
/// frame, then waits on the gate (paused at the start: Step or Play advances). Closing the window requests a stop,
/// which wakes the worker wherever it waits; it is joined before the trajectory is written.
[[nodiscard]] bool runShown(Pipeline& pipeline, ShowSession& session);

}  // namespace orb::app

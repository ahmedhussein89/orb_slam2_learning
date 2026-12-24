/// @file
/// Command line options of the `stereo_euroc` app.
#pragma once

#include <cstddef>
#include <expected>
#include <filesystem>
#include <span>
#include <string>

namespace orb::app {

inline constexpr std::size_t kDefaultSaveEvery = 50;  ///< Default of `Options::saveEvery`.
inline constexpr int kDefaultLineStep = 20;           ///< Default of `Options::lineStep` [px].

/// Parsed command line. Flags with a `--name` form are named in the field comments.
struct Options final {
  std::filesystem::path settingsPath;  ///< Camera settings file (`EuRoC.yaml`, OpenCV YAML format).
  std::filesystem::path sequenceDir;   ///< EuRoC sequence directory (ASL format).
  std::filesystem::path outputDir;     ///< Where the saved image pairs go.
  std::filesystem::path depthDir;      ///< Empty = no depth overlay dump.
  std::filesystem::path trajectoryPath{"trajectory_tum.txt"};  ///< TUM output of --track.
  std::size_t maxFrames = 0;                                   ///< 0 = all frames.
  std::size_t saveEvery = kDefaultSaveEvery;                   ///< Save every N-th pair to `outputDir` and `depthDir`.
  int lineStep = kDefaultLineStep;  ///< Row spacing of the check lines drawn on saved pairs [px].
  bool verbose = false;             ///< Verbose logging.
  std::string layoutPath;           ///< ImGui layout file of --show (UTF-8). Empty = the layout is not saved.
  bool show = false;
  bool autoplay = false;  ///< --show: start playing without pressing P.
  bool track = false;
  bool localBa = false;       ///< --local-ba: run local BA after each keyframe insertion (with --track).
  bool localMapping = false;  ///< --local-mapping: run the full single-thread local mapping step (with --track).
  bool threaded = false;      ///< --threaded: local mapping on its own thread (with --local-mapping).
  bool loopClosing = false;   ///< --loop-closing: close loops after each keyframe (with --local-mapping and --vocab).
  bool threadedGlobalBa = false;  ///< --threaded-global-ba: the global BA of a loop runs on its own thread.
  std::filesystem::path
      vocabPath;              ///< --vocab: ORBvoc.txt or its binary form (with --track). Empty = no relocalization.
  std::size_t dropStart = 0;  ///< --drop-frames start,count: first frame replaced by a black image ...
  std::size_t dropCount = 0;  ///< ... and how many (0 = none). Simulates a tracking loss (with --track).
  std::filesystem::path saveMapPath;  ///< --save-map: map file written after a --track run. Empty = not written.
  std::filesystem::path sessionPath{"last_session.txt"};  ///< Session file written by --track (empty = off).
  std::filesystem::path replayPath;  ///< --replay: session file to replay; no SLAM computation. Empty = normal run.
};

/// Parses the command line. On `--help` or a bad flag the error is the exit code to return (0 for `--help`).
/// @param args The arguments including the program name (`argv` as a span).
[[nodiscard]] std::expected<Options, int> parseOptions(std::span<char* const> args);

}  // namespace orb::app

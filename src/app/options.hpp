#pragma once

#include <cstddef>
#include <expected>
#include <filesystem>
#include <span>
#include <string>

namespace orb::app {

inline constexpr std::size_t kDefaultSaveEvery = 50;
inline constexpr int kDefaultLineStep = 20;

struct Options final {
  std::filesystem::path settingsPath;
  std::filesystem::path sequenceDir;
  std::filesystem::path outputDir;
  std::filesystem::path depthDir;                              ///< Empty = no depth overlay dump.
  std::filesystem::path trajectoryPath{"trajectory_tum.txt"};  ///< TUM output of --track.
  std::size_t maxFrames = 0;                                   ///< 0 = all frames.
  std::size_t saveEvery = kDefaultSaveEvery;
  int lineStep = kDefaultLineStep;
  bool verbose = false;
  std::string layoutPath;  ///< ImGui layout file of --show (UTF-8). Empty = the layout is not saved.
  bool show = false;
  bool autoplay = false;  ///< --show: start playing without pressing P.
  bool track = false;
};

/// Parses the command line. On `--help` or a bad flag the error is the exit code to return (0 for `--help`).
[[nodiscard]] std::expected<Options, int> parseOptions(std::span<char* const> args);

}  // namespace orb::app

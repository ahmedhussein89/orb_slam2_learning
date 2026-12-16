#include "app/options.hpp"

#include <CLI/CLI.hpp>

namespace orb::app {

std::expected<Options, int> parseOptions(std::span<char* const> args) {
  CLI::App app{"ORB-SLAM2 stereo on EuRoC MAV"};
  Options options;

  app.add_option("-s,--settings", options.settingsPath, "ORB-SLAM2 settings file (EuRoC.yaml)")
      ->required()
      ->check(CLI::ExistingFile);
  app.add_option("-d,--sequence", options.sequenceDir, "EuRoC sequence directory (contains mav0/)")
      ->required()
      ->check(CLI::ExistingDirectory);
  app.add_option("-o,--output", options.outputDir,
                 "Save side-by-side rectified pairs with row lines into this directory");
  app.add_option("--dump-depth", options.depthDir,
                 "Extract ORB features, match stereo and save a depth overlay of every --save-every-th pair here");
  app.add_flag("--track", options.track,
               "Run stereo tracking (motion model, local map, keyframes; no local mapping yet) and write the camera "
               "trajectory");
  app.add_option("--trajectory", options.trajectoryPath,
                 "TUM trajectory written by --track: cam0 pose T_wc per tracked frame (cam0 frame, not the IMU body "
                 "frame: convert with T_BS before evo, see tools/eval)");
  app.add_option("--max-frames", options.maxFrames, "Stop after this many frames (0 = all)");
  app.add_option("--save-every", options.saveEvery, "Save every N-th pair to --output and --dump-depth")
      ->check(CLI::PositiveNumber);
  app.add_option("--line-step", options.lineStep, "Row spacing of the check lines [px]")->check(CLI::PositiveNumber);
  app.add_flag("--show", options.show, "Show raw vs rectified pairs in a window (Space: next, P: play, Esc: quit)");
  app.add_flag("--autoplay", options.autoplay, "With --show: start playing at once instead of paused (no P needed)")
      ->needs("--show");
  app.add_option("--layout", options.layoutPath,
                 "Viewer window layout file (imgui.ini format), saved on exit with --show")
      ->needs("--show");
  app.add_flag("-v,--verbose", options.verbose, "Per-frame debug logging");

  try {
    const int argc = static_cast<int>(args.size());
    char* const* argv = args.data();

    app.parse(argc, argv);
  } catch (const CLI::ParseError& expection) {
    return std::unexpected(app.exit(expection));
  }
  return options;
}

}  // namespace orb::app

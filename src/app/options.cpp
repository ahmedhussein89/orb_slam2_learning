#include "app/options.hpp"

#include <CLI/CLI.hpp>

#include <cstddef>
#include <expected>
#include <iostream>
#include <span>
#include <vector>

namespace orb::app {

std::expected<Options, int> parseOptions(std::span<char* const> args) {
  CLI::App app{"ORB-SLAM2 stereo on EuRoC MAV"};
  Options options;

  app.add_option("-s,--settings", options.settingsPath, "ORB-SLAM2 settings file (EuRoC.yaml)")
      ->check(CLI::ExistingFile);
  app.add_option("-d,--sequence", options.sequenceDir, "EuRoC sequence directory (contains mav0/)")
      ->check(CLI::ExistingDirectory);
  app.add_option("-o,--output", options.outputDir,
                 "Save side-by-side rectified pairs with row lines into this directory");
  app.add_option("--dump-depth", options.depthDir,
                 "Extract ORB features, match stereo and save a depth overlay of every --save-every-th pair here");
  app.add_flag("--track", options.track,
               "Run stereo tracking (motion model, local map, keyframes; local mapping with --local-mapping) and write "
               "the camera "
               "trajectory");
  app.add_flag("--local-ba", options.localBa,
               "With --track: run local bundle adjustment on each new keyframe (single thread, off by default)")
      ->needs("--track");
  app.add_flag("--local-mapping", options.localMapping,
               "With --track: run the full local mapping step on each new keyframe (point and keyframe culling, "
               "triangulation, fusion, local BA; single thread, off by default; supersedes --local-ba)")
      ->needs("--track");
  CLI::Option* threadedFlag =
      app.add_flag(
             "--threaded", options.threaded,
             "With --local-mapping: run local mapping on its own thread (the tracker queues keyframes and goes on). "
             "Not deterministic: compare the median of 5 runs. Off by default (single thread). Cannot be combined "
             "with --loop-closing (it needs the map at rest)")
          ->needs("--local-mapping");
  app.add_option("--vocab", options.vocabPath,
                 "With --track: bag-of-words vocabulary (ORBvoc.txt, or the binary file of vocab_convert). Keyframes "
                 "get a bag of words and a lost tracker relocalizes (off without it)")
      ->needs("--track")
      ->check(CLI::ExistingFile);
  CLI::Option* loopClosingFlag =
      app.add_flag("--loop-closing", options.loopClosing,
                   "With --track --local-mapping --vocab: detect loops on each new keyframe and correct them (Sim3, "
                   "essential graph, global BA; single thread, off by default). The written trajectory is rebuilt from "
                   "the final keyframe poses (the per-frame poses of the run go to <trajectory>.online.tum)")
          ->needs("--local-mapping")
          ->needs("--vocab");
  threadedFlag->excludes(loopClosingFlag);
  app.add_flag("--threaded-global-ba", options.threadedGlobalBa,
               "With --loop-closing: run the global BA of a loop on its own thread and merge the result when it is "
               "done (keyframes added meanwhile follow through the spanning tree). Not deterministic: compare the "
               "median of 5 runs. Off by default (the BA runs inside the loop closing step)")
      ->needs(loopClosingFlag);
  std::vector<std::size_t> dropFrames;
  app.add_option("--drop-frames", dropFrames,
                 "With --track: START,COUNT: the frames START .. START+COUNT-1 are replaced by black images, to "
                 "provoke a tracking loss (tests relocalization)")
      ->needs("--track")
      ->expected(2)
      ->delimiter(',');
  app.add_option("--trajectory", options.trajectoryPath,
                 "TUM trajectory written by --track: cam0 pose T_wc per tracked frame (cam0 frame, not the IMU body "
                 "frame: convert with T_BS before evo, see tools/eval)");
  app.add_option("--save-map", options.saveMapPath, "With --track: write the final map to this file (io/map_file.hpp)")
      ->needs("--track");
  app.add_option("--session", options.sessionPath,
                 "Session file written by --track (per-frame pose, state, counts); empty = not written");
  app.add_option("--replay", options.replayPath,
                 "Replay a session file: no feature extraction, tracking or mapping; writes --trajectory (and feeds "
                 "--show). --settings and --sequence are not needed")
      ->check(CLI::ExistingFile);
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
  if (dropFrames.size() == 2) {
    options.dropStart = dropFrames.at(0);
    options.dropCount = dropFrames.at(1);
  }
  if (options.replayPath.empty() && (options.settingsPath.empty() || options.sequenceDir.empty())) {
    std::cerr << "--settings and --sequence are required unless --replay is given\n";
    return std::unexpected(1);
  }
  return options;
}

}  // namespace orb::app

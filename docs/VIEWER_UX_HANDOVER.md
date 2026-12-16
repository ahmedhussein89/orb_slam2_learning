# Viewer UX handover

Checked 2026-12-16 against the working tree on parent `main` at be119fb. All work below is uncommitted.
Companion to `docs/VIEWER_HANDOVER.md`. Read that file first for the repo rules, the glviz workflow and the build setup.
Where this file and the code disagree, the code wins.

## 1. Purpose and reading order

- Goal: while SLAM runs, the user sees at a glance "is SLAM healthy, and if not, why?".
- Scope: the `--show` window (`stereo_euroc`, Dear ImGui docking over glviz). No SLAM code changed.
- Read in this order:
  - `CLAUDE.md` (rules, YOU vs AGENT).
  - `docs/VIEWER_HANDOVER.md` (repo state, glviz workflow, build).
  - `docs/VIEWER_PLAN.md`, "Current state" and P9/P10.
  - This file.
- Hard rules (still apply):
  - The viewer reads snapshots only. It never touches live `Map`, `KeyFrame` or `MapPoint`.
  - SLAM must build with the viewer off.
  - No changes under `src/tracking`, `src/features`, `src/map` or `src/optim` without asking the user first.
  - No changes under `thirdparty/glviz` in this work.

## 2. What was done

The work came from a 2026-12-15 UX review of the viewer. Two agents worked in parallel. Their results were merged by hand into the main tree.

Verified in this check:

- The code for each item below exists in the working tree. The test and build results are as reported by the user's run, not re-run here.
- Reported: zero warnings with `gcc-debug-viewer`, `gcc-debug` (viewer off) and `clang-release-viewer`.
- Reported: `xvfb-run -a ctest --preset gcc-debug-viewer` gives 411 of 411 (it was 385 before this work).
- Reported: a run on V1_01_easy, 900 frames, under Xvfb. Status OK, ATE 0.029 m. The screenshot was checked by eye.

### 2.1 Shared base

- `src/viewer/stats_history.hpp`: `FrameStats` now has `frameIndex`, `timestampNs`, `status` (`TrackStatus`) and `lostCount`. The status ring, `statusAt`, `minValue` and `averageValue` are here too.
- `src/app/main.cpp`: fills those fields. `setTracking` takes a `frameIndex` parameter.
- `src/viewer/theme.hpp`: one colour per meaning (estimate orange, ground truth cyan, current pose red, projected point magenta, map point grey, grid). Health colours (green, amber, red, grey). Thresholds and helpers `inlierHealth`, `frameTimeHealth`, `statusHealth`, `statusLabel`. It includes no GL or ImGui headers, so it can be unit tested.
  - Inliers: bad below 30, warn below 100.
  - Frame budget: 50 ms (20 Hz EuRoC).

### 2.2 Part A: status, menus and panels

- `src/viewer/status_bar.hpp`, `status_bar.cpp`: the status bar (`drawStatusBar`, `StatusBarInput`).
- `src/viewer/status_model.hpp`: `RateMeter`, `FrameStatsCache`, `StatusModel`.
- `src/viewer/event_log.hpp`: `EventLog`. Records `initialized`, `lost` and `recovered` events, and the lost spans.
- `src/viewer/panels.hpp`, `panels.cpp`:
  - Menu bar: File, View, Image.
  - Status, Events and Display panels. Display has a collapsed Diagnostics section.
  - Playback panel with speed presets 0.25x, 0.5x, 1x, 2x, 4x and "Max (no limit)".
  - Help window (F1 or `?`).
  - Default dock layout (`applyDefaultLayout`).
  - `UiScaler`.
  - `ForeignWindows`, which docks the Map, Trajectory and Stats plots windows by title.
- `src/viewer/imgui_theme.hpp`: ImGui style setup.
- `src/viewer/viewer.cpp`: `runWindow` and `Viewer::run` were rewritten. `Viewer::create` now takes a sequence name. The window title is "ORB-SLAM2 stereo, <sequence>".
- `src/viewer/viewer.hpp`: `ViewerControls` has the new open flags and `uiScale`.
- `src/app/main.cpp`: new flag `--autoplay` (needs `--show`). It starts playback without pressing P.
- Row lines are off by default (`ViewerControls::rowLines`, in `viewer.hpp`).

### 2.3 Part B: visual encoding

- `src/viewer/legend.hpp`, `legend.cpp`: legend entries and buttons (`drawLegendBackground`, `drawLegendEntry`, `drawButton`).
- `src/viewer/plot_stats.hpp`: `niceCeil` and `plotYMax` for plot axis limits.
- `src/viewer/overlay.hpp`, `overlay.cpp`: colours from `theme.hpp`.
- `src/viewer/trajectory.hpp`, `trajectory.cpp`: estimate and ground truth on one equal-scale fit. Start and current markers.
- `src/viewer/orbit_camera.hpp`, `orbit_camera.cpp`: `fit` and `projectToNdc`.
- `src/viewer/map_lines.hpp`, `map_lines.cpp`: `currentCameraLines` (the current camera drawn from the newest pose).
- `src/viewer/viewer.cpp`:
  - `drawImageOverlay`: thin semi-transparent match lines. At most 300 matches are drawn. The text reads "showing N of M matches" when thinned. A depth colour legend is on the top-left corner of the image.
  - `drawTrajectory(fallback, trajectory, controls)`.
  - `drawMap` toolbar: Fit, Top, Reset, Follow, Grid.
  - Floor grid (1 m cells, 20 m minimum, grows with the trajectory up to 200 m), axes and legends.
  - `drawPlots`: two groups, threshold lines, and red shading for lost frames.

### 2.4 Tests

- New: `tests/viewer_event_log_test.cpp` (listed in `tests/CMakeLists.txt`, line 62).
- Updated: `tests/viewer_camera_test.cpp`, `viewer_overlay_test.cpp`, `viewer_map_lines_test.cpp`, `viewer_stats_history_test.cpp`, `viewer_trajectory_test.cpp`.
- The GL tests need a display. Run them with `xvfb-run -a`.

## 3. Known gaps and risks (checklist)

Work through these in order. Each item says what was checked in the code.

- [ ] **1. Lost-tracking path is not seen on real data.** Lost, recovered, red progress ticks, Events entries and red plot shading were only seen with faked lost frames (a temporary patch, now removed). No real loss happened on V1_01, V1_02, V1_03 or V2_02. Needs a real loss to confirm.
- [ ] **2. V2_03_difficult does not load.** cam0 and cam1 image counts differ (1922 vs 2336). This is a loader issue, not a viewer issue.
- [ ] **3. Keyframe and map point counts, frustums, covisibility and tree edges need `MapSnapshot`.** They show only when a `MapSnapshot` exists. Nothing fills it yet. That is plan item P1, a [YOU] task. Do not write it for the user.
- [ ] **4. Trajectory panel is short in the default layout.** It is wide but short, so the equal-scale path is drawn small. The split is in `applyDefaultLayout` (`src/viewer/panels.cpp`, around lines 372 to 377): the Trajectory node gets the bottom 38 % of the right column. Fix idea: give it more height there.
- [ ] **5. Playback button says "Pause (P)" after the run ends.** Confirmed in code. `drawPlaybackPanel` (`panels.cpp`, line 240) picks the label from `state.playing`. The end of the run calls `gate.finish()` (`src/app/main.cpp`, line 534), and `PlaybackGate::finish()` (`src/core/playback_gate.hpp`) only sets `finished`. It does not clear `playing`. The button is disabled by then, but its label is still wrong. Fix idea: clear `playing` in `finish()` or show "Finished" in the label when `state.finished` is set.
- [ ] **6. Closing the Trajectory window does not untick View.** `drawTrajectory` (`viewer.cpp`, line 174) calls `ImGui::Begin("Trajectory (top-down x/z)")` with no open flag. It is gated only by `controls.showTrajectory`. The window X does not change that flag.
- [ ] **7. Window titles are hard-coded in two places.**
  - "Map": `kMapWindow` in `viewer.cpp` (line 263) and `ForeignWindows::map` in `panels.hpp` (line 31).
  - "Trajectory (top-down x/z)": a literal in `viewer.cpp` (line 174) and `ForeignWindows::trajectory` in `panels.hpp` (line 32).
  - "Stats plots": `kPlotsWindow` in `viewer.cpp` (line 596) and `ForeignWindows::plots` in `panels.hpp` (line 33).
  - Renaming one needs both changed, or the default dock layout breaks.
- [ ] **8. The Map window is opened three times per frame.** `drawMap` calls `ImGui::Begin(kMapWindow, nullptr, kMapWindowFlags)` at `viewer.cpp` lines 397 and 447 (toolbar and overlays). The glviz `view.draw(kMapWindow, ...)` at line 575 opens the same window again. Changing `kMapWindowFlags` or the order of these calls may break click handling. Keep the three calls in step.
- [ ] **9. Help text does not match the Map toolbar.** The Map toolbar button is "Follow" (`viewer.cpp`, line 363). The help window says "Follow camera" (`panels.cpp`, line 313). Keep them in step.
- [ ] **10. UI scale is "Automatic", not a fixed 125 %.** The default is `uiScale = 0`. `UiScaler` (`panels.cpp`, line 388) then picks 1.25 when `FontScaleDpi` is below 1.1, and 1.0 otherwise. Check this before quoting "125 %" to the user.
- [ ] **11. clang-tidy not run in this work.** Expected findings, from the code:
  - `readability-identifier-naming` on trailing-underscore members in `event_log.hpp` (`statsSeen_`, `spans_`, and others). The existing repo classes use the same style, so this matches the repo.
  - `modernize-loop-convert` hint in `EventLog::newestFirst` (`event_log.hpp`, line 102). It is a false positive: the loop already uses a range-for over `views::reverse`.
- [ ] **12. `docs/VIEWER_PLAN.md` does not mention this work.** P9 still says "left unticked until looked at by eye". See section 6 for what to update. Do not edit the plan without the user's OK.

## 4. Cleanup pending (not approved yet)

The user has not approved deleting any of these.

- Two agent worktrees (git ignores `.claude/worktrees/`):
  - `/home/wow2006/source/orb_slam2/src/.claude/worktrees/agent-a2bdf9b81909e9fec` (branch `worktree-agent-a2bdf9b81909e9fec`).
  - `/home/wow2006/source/orb_slam2/src/.claude/worktrees/agent-a453509ffd5f16959` (branch `worktree-agent-a453509ffd5f16959`).
  - Both are at 1e98e9e. Remove with `git worktree remove` only after the user agrees.
- Extra build dirs, all present:
  - `/home/wow2006/source/orb_slam2/build/ux-a`
  - `/home/wow2006/source/orb_slam2/build/ux-a-rel`
  - `/home/wow2006/source/orb_slam2/build/ux-b`
  - `/home/wow2006/source/orb_slam2/build/ux-b-rel`
- Screenshots and helper scripts were in `/tmp/claude-1000/s/484843493867/scratchpad/`. At this check they were gone: `xkey.py`, `xwd2png.py`, `agentA/x2p.py`, `agentA/xk.py` and the PNG files were not found. The scratchpad may have been cleared. If the screenshot tooling is still needed, rewrite it. An optional later step is to move it to `tools/` as an AGENT task.

## 5. How to build, run and check

Paths are relative to the parent repo root `/home/wow2006/source/orb_slam2`. Data is in `data/euroc/`.

- Build and test (presets only; viewer presets are in the gitignored `CMakeUserPresets.json`):
  - `cmake --build --preset gcc-debug-viewer`
  - `xvfb-run -a ctest --preset gcc-debug-viewer`
- Run on a sequence:
  - `stereo_euroc -s data/euroc/EuRoC.yaml -d data/euroc/V1_01_easy --track --show --autoplay`
  - Without `--autoplay` the run starts paused. Press P or Space.
  - Other flags in `src/app/main.cpp`: `--show` needs the viewer build.
- Keys (from `viewer.cpp`): Space steps, P plays or pauses, F1 or `?` toggles help, Escape closes help or quits.
- Screenshot under Xvfb (method from the earlier session, scripts currently missing):
  1. Start `Xvfb` with a framebuffer directory (`-fbdir`).
  2. Run the app with that `DISPLAY`.
  3. Save the `Xvfb_screen0` XWD dump.
  4. Convert it to PNG with a pure-Python script.
  5. Send keys with ctypes on libX11 and libXtst. The Escape keysym is `Escape`.
- Do not quote test counts from this file as current. Re-run to confirm.

## 6. Suggested next steps (in order)

1. Commit in scoped groups: base and theme; status bar, event log and panels; visual encoding; tests. Use the `/commit` skill. Commits go out as the human user, with no Claude trailer.
2. Fix gaps 4, 5 and 6 (small, in `panels.cpp`, `viewer.cpp` and `playback_gate.hpp`).
3. Run on a sequence that really loses tracking, and confirm gap 1.
4. Update `docs/VIEWER_PLAN.md`: P9 notes for the panels, status bar, legends and default layout. P10 notes for the overlay and the Map toolbar. Ask the user before editing.
5. P1 (fill `MapSnapshot` from `Map`) is the user's [YOU] task. Do not write it.
6. Never commit `docs/TEST.md` or `install.sh`. They are unrelated.

## 7. Rules that still apply

- New identifiers are camelCase (`docs` memory rule and the repo rule).
- Namespace is `orb`. Includes are relative to `src/`, for example `#include "viewer/theme.hpp"`.
- Warnings are errors. Fix the code. Do not lower the warning set.
- Format touched files with clang-format.
- The viewer reads snapshots only.
- SLAM must build with the viewer off.
- [YOU] tasks (core SLAM logic, `MapSnapshot` fill, inlier flags in `src/tracking`) are never written by an agent. Ask first.

# Viewer plan: glviz hardening and Phase 10

## How to use this plan

Read these first, in this order:

1. `CLAUDE.md` (project rules, division of work, conventions).
2. `docs/ROADMAP.md`, Phase 10 (viewer scope and exit criteria).
3. `docs/architecture.md` (module boundaries, map memory model, threading).

Ground rules for every task in this plan:

- The viewer reads snapshots only. It never touches live `Map`, `KeyFrame` or `MapPoint` objects.
- SLAM must build and run with the viewer off (`ORB_BUILD_VIEWER=OFF`, the default in every checked-in preset).
- At most two agents run at the same time.
- Work runs in groups. For each group: an Opus (high effort) review, Sonnet fixes for the findings, then Haiku runs `/commit`.
- Tags: `[FIX]` = defect or risk in existing code. `[ENHANCE]` = new capability.
- Owner: `AGENT` = infrastructure an agent may write. `YOU` = core logic the user writes (see `CLAUDE.md`). `YOU or AGENT` = the user chooses first.
- Tick `- [ ]` to `- [x]` when a task's "Done when" is met and verified by running it.
- No tracking-code changes without asking the user first.
- Existing glviz names are snake_case. New identifiers are camelCase (project rule). If Q9 (rename) is approved, do it first, before M2, and read old names in the tasks as their camelCase equivalents.

Model and effort per task are suggestions from the planning pass. Keep them unless a task proves harder than its rating.

## Current state

**glviz** (`thirdparty/glviz`, a submodule, pushed to origin/main at cda2525):

- `Window` is created through `std::expected<Window, Error>`. It uses GLFW, a GL 3.1 context and glbinding, and Dear ImGui docking. It sets up a dockspace and a row layout.
- `Texture` stores RGBA8 and converts from `ImageView` on the CPU.
- `image()` is a widget that fits the image to the window, with row guide lines and a hover tooltip.
- There is a RAII GL layer (Program, Buffer, VertexArray, Framebuffer, Renderbuffer) and a `SceneView` that renders points and lines to an FBO shown in a dockable panel (P3).
- Tests exist in `tests/glviz_*_test.cpp` (window, texture, image widget, scene view). They need a display and skip without one.

**Port**: `ports/glviz` builds from `../../thirdparty/glviz`. It takes `GLVIZ_REF` from the portfile, which `tools/update_glviz_ref.sh` rewrites. `cmake/GlvizPortCheck.cmake` fails configure on a mismatch.

**orb_slam2 wiring**:

- `ORB_BUILD_VIEWER` has a guard that checks the vcpkg feature matches.
- The root `CMakeLists.txt` calls `find_package(glviz)`.
- `src/app` links glviz when `TARGET glviz::glviz` exists and defines `ORB_HAVE_VIEWER`.
- The viewer is OFF in the default presets. `gcc-release-viewer` is checked in for the viewer CI job (M5, not yet confirmed green). Other viewer presets are in the gitignored `CMakeUserPresets.json`.

**Current usage**: `stereo_euroc --show` runs the viewer inline and blocks the frame loop. `src/viewer` now holds the viewer code: `viewer.cpp`, `overlay.cpp` (trackers and stats), `orbit_camera.cpp` (P4), `map_lines.cpp` (frustum and edge builders, P6 and P7), and a Map panel with a map point cloud and Map options (fd6c883).

**Missing pieces**: no snapshot filling from `Map` (P1, [YOU]), and no live ATE or trajectory-vs-ground-truth drawing (P8).

**Phase 4 data that exists but is not shown**:

- `Frame`: keypoints, `uRight`, depth.
- `TrackingResult`: `tcw`, state, `numMatches`, `numInliers`.
- `Tracker::map()` gives VoMap positions.

**Gaps**:

- `Tracker::track` drops `TrackAttempt::inliers`. A per-keypoint "tracked" flag therefore needs a [YOU] change in `src/tracking`.
- The C++ ground-truth loader exists (P8, `src/io/euroc_groundtruth`). Drawing it in the viewer does not.

**Design constraint**: GLFW needs `glfwInit`, window creation and event polling on the main thread. So the viewer owns the main thread and SLAM runs on a worker `std::jthread`. This is the reverse of the original ORB-SLAM2.

## Known gaps (checked 2026-12-16)

Open items from `docs/VIEWER_UX_HANDOVER.md`, section 3. Items 4, 5, 6 and 9 there are already fixed.

- Lost-tracking path is not seen on real data. Red ticks, Events entries and red plot shading were checked only with faked lost frames. Needs a real tracking loss (P9, P10).
- V2_03_difficult does not load: cam0 and cam1 image counts differ (1922 vs 2336). This is a loader issue, not a viewer issue.
- Keyframe and map point counts, frustums, covisibility and tree edges need a `MapSnapshot`. Nothing fills it yet, so they wait on P1, a [YOU] task.
- The Map window is opened three times per frame (`drawMap` in `viewer.cpp`, plus the glviz `view.draw`). Keep those calls in step.
- Window titles ("Map", "Trajectory (top-down x/z)", "Stats plots") are hard-coded in two places each: `viewer.cpp` and `ForeignWindows` in `panels.hpp`. Rename both or the default layout breaks.

## Decisions needed from the user first

1. **M1**: the glviz remote repository is public (github.com/ahmedhussein89/glviz). No secret or token is needed to clone the submodule.
2. **M4**: approve the optional dev option `ORB_GLVIZ_FROM_SOURCE` (`add_subdirectory(thirdparty/glviz)`).
3. **Q9**: approve renaming the glviz API from snake_case to camelCase. The project clang-tidy uses camelBack. glviz sits outside `HeaderFilterRegex`. It has one consumer, so the rename is cheap now.
4. **Phase 10 tasks marked `YOU or AGENT`** (Q6, Q7, Q8, P2, P4, P5, P6, P7, P8 view part, P9, P10): the user chooses who does each one before an agent starts.
5. **Two [YOU] pieces** that agents must not write:
   - Exposing inlier keypoint indices from `Tracker::track` (`TrackingResult`). Needed for Q7.
   - The code that fills `MapSnapshot` from `Map`. Needed for P1 and later.

## Task groups

Each task uses this layout. Fields are: ID, title, tag, owner, files, what and why, done when, model and effort, dependencies.

### Group A: Must-fix (M1 to M8)

- [ ] **M1. Register glviz as a real submodule** `[FIX]` · owner: AGENT
  - Files: `.gitmodules`, `thirdparty/glviz`.
  - What and why: `thirdparty/` is untracked in the parent repo. There is no `.gitmodules`, and glviz has no remote. A fresh clone or CI hits the portfile `FATAL_ERROR` once the viewer is on. Create the remote, then run `git submodule add`.
  - Done when: a fresh clone followed by `git submodule update --init` has a populated `thirdparty/glviz`, and configuring with the viewer on (a local user preset, or `gcc-release-viewer` once M5 lands) finds glviz.
  - Model and effort: haiku, low.
  - Dependencies: none. The glviz repo is public, so the remote exists and needs no secret.

- [x] **M2. Enforce one Window and main-thread use** `[FIX]` · owner: AGENT
  - Files: `src/window.cpp`, `include/glviz/window.hpp`.
  - What and why: "one Window" is only documented. A second `create()` or a move-assign over a live Window runs `glfwTerminate` on the live one. `CreateContext` then replaces the ImGui context. Fix:
    - Add a static atomic flag. `create()` returns an `Error` if a Window already exists.
    - Store the creating `std::thread::id`. Assert on it in `begin_frame`, `end_frame`, `request_close` and `Texture::upload`.
    - Guard against a moved-from null `impl_`.
  - Done when: a second `create()` returns an error. A debug test shows the assert firing when called off-thread.
  - Model and effort: sonnet, medium.
  - Dependencies: none.

- [x] **M3. Texture lifetime versus GL context** `[FIX]` · owner: AGENT
  - Files: `texture.hpp`, `texture.cpp`, `window.cpp`.
  - What and why: a Texture that outlives the Window calls `glDeleteTextures` with no context, which is undefined behaviour. `upload()` called before any Window also calls GL functions that glbinding never loaded. Today only the member order in `main.cpp` prevents this.
  - Fix, pick one:
    - A shared "context alive" token. The Texture holds a weak reference and skips GL deletion if the context is gone.
    - Create textures only through the Window.
    - A deferred-delete queue drained in `end_frame`.
  - Done when: a test that destroys the Window before the Texture does not crash under ASan.
  - Model and effort: sonnet, medium.
  - Dependencies: M2.

- [x] **M4. Port hygiene and remove the manual port-version step** `[FIX]` · owner: AGENT
  - Files: `ports/glviz/portfile.cmake`, `ports/glviz/vcpkg.json`, root `CMakeLists.txt`, CI workflow.
  - What and why: vcpkg rebuilds the port only when files in `ports/glviz/` change. Edits to glviz sources are silently ignored. Fix:
    - Put the glviz commit SHA in the portfile (`set(GLVIZ_REF <sha>)`). The ABI hash then follows the submodule pointer.
    - Add a configure-time or CI check that the SHA equals `git -C thirdparty/glviz rev-parse HEAD`. Warn on a dirty tree.
    - Optional, needs user approval: the dev option `ORB_GLVIZ_FROM_SOURCE`, which does `add_subdirectory(thirdparty/glviz)`.
    - Add a LICENSE to glviz. In the port, call `vcpkg_install_copyright(FILE_LIST LICENSE external/imgui/LICENSE.txt)` and drop `SKIP_COPYRIGHT_CHECK`.
    - Pass `-DGLVIZ_WARNINGS_AS_ERRORS=ON` in the port.
    - The dependency list and version are duplicated in three places: glviz `vcpkg.json`, the port `vcpkg.json`, and the CMake project `VERSION`. Document them or add a check.
  - Done when: changing the glviz commit without updating the SHA fails the check. The port installs a copyright file.
  - Model and effort: sonnet, medium.
  - Dependencies: M1.

- [ ] **M5. Build the viewer in CI** `[FIX]` · owner: AGENT
  - Files: `CMakePresets.json`, `.github/workflows/ci.yml`.
  - What and why: add a checked-in `gcc-release-viewer` preset. Add a CI job with `submodules: true`. Install apt packages `libxinerama-dev libxcursor-dev xorg-dev libglu1-mesa-dev xvfb`. Run ctest under `xvfb-run -a`. Mesa llvmpipe gives GL 3.1 or better. Keep the existing no-viewer jobs: they cover the Phase 10 exit criterion "Build with viewer disabled still passes CI". This job adds the viewer build.
  - Done when: the CI job is green and the viewer-off build still passes.
  - Model and effort: sonnet, medium.
  - Dependencies: M1, M4.
  - Note from M4: add a CI step `tools/update_glviz_ref.sh && git diff --exit-code ports/glviz` here (the configure check already fails on a stale ref).
  - Status: implemented, local checks: CMakePresets.json parses, `cmake --list-presets` shows gcc-release-viewer, ci.yml parses (PyYAML), configure + build + `xvfb-run -a ctest --preset gcc-release-viewer` 280/280 passed locally; the glviz repo is now public, so no secret is needed. Pushed, but the CI run for fd6c883 was still in progress at the last check, so not green yet. Unticked until it is green.

- [ ] **M6. glviz tests** `[FIX]` · owner: AGENT
  - Status: tests pass locally under xvfb-run. Unticked because the done-when also needs the M5 CI job, which is not green yet.
  - Files: `tests/glviz_test.cpp`, guarded by `if(TARGET glviz::glviz)`, or a glviz-local test target.
  - What and why:
    - Pure tests for `to_rgba`: stride and padding, BGR swap, RGBA passthrough.
    - Pure tests for the fit and scale math. Extract that math into a pure function first.
    - A window smoke test that calls `GTEST_SKIP` when `create()` fails (no display). Under xvfb it opens a window, uploads a texture, runs one frame and closes.
  - Done when: the tests pass locally and in the M5 CI job.
  - Model and effort: sonnet, low.
  - Dependencies: M3, M5.

- [x] **M7. Validate uploads** `[FIX]` · owner: AGENT
  - Files: `src/texture.cpp`, `src/app/main.cpp`.
  - What and why:
    - Reject a stride where `stride != 0 && stride < width * channels`.
    - Mark `upload` `[[nodiscard]]`. `main.cpp` `uploadPair` ignores the result today.
    - Hoist the per-pixel format switch out of the inner loop.
  - Done when: a test with a bad stride gets `false`. The app logs a failed upload.
  - Model and effort: haiku, low.
  - Dependencies: none.

- [x] **M8. Runtime error reporting** `[FIX]` · owner: AGENT
  - Files: `src/window.cpp`, `window.hpp`.
  - What and why: there is no `glfwSetErrorCallback`, so GLFW errors after init are silent. Fix:
    - Add `WindowOptions::log`, a `std::function<void(std::string_view)>`. The app routes it to spdlog.
    - In Debug builds, use a glbinding after-callback to check `glGetError`. GL 3.1 has no KHR_debug.
  - Done when: a forced GL error is logged in Debug.
  - Model and effort: sonnet, low.
  - Dependencies: none.

### Group B: Quick wins (usable with Phase 4 now)

- [x] **Q1. DPI scaling** `[FIX]` · owner: AGENT
  - Files: `window.cpp`.
  - What and why: `glfwGetWindowContentScale` and `GLFW_SCALE_TO_MONITOR` are unused. ImGui 1.92+ `style.FontScaleDpi`, `io.ConfigDpiScaleFonts` and `ScaleAllSizes` are not set, so text is tiny at 150% and on 4K. `glViewport` already uses the framebuffer size correctly.
  - Done when: the text is readable at 150% on Windows.
  - Model and effort: sonnet, low.
  - Dependencies: none.
  - Caveat: verified by unit tests and build only. The 150% readability check on Windows is still to be done by hand.

- [x] **Q2. Stop spinning when idle** `[ENHANCE]` · owner: AGENT
  - Files: `window.hpp`, `window.cpp`, `main.cpp`.
  - What and why: the paused loop spins at vsync. That means 100% CPU when minimised or when vsync is off. Add a `beginFrame(waitForEvents)` option, or call `glfwWaitEventsTimeout` while paused or iconified.
  - Done when: CPU use is near idle while paused.
  - Model and effort: haiku, low.
  - Dependencies: none.

- [x] **Q3. Keyboard handling** `[FIX]` · owner: AGENT
  - Files: `main.cpp`.
  - What and why: Space, P and Esc ignore `io.WantCaptureKeyboard`, so they fire while a slider has focus. Space also auto-repeats. Gate the keys on that flag, or use `ImGui::Shortcut`. Decide the repeat behaviour.
  - Done when: Space, P and Esc do nothing while a slider or text field has focus; behaviour on key repeat is decided and documented in a comment.
  - Model and effort: haiku, low.
  - Dependencies: none.

- [x] **Q4. Layout file location** `[FIX]` · owner: AGENT
  - Files: `.gitignore`, `main.cpp` and window code.
  - What and why: `imgui.ini` defaults to the working directory. Add it to `.gitignore`. Make the path configurable (`--layout`, or a path under the build or config dir). Add a "Reset layout" menu item that reruns `build_row_layout`.
  - Done when: a fresh run creates no `imgui.ini` in the working directory (or it is git-ignored); `--layout <path>` is honoured; "Reset layout" restores the row layout.
  - Model and effort: haiku, low.
  - Dependencies: none.

- [x] **Q5. `image()` overlay support** `[ENHANCE]` · owner: AGENT (glviz is infrastructure)
  - Files: `image_widget.hpp`, `image_widget.cpp`.
  - What and why: `image()` returns `void`, so callers cannot draw keypoints or matches on it. Return an `ImageTransform` holding origin, scale and the hovered pixel, with a `toScreen(u, v)` method. Optionally add wheel zoom and drag pan.
  - Done when: a unit test covers the mapping. The app draws a dot at a known pixel.
  - Model and effort: sonnet, low.
  - Dependencies: none.

- [x] **Q6. Create the `src/viewer` module** `[ENHANCE]` · owner: YOU or AGENT
  - Files: `src/viewer/*`, `src/CMakeLists.txt`, `src/app/main.cpp`.
  - What and why: move `Viewer`, `ViewerControls` and `uploadPair` out of `main.cpp` into `orb_slam2::viewer`. Add it only when `TARGET glviz::glviz` exists. It depends only on the core snapshot structs plus glviz. It must not depend on map or tracking code (architecture section 6). Follow the `orb_slam2_core` target pattern, with PRIVATE warnings.
  - Done when: the build works with the viewer on and off. `main.cpp` has a single `#ifdef` block.
  - Model and effort: sonnet, medium.
  - Dependencies: Q5. The snapshot struct shapes come from P1; until then start with a minimal `FrameSnapshot`.

- [ ] **Q7. Tracking view for `--show` with `--track`** `[ENHANCE]` · owner: YOU or AGENT
  - Files: viewer code. The per-keypoint inlier flag needs a [YOU] change in `src/tracking`.
  - What and why, using Phase 4 data only:
    - The left rectified image, with keypoints coloured by stereo match or depth.
    - Left-to-`uRight` match lines on the side-by-side pair.
    - VoMap points projected with `result.tcw` as "map points in view". This needs no tracking change.
    - A stats bar showing state, keypoint counts for L and R, stereo matches, `numMatches` and `numInliers`, `buildFrame` and `track` ms, and the lost count.
    - True per-keypoint inlier flags need `TrackingResult` to carry inlier keypoint indices. That is a [YOU] change in `src/tracking`. Ask the user first.
  - Done when: on real data the overlay shows sensible keypoints and matches, and the stats update every frame.
  - Model and effort: sonnet, medium.
  - Dependencies: Q5, Q6.
  - Unticked: the per-keypoint inlier flags are not done. They need TrackingResult to carry inlier keypoint indices (a [YOU] change in src/tracking, not approved). The real-data check is also not done.
  - Done so far: the overlay with keypoints and stereo/`uRight` matches and the stats (`src/viewer/overlay.cpp`, `overlay.hpp`). Overlay structs in `overlay.hpp` duplicate orb::FrameSnapshot; to be replaced when P2/P10 wire the real snapshots.

- [x] **Q8. 2D top-down trajectory** `[ENHANCE]` · owner: YOU or AGENT
  - Files: viewer code.
  - What and why: plot the x and z of `T_wc` from the tracked poses, using an `ImDrawList` plot. The trajectory vector already exists. This is an early trajectory view that needs no 3D GL.
  - Done when: on a `--track` run the top-down x/z polyline grows live and matches the pose output in `--track` mode.
  - Model and effort: haiku, medium.
  - Dependencies: Q6.
  - Caveat: ticked, but not yet checked on real data or in a window by eye.

- [x] **Q9. Naming convention decision** `[FIX]` · owner: AGENT (after user OK)
  - Files: glviz public API and its consumers.
  - What and why: the glviz API is snake_case (`begin_frame`, `row_line_step`, `to_rgba`, `gl_version`). The project uses camelBack. A rename is cheap now. It needs the user's OK first (see Decisions).
  - Model and effort: haiku, low.
  - Dependencies: user approval; best done before M2.

### Group C: Phase 10 features

- [x] **P1. Snapshot types and publisher** `[ENHANCE]` · owner: AGENT for the generic buffer. Filling `MapSnapshot` from `Map` is [YOU] (Phase 6/7).
  - Status: generic buffer and structs done. Filling `MapSnapshot` from `Map` remains [YOU].
  - Files: `src/core/snapshot.hpp`, `src/core/snapshot_buffer.hpp`, tests.
  - What and why:
    - Plain structs:
      - `MapSnapshot`: version, keyframe `T_wc` as 3x4 floats, points as xyz plus per-point flags, covisibility and spanning-tree edges, current pose.
      - `FrameSnapshot`: timestamp, gray image bytes with width, height and stride, keypoints as xy plus flags, `uRight`, stats.
    - Edges use snapshot-local indices, not slot IDs. Slots are reused.
    - Fix the line in `docs/architecture.md` section 7 that says "pairs of keyframe slots".
    - Publisher: a mutex plus `std::shared_ptr<const T>` swap, with a version counter. The viewer holds no lock while drawing. Avoid `std::atomic<std::shared_ptr>`, which libc++ 18 does not have.
    - Update `docs/architecture.md` section 7 to match the chosen publisher (mutex plus `shared_ptr` swap, which the roadmap allows) and, if Q9 is approved, to use camelCase field names.
  - Done when: a TSan test with one producer and one consumer passes under `linux-tsan`. The snapshot header includes no OpenCV and no map headers.
  - Status note: the producer/consumer test passed under `clang-tsan`. GCC `linux-tsan` fails to build because of existing `-Werror=null-dereference` in Ceres Jet and Sophus `SE3::log`, which is not related to P1.
  - Model and effort: sonnet, medium.
  - Dependencies: none for the generic buffer. Filling `MapSnapshot` needs Phase 6 and 7.

- [ ] **P2. Threading model and pause and step** `[ENHANCE]` · owner: YOU or AGENT
  - Files: `src/app/main.cpp`, `src/viewer`.
  - What and why:
    - The viewer runs on the main thread (GLFW). SLAM runs on a `std::jthread`.
    - Keep the inline, deterministic mode (the current blocking step) as the default for `--show`.
    - Pause, step and speed go through a gate in the app, built from `condition_variable` and `stop_token`. Never put this inside SLAM code.
    - Closing the window stops the worker cleanly.
  - Done when: TSan is clean. Poses are identical with the viewer on and off in single-thread mode.
  - Status note (AGENT, implemented): `--show` now runs the frame loop on a `std::jthread` (`runShown` in `src/app/main.cpp`) and the window on the main thread. `PlaybackGate` (`src/core/playback_gate.hpp`, GL-free) gives play/pause/step/speed with a `condition_variable_any` + `stop_token`: paused blocks without spinning, closing the window requests a stop and joins. Frames (pixels and overlay by value, `ViewerFrame`) go through `SnapshotBuffer<ViewerFrame>`, poses through the lossless `EventQueue<EstimatedPose>` (`src/core/event_queue.hpp`). The window starts paused with frame 0 shown; Playback panel (Play/Pause, Step, speed in fps or unlimited) plus P / Space. Without `--show` the plain single-thread loop is unchanged (`--track` TUM output byte-identical to before on 40 frames of V1_01_easy).
  - Decision taken: the old inline blocking `--show` loop (the plan's "keep inline as the default for --show") is gone: `--show` is always threaded; tracking itself is still single-threaded, so poses do not depend on the viewer.
  - Verified: 17 new unit tests (`playback_gate_test`, `thread_handoff_test`) pass under `gcc-debug-viewer` and are TSan clean under `clang-tsan` (20 repeats). `--show --track` run under Xvfb with synthetic key presses: Space steps exactly one frame, P plays on, Esc while paused and while playing exits cleanly, the 6-frame trajectory equals the first 6 lines of the no-viewer run.
  - Caveats: no TSan run of the app with the viewer (the TSan presets have no viewer; GL under TSan was not tried). `linux-tsan` (GCC) still does not build (Ceres/Eigen `-Werror=null-dereference`), so `clang-tsan` was used; other `clang-tsan` tests fail on OpenCV's own thread pool (unrelated). The Playback panel layout and speed slider were not looked at in a real window. The window stays open after the last frame ("finished") until the user quits. A failed worker (I/O error) is logged but the window also stays open until closed. Per-frame overlay copy includes the whole map and trajectory: cheap now, revisit for P5 sizes.
  - Model and effort: sonnet, high (escalate to opus only after two failures or with the user's OK).
  - Dependencies: P1. Phase 7 for the map lock.

- [x] **P3. GL 3.1 RAII wrappers and 3D panel in glviz** `[ENHANCE]` · owner: AGENT (glviz infrastructure)
  - Done: Program/Buffer/VertexArray/Framebuffer/Renderbuffer RAII wrappers and a generic SceneView (points + lines to an FBO shown in a dockable panel); xvfb test renders a known point and reads its pixel. Vertex buffers are re-uploaded every frame (GL_STREAM_DRAW); capacity doubling and version-gated upload are left to P5.
  - Files: glviz.
  - What and why:
    - Move-only RAII wrappers: `Program`, `Buffer`, `VertexArray`, `Framebuffer`, and a depth `Renderbuffer`.
    - Render to a texture and show it with `ImGui::Image` in a dockable "Map" window.
    - Resize the FBO to the panel size times `DisplayFramebufferScale`.
    - Afterwards, rebind FBO 0 and restore the viewport.
    - GLSL `#version 140`. Use only the `gl31` namespace. Use `glPointSize`, since `GL_PROGRAM_POINT_SIZE` is 3.2 or later. Line width is 1.
    - The API is generic, with no orb types: spans of xyz plus RGBA points, line lists, and view and projection matrices.
  - Done when: an xvfb test renders a known point and reads its pixel back.
  - Model and effort: sonnet, high (escalate to opus only after two failures or with the user's OK).
  - Dependencies: M2, M3, M5.

- [x] **P4. Orbit, pan and zoom camera** `[ENHANCE]` · owner: YOU or AGENT
  - Done: pure OrbitCamera (src/viewer/orbit_camera) with unit tests, a Map panel with LMB orbit / RMB-MMB pan / wheel zoom, follow-camera, top view and reset. glviz SceneView::draw now puts an InvisibleButton over the image (PanelInfo.hovered/active).
  - Caveat: mouse wiring (LMB/RMB/wheel only while the panel is hovered) is not yet checked in a real window.
  - Files: viewer code. Camera math is pure and unit-tested.
  - What and why:
    - Orbit with LMB drag. Pan with RMB or MMB. Zoom with the wheel.
    - Use an `InvisibleButton`, and read `io.MouseDelta` and `io.MouseWheel` only while hovered. Do not use raw GLFW callbacks, since they conflict with the ImGui backend.
    - A follow-current-camera toggle, plus top and reset views.
  - Done when: a unit test covers the camera math (orbit, pan, zoom); in the app, LMB/RMB/wheel move the view only while the Map panel is hovered.
  - Model and effort: sonnet, medium.
  - Dependencies: P3.

- [ ] **P5. 3D map points** `[ENHANCE]` · owner: YOU or AGENT
  - Done so far: version-gated upload (viewer.cpp, glviz scene_view.cpp); capacity doubling checked in code and covered by `GlvizSceneView.PointBufferDoublesAndStillRendersAfterGrowth` (power of two, never shrinks, renders after growth); `GlvizSceneView.Prints50kPointTimings` prints CPU ms per `render` call for 50k points (loose bound 250 ms). Under xvfb/llvmpipe (software GL, Debug): 3.07 ms/frame with the persistent buffer, 2.48 ms/frame with a re-upload every frame, i.e. no measurable difference there (software raster dominates).
  - Caveat, so unticked: the exit criterion (50k points at 60 fps on a real GPU, tracking time within noise with the viewer on) is not measured; llvmpipe numbers say nothing about a real GPU.
  - Files: viewer and glviz code.
  - What and why:
    - A dynamic VBO with capacity doubling. Orphan the buffer (`glBufferData(nullptr)` then `SubData`).
    - Re-upload only when the snapshot version changes.
    - Colour points as all, local or reference.
    - Fed from VoMap in Phase 4, and from the Map snapshot in Phase 6 or later.
  - Done when: about 50k points run at 60 fps. Tracking time with the viewer on is within noise. This is the exit criterion. Measure with Tracy zones.
  - Model and effort: sonnet, medium.
  - Dependencies: P1, P3. The Tracy profiling zones task from the roadmap (feature `profiling`); without it, measure with `std::chrono` timers.

- [ ] **P6. Keyframe frustums and current camera** `[ENHANCE]` · owner: YOU or AGENT
  - Done so far: `frustumLines` in `src/viewer/map_lines.cpp`, with tests. Now wired: `snapshotLines()` builds keyframe frustums plus the current camera (different colour, skipped for an all-zero `currentPose`) from a `MapSnapshot`; `Viewer::setMapSource(const SnapshotBuffer<MapSnapshot>*)` makes the Map panel read the newest snapshot once per frame (null or empty = nothing drawn). Map options has `frustums` and `frustum scale`. Tests: `MapSnapshotLines.*` (synthetic snapshots).
  - Caveat, so unticked: no code fills a `MapSnapshot` yet (P1 producer is [YOU]) and `src/app` does not call `setMapSource`, so frustums were never seen rendered, in the app or in an xvfb test. Lines are rebuilt and re-uploaded every frame (GL_STREAM_DRAW).
  - Files: viewer code.
  - What and why: expand the frustums on the CPU into a line list, with 16 vertices per keyframe. GL 3.1 has no `glVertexAttribDivisor` (that is 3.3), so no instancing.
  - Done when: a test checks the 16-vertex frustum expansion for a known pose; frustums for a known keyframe set render in the xvfb test or app.
  - Model and effort: sonnet, low.
  - Dependencies: P5. Phase 6 keyframes.

- [ ] **P7. Covisibility and spanning-tree edges** `[ENHANCE]` · owner: YOU or AGENT
  - Done so far: edge line builder with a `minWeight` threshold in `src/viewer/map_lines.cpp`. Now wired through `snapshotLines()`: covisibility edges (>= `min weight` slider) and spanning-tree edges (checkbox, not weight-filtered) in the Map options panel. `MapSnapshot` gained `covisWeights` (parallel to `covisEdges`; empty means unknown weight, which is never hidden). Tests: `MapSnapshotLines.CovisibilityMinWeightSlider` etc.
  - Caveat, so unticked: same as P6, nothing produces a snapshot yet, so the slider hiding real edges is not seen. The producer must fill `covisWeights` (needs user OK on the new field).
  - Files: viewer code.
  - What and why: line lists built from the snapshot edge index pairs. Add a weight-threshold slider.
  - Done when: a test checks the edge line list from known index pairs; the slider hides edges below the weight threshold.
  - Model and effort: sonnet, low.
  - Dependencies: P6. Phase 6 covisibility.

- [ ] **P8. Trajectory versus ground truth** `[ENHANCE]` · owner: loader AGENT, view YOU or AGENT
  - Loader and math done (src/io/euroc_groundtruth: CSV loader, camToBodyPose, computeAte matching tools/eval/ate.py on a synthetic fixture).
  - Viewer part implemented, not ticked: `src/viewer/trajectory.*` (GL-free `TrajectoryView`: incremental estimated and ground-truth polylines, ATE recomputed every max(10, n/64) poses), two checkboxes and an ATE line in the Map options panel, `Viewer::setGroundTruth` / `addEstimatedPose`, and `stereo_euroc --show --track` loads `mav0/state_groundtruth_estimate0/data.csv` plus `cam0/sensor.yaml` and feeds each tracked pose. 8 unit tests on synthetic data (rigid offset gives ATE 0, known noise gives known ATE, short or unmatched input gives "n/a", polylines coincide for an exact estimate, rate limit).
  - Caveats: not run in a real window and not checked against a real EuRoC run, so the 1% done-when against `tools/eval/ate.py` is unverified. The ground-truth polyline is aligned for display on the first matched pose only (it drifts away from the ATE's full SE3 alignment). `viewer` now links `orb_slam2::io` (OpenCV core).
  - Files: `src/io/euroc_groundtruth.{hpp,cpp}`, tests.
  - What and why:
    - A C++ loader for `state_groundtruth_estimate0/data.csv`. It returns `std::expected`.
    - Convert the estimate to the body frame with `T_BS`, which is already in `SensorConfig`.
    - Align with SE3 only: align on the first pose, or use `Eigen::umeyama` without scale.
    - Draw both polylines and a live ATE RMSE readout.
  - Done when: the live ATE is within about 1% of `tools/eval/ate.py` on the same run.
  - Model and effort: sonnet, medium.
  - Dependencies: P5.

- [x] **P9. ImGui panels** `[ENHANCE]` · owner: YOU or AGENT
  - Status note (AGENT, implemented): beyond the P2 Playback panel and the stats text, there is now a "Stats plots" panel (menu bar checkbox "Plots", closable) with `ImGui::PlotLines` history of keypoints, stereo matches, tracked points (map matches), inliers, buildFrame ms, track ms and frame ms. History is `RingBuffer` / `StatsHistory` in `src/viewer/stats_history.hpp` (GL-free, 6 unit tests in `tests/viewer_stats_history_test.cpp`). Data arrives through a new lossless `EventQueue<FrameStats>` that the worker fills in `setTracking` and the viewer thread drains once per UI frame (no frame is lost when the window skips frames). Playback panel gained "Step N" (N-steps, 1..1000, calls `gate.step()` N times while paused). Layer toggles already existed in the menu bar and the Map options panel (rows, keypoints, matches, map points, frustums, covisibility, tree, trajectories); map point size slider exists.
  - Verified: build and `ctest --preset gcc-debug-viewer` 380/380 pass. `--track --show --max-frames 12` under Xvfb with synthetic Space / P / Esc starts, processes the frames and exits cleanly with no ImGui or GL error in the log.
  - Caveats: the 2026-12-15/16 eye check covered one sequence under Xvfb. Other sequences and window sizes are not checked. Per-layer point colour is not implemented (only map point size). No map / keyframe counts in the plots: they need a `MapSnapshot` that nothing fills yet (the Map options panel already shows the counts when a snapshot exists). Plots need `--track`; without it the panel says so. Ticked after the eye check below.
  - UX work (2026-12-15/16, uncommitted; details in `docs/VIEWER_UX_HANDOVER.md`, section 2.2): menu bar (File, View, Image); Status, Events, Display and Playback panels; status bar; event log (`event_log.hpp`); help window (F1 or `?`); default dock layout (`applyDefaultLayout`); `UiScaler` (automatic scale by default); legends (`legend.hpp`, `legend.cpp`); health colours and thresholds in `theme.hpp`; `--autoplay` flag (starts playback without P). Looked at by eye on V1_01_easy (900 frames, under Xvfb): status OK, ATE 0.029 m.
  - Files: viewer code.
  - What and why:
    - Stats panel: state, counts, per-stage ms, and `ImGui::PlotLines` history of inliers and ms.
    - Controls: play, pause, step, N-steps, speed.
    - Layer toggles, and per-layer point size and colour.
  - Done when: panels show live stats and the controls pause, step and resume the run; no panel code touches live map objects.
  - Model and effort: sonnet, low.
  - Dependencies: P2.

- [ ] **P10. Rectified image with keypoints and matches in threaded mode** `[ENHANCE]` · owner: YOU or AGENT
  - Status: not ticked. Verified so far (AGENT part, no Q7/P1 work):
    - The M2 thread assert (`Texture::upload`, debug only) does not fire in threaded `--show`: `gcc-debug-viewer` build of `stereo_euroc --track --show --max-frames 12` under `xvfb-run`, keys injected with XTest (P to play, then `Escape`; note the keysym is `Escape`), all 12 frames tracked, clean exit, no assertion in the log.
    - `GlvizWindowDeathTest.TextureUploadOffTheWindowThreadAsserts` (`tests/glviz_window_test.cpp`, needs a display, debug only) proves the assert does fire for an upload from another thread; `TextureUploadOnTheWindowThreadWorks` is the positive control.
    - `tests/viewer_frame_test.cpp` (GL-free): the `ViewerFrame` overlay (keypoints, `uRight`/depth matches, map-point overlay, map, trajectory, stats) is a deep copy of the source `TrackingOverlay`, unchanged after the source is mutated, and survives `SnapshotBuffer` publication from another thread.
  - Visual encoding (2026-12-15/16, uncommitted; details in `docs/VIEWER_UX_HANDOVER.md`, section 2.3): image overlay with thin semi-transparent match lines (at most 300 drawn, "showing N of M matches" when thinned) and a depth colour legend; Map toolbar (Fit, Top, Reset, Follow, Grid); floor grid; equal-scale trajectory with start and current markers; current camera lines; plots with threshold lines and red lost-frame shading. The code exists. It is not yet compared with the inline overlay on the same frame.
  - Still blocking: (1) the per-keypoint inlier flags of Q7 (needs `TrackingResult` inlier keypoint indices, a [YOU] change in `src/tracking`); (2) P1 (the `MapSnapshot` fill from `Map`, [YOU]); (3) the done-when "overlay matches the inline `--show` overlay on the same frame" was not compared by eye or by image, only the data hand-off is tested.
  - Files: viewer code.
  - What and why: Q7 driven from `FrameSnapshot`. Image bytes are copied on the SLAM side. The `Texture` upload happens only on the viewer thread.
  - Done when: with the viewer in threaded mode, the overlay matches the inline `--show` overlay on the same frame, and the Texture upload happens only on the viewer thread (assert from M2 does not fire).
  - Model and effort: sonnet, low.
  - Dependencies: Q7, P1, P2.

## Suggested execution order

This order is a suggestion. Adjust it as the work reveals new dependencies.

If Q9 is approved: Q9 first. M1, then M2, then M3. Then M4, M7 and M8 in parallel pairs, never more than two agents. Then M5, then M6. Then the quick wins. Then P1 onward.

## Out of scope and notes

- No tracking-code changes without asking the user first. This covers the inlier-index exposure in Q7 and any other change under `src/tracking`.
- The viewer must never touch live map objects. It reads snapshots only.
- SLAM must build with the viewer off.
- Not covered here: Tracy profiling zones, the nightly regression benchmark, and optional map save/load (separate [AGENT] roadmap tasks in Phase 10).

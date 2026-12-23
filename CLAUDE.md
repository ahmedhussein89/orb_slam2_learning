# CLAUDE.md

## Project

From-scratch C++23 re-implementation of ORB-SLAM2: stereo only, EuRoC MAV in ASL format. The main goal is learning, not delivery speed.
`docs/ROADMAP.md` is the plan and the source of truth for phases, scope and decisions. Read the relevant phase before starting work.
`docs/architecture.md` describes the software design (module boundaries, map memory model, threading). Follow it.

Status: Phase 0 (project setup) is in progress. Check the roadmap checkboxes for what is done. Do not assume anything builds or passes unless you ran it.

## Division of work (most important rule)

The roadmap marks every task **[YOU]** or **[AGENT]**.

- **[YOU]** = core SLAM logic that the user writes to learn it: ORB extractor, matcher, stereo matching, tracking, optimizers (pose, local BA, essential graph, global BA), BoW, map/keyframes, local mapping, relocalization, loop closing, Sim3.
- **[AGENT]** = infrastructure: build, CI, tests, scripts, tools, benchmarks, loaders/writers (EuRoC, TUM, config).
- Never write or complete a [YOU] task unless the user explicitly asks. No stubs-that-work, no "helpful" first drafts. On request, explain, review, debug, or write tests and tooling around it.
- Unsure which marker a task has? Check the roadmap, then ask.
- "[YOU or AGENT]" (Phase 10 viewer) is the user's choice: ask first.

## Build and test

Use the presets in `CMakePresets.json`. Do not invoke the compiler or build with ad-hoc flags.

```
cmake --preset msvc-debug
cmake --build --preset msvc-debug
ctest --preset msvc-debug
```

- Presets: `msvc-debug|release|asan`, `clang-cl-debug|release` (Windows); `gcc-debug|release`, `clang-debug|release`, `linux-asan`, `linux-tsan`, `gcc-coverage`, `clang-coverage` (Linux). Build dir: `build/<preset>`.
- Windows: run from a Developer PowerShell for VS, or call `vcvars64.bat` first. `cl` (or `clang-cl`) must be on PATH.
- `VCPKG_ROOT` must be set (the toolchain file comes from it).
- The first configure builds OpenCV and Ceres through vcpkg and takes a long time. Do not interrupt it or start a second configure in the same build dir.
- Triplets: `x64-windows-static-md` on Windows, `x64-linux` on Linux (set in the presets).
- `builtin-baseline` in `vcpkg.json` is pinned. CI reads it to check out vcpkg at that commit. Change it deliberately and only with the user's approval.
- Presets enable tests and benchmarks (CMake options `ORB_BUILD_TESTS` / `ORB_BUILD_BENCHMARKS` plus the matching vcpkg features in `VCPKG_MANIFEST_FEATURES`; keep both in step). Use `CMakeUserPresets.json` for local overrides.
- CI (`.github/workflows/ci.yml`) runs configure, build and ctest for msvc-release, clang-cl-release, gcc-release, clang-release, linux-asan and linux-tsan.
- Coverage (Linux): `tools/coverage.sh gcc` or `tools/coverage.sh clang` runs the `gcc-coverage` / `clang-coverage` preset, then writes the report to `build/<preset>/coverage/`. The option is `ORB_ENABLE_COVERAGE` (`cmake/Coverage.cmake`; GCC `--coverage`, Clang `-fprofile-instr-generate -fcoverage-mapping`). Needs `gcovr` for gcc, `llvm-profdata`/`llvm-cov` for clang. MSVC and clang-cl are rejected at configure.

## Conventions

- C++23, no compiler extensions, but only features that work on MSVC, GCC 14+ and Clang 18+. Avoid: `import std`/modules, `std::generator`, `std::flat_map`, `views::enumerate`, `views::chunk`. Fine: `std::expected`, `std::mdspan`, `views::zip`, deducing `this`, `std::jthread`/`std::stop_token`.
- Use `std::expected` for expected failures (config, I/O). No exceptions for those.
- Do not use `cv::ORB`. Do not add Pangolin, g2o, DBoW2/DBoW3, Catch2 or Rerun (see roadmap section 3, "Not used").
- Link `orb_slam2::warnings` PRIVATE on every new target. Warnings are errors (`ORB_WARNINGS_AS_ERROR=ON` in presets): fix the code, never suppress or lower the warning set. Flags are per compiler in `cmake/CompilerWarnings.cmake`.
- Include project headers relative to `src/`: `#include "core/version.hpp"`. Namespace is `orb`.
- Format with clang-format (`.clang-format`: Google-based, 120 columns, 2 spaces). Format touched files before finishing.
- A `.clang-tidy` exists (written separately). Keep new code clean under it and do not edit it unless asked.
- Naming is camelCase for new code, enforced by `readability-identifier-naming`: functions, methods, variables, parameters, members, constants and enum constants are `camelBack`; classes, structs, enums, type aliases and template parameters are `CamelCase`. No snake_case.
- Module layout follows roadmap section 5: `core`, `features`, `bow`, `map`, `optim`, `tracking`, `mapping`, `loop`, `io`, `viewer`; `apps/stereo_euroc`; `tools/eval`.
- Poses use Sophus (`SE3d`, `Sim3d`), not `cv::Mat`. The viewer reads thread-safe snapshots and never touches live map objects; SLAM must build with the viewer off.
- Map memory model: `KeyFrame`/`MapPoint` live in slot-map arenas owned by `Map` and are referenced by generational IDs, never by raw or shared pointers. Use the creation `serial` (not the slot ID) for ordering and markers. Map changes follow read → compute → apply under one `std::shared_mutex`. `optim` must not depend on `map`. Algorithms are pure functions over plain structs; no inheritance hierarchies.

## Where things go

- New library module: subdirectory of `src/` with its own sources and target, plus `add_subdirectory` in `src/CMakeLists.txt`. Follow the `orb_slam2_core` pattern: static lib, `orb_slam2::<name>` alias, `PUBLIC` include dir `src/`, PRIVATE warnings.
- Tests: `tests/` (gtest). Add the file to `orb_slam2_tests` in `tests/CMakeLists.txt`. Discovery is `PRE_TEST`.
- Benchmarks: `benchmarks/` (Google Benchmark). Add to `orb_slam2_benchmarks`. It also runs briefly under ctest.
- Optional vcpkg features: `viewer`, `tests`, `benchmarks`, `profiling`.
- Viewer library: `thirdparty/glviz`, its own git repo (submodule). OpenGL 3.1, glbinding, GLFW, Dear ImGui docking vendored in `external/imgui`. No orb_slam2 headers, no OpenCV (images go in as `glviz::ImageView`). glviz declares its own deps (its `vcpkg.json` and `ports/glviz/vcpkg.json`); orb_slam2's `vcpkg.json` lists only `glviz` (feature `viewer`). vcpkg builds it through the overlay port `ports/glviz` (`overlay-ports` in `vcpkg.json`); CMake does `find_package(glviz)` when `ORB_BUILD_VIEWER=ON`, and apps test `TARGET glviz::glviz`. Do not use OpenCV highgui.
- Docs live in `docs/`. Eval scripts go in `tools/eval/`.

## Gotchas

- Evaluation: ground truth is in the IMU body frame, the estimate is in the cam0 frame. Convert the estimate with `T_BS` (from `cam0/sensor.yaml`) before `evo_ape` (`-a`, SE3 alignment, no scale).
- EuRoC timestamps are nanoseconds. TUM output is seconds.
- Stereo has metric scale: Sim3 uses fixed scale (`bFixScale = true`).
- Follow the code, not the paper: `ThDepth = 35` (paper text says 40).
- Original `EuRoC.yaml` is in OpenCV `%YAML:1.0` format: read it with `cv::FileStorage`.
- Eigen 5.0.1 (vcpkg default) + Sophus + Ceres 2.2 compile and pass the smoke test on MSVC and clang-cl (checked on Windows only). Fallback if a bump breaks it: Eigen 3.4.x via `"overrides"` in `vcpkg.json`. The smoke test (`tests/smoke_test.cpp`) must compile and run.
- The project enables `C` as well as `CXX` on purpose: GKlib (via Ceres -> metis) adds `m.lib` unless the C compiler ID is MSVC. For clang-cl the root `CMakeLists.txt` strips `m` from `GKlib::GKlib`. Presets therefore set `CMAKE_C_COMPILER` too.
- MSVC ASan: `cmake/Sanitizers.cmake` defines `_DISABLE_{STRING,VECTOR,OPTIONAL}_ANNOTATION`, because vcpkg libs are not ASan-built and the linker would reject the mismatch (LNK2038).
- Writing `Eigen::Map<...>(ptr) = expr;` where `ptr` is a parameter name parses as a redeclaration (C2082). Name the map first.
- Google Benchmark port in this registry is 1.9.5, not 1.10.0 as the roadmap says.
- vcpkg rebuilds the glviz port only when files in `ports/glviz/` change, not when glviz sources change: after editing glviz, commit (and push) in `thirdparty/glviz`, run `tools/update_glviz_ref.sh` (rewrites `GLVIZ_REF` in `ports/glviz/portfile.cmake`), then commit the submodule pointer and the portfile together. The portfile change triggers the rebuild, so no `port-version` bump is needed; `cmake/GlvizPortCheck.cmake` fails configure on a mismatch.
- glfw3 (feature `viewer`) on Linux needs `libxinerama-dev libxcursor-dev xorg-dev libglu1-mesa-dev pkg-config` from apt. CI does not install them, so the viewer is off in the checked-in presets; enable it in `CMakeUserPresets.json` (e.g. `gcc-debug-viewer`).
- glviz requests a GL 3.1 context (GLSL `#version 140`) and uses only the `gl31` glbinding namespace (glbinding has no `gl31core`: profiles start at 3.2). GL 3.1 has no texture swizzle: textures are converted to RGBA8 on the CPU.
- TSan is Linux-only. MSVC supports only ASan (`msvc-asan`, with `cl`). ASan with clang-cl is not wired and fails at configure.
- clang-cl also reports `MSVC`: check for Clang first in CMake compiler logic.
- Multi-threaded runs are non-deterministic: report the median of 5 runs.
- The original ORB-SLAM2 is GPLv3. This repo is planned as GPLv3. Do not paste original code.

## Debugging strategy

1. Deterministic single-thread mode from day one: fixed RANSAC seeds, same input gives same output.
2. Log per-frame data with spdlog (keypoint count, stereo matches, tracked points, pose).
3. Unit-test each block on synthetic data before running a full sequence.
4. Cross-check against ORB-SLAM3 / stella_vslam source, or a patched original built in WSL2, when behavior is unclear.

## Agent workflow

- Done means `tools/dev/check.sh <preset>` passes (default `gcc-debug`). Use `build.sh`, `test.sh`, `lint_changed.sh` in `tools/dev/` for partial checks. Lint needs a configured clang-* build dir (it uses the one whose `compile_commands.json` covers the changed files).
- Never paste full build or tidy logs. The scripts write full logs to `build/<preset>/last_*.log`; read only the tail or the failing lines.
- Don't grep `build/` or `.claude/worktrees/`. Read only the roadmap phase you need.
- Agents (`.claude/agents/`): `slam-reviewer` for the user's [YOU] code (review only), `infra-dev` for [AGENT] tasks, `lint-fixer` for warnings and lint.
- Before fanning out subagents, run `check.sh` once and pass its summary in the prompt. No subagent for work under ~5 tool calls. At most 3 in parallel.
- A PostToolUse hook (`tools/dev/format_hook.sh`) runs clang-format on C++ files after each edit.

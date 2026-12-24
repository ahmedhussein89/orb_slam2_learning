# ORB-SLAM2 Re-implementation Roadmap

This document is the plan for re-building ORB-SLAM2 from scratch.
The main goal is **learning**, not speed of delivery.

---

## 1. Goal and scope

- Re-implement ORB-SLAM2 (Mur-Artal & Tardós, IEEE T-RO 2017) from scratch.
- SLAM = Simultaneous Localization And Mapping: the system tracks the camera pose and builds a map at the same time.
- **Stereo only.** No monocular, no RGB-D.
- Dataset: **EuRoC MAV** in ASL format (MAV = micro aerial vehicle; ASL = the folder layout used by ETH's Autonomous Systems Lab).
- The user writes the core SLAM code to learn it in depth.
- Agents do infrastructure work (build, CI, tests, scripts, tools).

### Task markers

| Marker | Meaning |
|---|---|
| **[YOU]** | Core SLAM logic. The user writes it. This is where the learning happens. |
| **[AGENT]** | Infrastructure. Safe to delegate to an agent. |

### Current repo state

- `CMakeLists.txt` at root (requires CMake 4.0, project name `orb_slam2`).
- `src/CMakeLists.txt`.
- Nothing else yet.

---

## 2. Toolchain

| Item | Choice |
|---|---|
| Language | C++23 |
| Windows compilers | MSVC, clang-cl |
| Linux compilers | GCC 14+, Clang 18+ |
| Build system | CMake 4.0 (from existing top-level `CMakeLists.txt`) |
| Generator | Ninja, through `CMakePresets.json` |
| Packages | vcpkg in manifest mode (`vcpkg.json`), with a pinned `builtin-baseline` |

---

## 3. Dependencies (final decisions)

| Library | Used for | Notes |
|---|---|---|
| opencv4 | Image I/O (PNG), image processing, rectification, config reading | Modules: core, imgproc, features2d, calib3d, imgcodecs (png). Config is read with `cv::FileStorage`, because the original `EuRoC.yaml` uses OpenCV's `%YAML:1.0` format. **VERIFY** exact vcpkg feature names. |
| eigen3 | Linear algebra | vcpkg currently ships 5.0.1. **RISK:** Sophus and Ceres were mainly developed against Eigen 3.4. See Phase 0 smoke test. Fallback: pin Eigen 3.4.x with vcpkg `"overrides"`. |
| sophus | Lie groups: `SE3d` (rigid pose), `Sim3d` (pose + scale) | Replaces the original `cv::Mat` poses. |
| ceres (2.2.0) | All non-linear optimization **except** motion-only BA | Local BA: `DENSE_SCHUR`. Essential graph / global BA: sparse solver → needs feature `eigensparse` (pulls metis) or `suitesparse`. **VERIFY.** |
| spdlog | Logging | |
| cli11 | Command-line parsing for `stereo_euroc` | Header-only. |
| gtest | Unit tests | Optional feature `tests`. |
| benchmark (Google Benchmark 1.10.0) | Micro-benchmarks: ORB extractor, matcher, BoW transform, pose optimizer | Optional feature `benchmarks`. |
| tracy | Optional profiling | Optional feature `profiling`. Windows x64 OK. |
| glviz (overlay port `ports/glviz`) | Own viewer library, git submodule `thirdparty/glviz`: OpenGL 3.1, glbinding, GLFW, Dear ImGui docking (vendored v1.93.0-docking) | Optional feature `viewer` + CMake `ORB_BUILD_VIEWER`. glviz's port pulls glfw3 (3.4) and glbinding (3.1.0 at the baseline); orb_slam2 does not list them. Linux: glfw3 needs X11 dev packages (`libxinerama-dev libxcursor-dev xorg-dev libglu1-mesa-dev`). |

BA = bundle adjustment: jointly refine camera poses and 3D points to minimize reprojection error.
Motion-only BA = refine only the current camera pose, with map points fixed.

### Not used

| Library | Why not |
|---|---|
| Pangolin | Replaced by own viewer (`thirdparty/glviz`). |
| OpenCV highgui, glad | Replaced by `thirdparty/glviz` (GLFW + ImGui windows, glbinding as GL loader). |
| Catch2 | gtest chosen. |
| g2o | Ceres chosen; motion-only BA is hand-written. |
| DBoW2 / DBoW3 | vcpkg `dbow2` port is a stale 2019 snapshot. fbow is not in vcpkg. Bag-of-words is written by the user. |
| Rerun | Not used. |

### Sample `vcpkg.json` (VERIFY feature names)

Note: vcpkg package names must be lowercase with hyphens, so the manifest name is `orb-slam2`.
Keys starting with `$` are comments in vcpkg manifests.

```json
{
  "$schema": "https://raw.githubusercontent.com/microsoft/vcpkg-tool/main/docs/vcpkg.schema.json",
  "name": "orb-slam2",
  "version": "0.1.0",
  "builtin-baseline": "<pin-commit-sha>",
  "dependencies": [
    {
      "$comment": "VERIFY: feature names for core/imgproc/features2d/calib3d/imgcodecs/png",
      "name": "opencv4",
      "default-features": false,
      "features": ["png"]
    },
    "eigen3",
    "sophus",
    {
      "$comment": "VERIFY: eigensparse (pulls metis) vs suitesparse",
      "name": "ceres",
      "features": ["eigensparse"]
    },
    "spdlog"
  ],
  "features": {
    "viewer": {
      "description": "glviz viewer (thirdparty/glviz, overlay port ports/glviz). glviz brings glfw3 and glbinding.",
      "dependencies": ["glviz"]
    },
    "tests": {
      "description": "Unit tests",
      "dependencies": ["gtest"]
    },
    "benchmarks": {
      "description": "Micro-benchmarks",
      "dependencies": ["benchmark"]
    },
    "profiling": {
      "description": "Tracy profiler",
      "dependencies": ["tracy"]
    }
  }
}
```

Fallback if Eigen 5 breaks Sophus or Ceres (add to the manifest; VERIFY the exact 3.4.x version string available in the vcpkg registry):

```json
  "overrides": [
    { "name": "eigen3", "version": "<3.4.x-version>" }
  ]
```

---

## 4. C++23 guidance

The rule: use only features that work on **all** target toolchains (MSVC, GCC 14+, Clang 18+).

| Status | Feature | Use in this project |
|---|---|---|
| Safe | `std::expected` | Config and I/O errors (no exceptions for expected failures). |
| Safe | `std::mdspan` | Non-owning views of images and patches. |
| Safe | `std::views::zip` | Iterate keypoints and descriptors together. |
| Safe | Deducing `this` | Less const/non-const duplication. |
| Safe | `std::jthread`, `std::stop_token` | Worker threads with clean shutdown. |
| Mostly fine | `std::print` | Test output on the Windows console (encoding). |
| Avoid for now | `import std` / modules | Partial or missing on at least one toolchain. |
| Avoid for now | `std::generator` | Partial or missing on at least one toolchain. |
| Avoid for now | `std::flat_map` | Partial or missing on at least one toolchain. |
| Avoid for now | `views::enumerate`, `views::chunk` | Partial or missing on at least one toolchain. |

Eigen note: since C++17, `EIGEN_MAKE_ALIGNED_OPERATOR_NEW` is not needed. C++17 aligned `new` handles over-aligned types.

Check the current status at the cppreference compiler support page (see Sources).

---

## 5. Proposed repository layout

```
orb_slam2/
├── CMakeLists.txt
├── CMakePresets.json
├── vcpkg.json
├── cmake/                 # CMake helper modules (warnings, sanitizers, options)
├── docs/                  # This roadmap and notes
├── src/
│   ├── core/              # Camera model, SE3 helpers, config (std::expected), timing
│   ├── features/          # ORBextractor, ORBmatcher
│   ├── bow/               # Vocabulary, BowVector/FeatureVector, KeyFrameDatabase
│   ├── map/               # Frame, KeyFrame, MapPoint, Map (covisibility graph + spanning tree)
│   ├── optim/             # PoseOptimizer (hand-written GN), LocalBA, EssentialGraph, GlobalBA (Ceres)
│   ├── tracking/          # Tracking
│   ├── mapping/           # LocalMapping
│   ├── loop/              # LoopClosing, Sim3Solver
│   ├── io/                # EuRoC loader, rectifier, TUM trajectory writer
│   └── viewer/            # SLAM viewer (map, frames) on top of thirdparty/glviz (optional)
├── thirdparty/
│   └── glviz/             # Submodule, own repo: viewer library (OpenGL 3.1, glbinding, GLFW, vendored ImGui docking; no OpenCV)
├── ports/
│   └── glviz/             # vcpkg overlay port that builds thirdparty/glviz
├── apps/
│   └── stereo_euroc/      # Main executable
├── tests/                 # gtest unit tests
├── benchmarks/            # Google Benchmark micro-benchmarks
└── tools/
    └── eval/              # evo scripts, body-frame conversion
```

### Original file → new module

The original ORB-SLAM2 has 19 source files in `src/`.

| Original file | New module | Notes |
|---|---|---|
| Converter | `src/core` | Mostly disappears: Sophus/Eigen replace `cv::Mat` poses. |
| Frame | `src/map` | |
| FrameDrawer | `src/viewer` | |
| Initializer | — | Monocular-only. Not needed for stereo. |
| KeyFrame | `src/map` | |
| KeyFrameDatabase | `src/bow` | |
| LocalMapping | `src/mapping` | |
| LoopClosing | `src/loop` | |
| Map | `src/map` | |
| MapDrawer | `src/viewer` | |
| MapPoint | `src/map` | |
| ORBextractor | `src/features` | |
| ORBmatcher | `src/features` | |
| Optimizer | `src/optim` | Split into PoseOptimizer, LocalBA, EssentialGraph, GlobalBA. |
| PnPsolver | `src/tracking` (relocalization) | Start with `cv::solvePnPRansac`. Own EPnP optional. |
| Sim3Solver | `src/loop` | |
| System | `src/core` / `apps/stereo_euroc` | Top-level wiring of threads. |
| Tracking | `src/tracking` | |
| Viewer | `src/viewer` | |

### Threads in the original

| Thread | Role |
|---|---|
| Tracking | Main thread. Processes every frame. |
| LocalMapping | Processes new keyframes, local BA. |
| LoopClosing | Detects and corrects loops. Starts a separate full (global) BA thread. |
| Viewer | Draws the map and current frame. |

---

## 6. Reference facts

### Target accuracy (paper Table II, stereo, EuRoC)

ATE = absolute trajectory error: the distance between estimated and ground-truth positions after alignment.
RMSE = root mean square error.

| Sequence | RMSE ATE (m) |
|---|---|
| MH_01 | 0.035 |
| MH_02 | 0.018 |
| MH_03 | 0.028 |
| MH_04 | 0.119 |
| MH_05 | 0.060 |
| V1_01 | 0.035 |
| V1_02 | 0.020 |
| V1_03 | 0.048 |
| V2_01 | 0.037 |
| V2_02 | 0.035 |
| V2_03 | failed (motion blur) |

### Original `Examples/Stereo/EuRoC.yaml`

| Parameter | Value | Meaning |
|---|---|---|
| fx = fy | 435.2047 | Focal length (pixels), rectified |
| cx | 367.4517 | Principal point x, rectified |
| cy | 252.2009 | Principal point y, rectified |
| bf | 47.9064 | Baseline × fx. Baseline ≈ 0.110 m |
| fps | 20 | Camera frame rate |
| ThDepth | 35 | Close-point threshold = 35 × baseline ≈ 3.85 m |
| nFeatures | 1200 | Keypoints per image |
| scaleFactor | 1.2 | Pyramid scale step |
| nLevels | 8 | Pyramid levels |
| iniThFAST | 20 | Initial FAST threshold |
| minThFAST | 7 | Fallback FAST threshold |
| Image size | 752 × 480 | |
| LEFT / RIGHT blocks | K, D, R, P | Intrinsics K, distortion D (radial-tangential), rectification rotation R, projection P |

**Paper vs code difference:** the paper text says "close" points are closer than 40 × baseline. The code uses `ThDepth = 35`. Follow the code, and note the difference.

### Original `stereo_euroc.cc` flow

1. Build rectification maps once with `cv::initUndistortRectifyMap`.
2. Per frame: `cv::imread`, then `cv::remap` with the maps.
3. At the end: save the trajectory with `SaveTrajectoryTUM`.

TUM format = one line per pose: `timestamp tx ty tz qx qy qz qw`.

### EuRoC dataset

- Hosted via the ETH Research Collection (DOI 10.3929/ethz-b-000690084).
- Index page: https://projects.asl.ethz.ch/datasets/euroc-mav/
- ASL layout:

```
mav0/
├── cam0/                         # left camera
│   ├── data/                     # PNG images
│   ├── data.csv                  # timestamp, filename
│   └── sensor.yaml               # intrinsics, distortion, T_BS
├── cam1/                         # right camera (same structure)
├── imu0/
└── state_groundtruth_estimate0/  # ground truth (IMU body frame)
```

- Timestamps are in **nanoseconds**.

### Evaluation with evo

evo = a Python package for trajectory evaluation.

```bash
# Convert EuRoC ground truth to TUM format
evo_traj euroc data.csv --save_as_tum

# Absolute pose error with SE3 alignment (no scale)
evo_ape tum gt.tum est.tum -a
```

- `-a` = SE3 alignment (rotation + translation, no scale). Correct for stereo, because stereo has metric scale.
- **TRAP:** ground truth is in the IMU **body** frame. The estimate is in the **cam0** frame.
  Convert the estimate to the body frame using `T_BS` from `cam0/sensor.yaml` **before** evaluating.
- Report the **median of 5 runs**. Multi-threaded runs are non-deterministic.

### Cross-check implementations

| Project | Note |
|---|---|
| ORB-SLAM3 — https://github.com/UZ-SLAMLab/ORB_SLAM3 | Successor by the same group. |
| stella_vslam — https://github.com/stella-cv/stella_vslam | ORB-SLAM-inspired, separate lineage. |

### License

- The original ORB-SLAM2 is **GPLv3**.
- A close re-implementation is likely a derivative work.
- **Recommendation:** license this repo under GPLv3.

---

## 7. Phases

Size scale: **S** (small) < **M** (medium) < **L** (large) < **XL** (extra large). Sizes are relative, not time estimates.

### Overview

| # | Phase | Size | Main owner |
|---|---|---|---|
| 0 | Project setup | S | AGENT |
| 1 | Data, camera, rectification | S | Mixed |
| 2 | ORB extractor | L | YOU |
| 3 | Frame + stereo matching | M | YOU |
| 4 | Visual odometry | L | YOU |
| 5 | Bag of words | M | YOU |
| 6 | Map, keyframes, local mapping (single-thread) | XL | YOU |
| 7 | Threads | M | YOU |
| 8 | Relocalization | M | YOU |
| 9 | Loop closing | XL | YOU |
| 10 | Viewer + polish | M | YOU or AGENT |

---

### Phase 0 — Project setup (S)

**Goal:** a reproducible build on Windows and Linux, with CI.

**What you learn:** vcpkg manifest mode, CMake presets, sanitizers, CI caching.

**Tasks**

- [x] **[AGENT]** `vcpkg.json` with pinned `builtin-baseline` and optional features `viewer`, `tests`, `benchmarks`, `profiling`.
- [x] **[AGENT]** `CMakePresets.json` with Ninja: configure presets for msvc, clang-cl, gcc, clang; debug and release.
- [x] **[AGENT]** ASan preset (ASan = AddressSanitizer, finds memory errors).
- [x] **[AGENT]** TSan preset on Linux only (TSan = ThreadSanitizer, finds data races).
- [x] **[AGENT]** Warnings-as-errors policy in `cmake/` (per compiler).
- [x] **[AGENT]** `.clang-format`.
- [x] **[AGENT]** GitHub Actions CI: Windows + Linux, with vcpkg binary caching.
- [x] **[AGENT]** Eigen 5 + Sophus + Ceres smoke test: compile **and run** a tiny program (e.g. a small Ceres problem over a Sophus `SE3d`). If it fails, add the Eigen 3.4.x `overrides` fallback.
- [x] **[AGENT]** Wire gtest (`tests/`) and Google Benchmark (`benchmarks/`).
- [x] **[YOU]** Review the presets and CI. Make sure you understand how to build locally.

**Exit criteria**

- [ ] CI is green on Windows and Linux.
- [x] Smoke test passes on both OSes.

---

### Phase 1 — Data, camera, rectification (S)

**Goal:** load EuRoC stereo pairs and produce correctly rectified images.

Rectification = warping both images so matching points lie on the same image row.

**What you learn:** pinhole camera model, distortion, stereo rectification, depth from disparity.

**Tasks**

- [x] **[AGENT]** EuRoC loader (`src/io`): read `cam0/data.csv`, `cam1/data.csv`, pair images by timestamp (ns).
- [x] **[AGENT]** TUM trajectory writer (`src/io`).
- [x] **[AGENT]** Eval scripts in `tools/eval/`: evo commands + cam0 → body frame conversion using `T_BS`.
- [x] **[AGENT]** Config loader (`src/core`) using `cv::FileStorage`, returning `std::expected`.
- [x] **[YOU]** Rectifier: build maps once with `cv::initUndistortRectifyMap`, then `cv::remap` per frame.
- [x] **[YOU]** `StereoCamera`: project, unproject, depth = bf / disparity.

**Exit criteria**

- [ ] Hand-matched features in a rectified pair have a mean row difference < 1 px. (not checked yet: needs a real EuRoC pair; the rectifier is verified on a synthetic calibration only, `tests/stereo_rectifier_test.cpp`)

---

### Phase 2 — ORB extractor (L) — core learning

**Goal:** your own ORB extractor that matches the original's behavior.

ORB = Oriented FAST + Rotated BRIEF. FAST = a fast corner detector. BRIEF = a binary descriptor built from pixel-pair intensity tests.

**Rule:** do **not** use `cv::ORB`.

**What you learn:** scale pyramids, corner detection, keypoint distribution, orientation, binary descriptors.

**Tasks**

- [x] **[YOU]** Image pyramid: scale factor 1.2, 8 levels.
- [x] **[YOU]** FAST per grid cell, threshold 20, fallback to 7 if a cell has too few corners.
- [x] **[YOU]** Quadtree distribution: spread keypoints evenly over the image.
- [x] **[YOU]** Orientation by intensity centroid, using the `umax` circular patch.
- [x] **[YOU]** Gaussian blur before computing descriptors.
- [x] **[YOU]** rBRIEF 256-bit descriptor with the original `bit_pattern_31`.
- [x] **[AGENT]** gtest: rotation invariance, keypoint count, distribution, descriptor determinism.
- [x] **[AGENT]** Google Benchmark for the extractor.

**Exit criteria**

- [x] About 1200 well-distributed keypoints per image. (synthetic only; real MH_01 frame check pending)
- [x] Extractor timing is tracked in the benchmark (`benchmarks/extractor_benchmark.cpp`).

---

### Phase 3 — Frame + stereo matching (M)

**Goal:** a `Frame` with keypoints, descriptors and stereo depth.

**What you learn:** spatial grids for fast search, stereo correspondence, sub-pixel refinement.

**Tasks**

- [x] **[YOU]** 64 × 48 grid assignment of keypoints.
- [x] **[YOU]** `ComputeStereoMatches`:
  - [x] Row band search (keypoints in the right image near the same row, respecting pyramid level).
  - [x] Best descriptor match (Hamming distance).
  - [x] 11 × 11 SAD window refinement (SAD = sum of absolute differences).
  - [x] Parabola fit for sub-pixel disparity.
  - [x] Outlier rejection based on the median matching distance.
- [x] **[AGENT]** Debug image dump: depth overlay on the left image.
- [x] **[AGENT]** gtest for the grid and for depth from known disparity.

**Exit criteria**

- [ ] Depth overlay looks right. (synthetic only; real-data check pending)
- [ ] Stable stereo match ratio across frames. (synthetic only; real-data check pending)

---

### Phase 4 — Visual odometry (L)

**Goal:** track the camera frame-to-frame using a simple map built from stereo.

VO = visual odometry: pose estimation without loop closing or global map optimization.

**What you learn:** map initialization, motion models, projection-based matching, non-linear least squares, robust cost functions.

**Tasks**

- [x] **[YOU]** Map initialization from the first stereo frame (points with valid depth). (`initializeFromStereoFrame`, `src/tracking`)
- [x] **[YOU]** Constant-velocity motion model to predict the next pose. (`computeVelocity` / `predictPose`; `Tracker` also has the wide-search fallback and the lost / re-init logic)
- [x] **[YOU]** `SearchByProjection`: project map points into the current frame and match. (`searchByProjection`, `src/features/projection_matching.*`)
- [x] **[YOU]** Hand-written motion-only BA (`src/optim/PoseOptimizer`):
  - [x] Gauss-Newton (GN) on SE3.
  - [x] Huber robust kernel.
  - [x] Chi-square thresholds: 7.815 (stereo, 3 DOF) and 5.991 (mono, 2 DOF).
  - [x] 4 rounds of outlier rejection.
- [x] **[AGENT]** gtest for the pose optimizer on synthetic data (known pose, noise, outliers).
- [x] **[AGENT]** Google Benchmark for the pose optimizer.
- [x] **[AGENT]** Google Benchmark for the matcher. (`benchmarks/matcher_benchmark.cpp`, 500 / 1000 points)

**Exit criteria**

- [ ] MH_01 runs end-to-end. (MH_01 is not available under `data/euroc`, only V1_* and V2_*; `stereo_euroc --track` ran end-to-end on V1_01_easy, see below. Tick this when MH_01 is run.)
- [x] ATE is recorded (it will drift; that is expected). Real data, V1_01_easy, full run, gcc-release, single thread (`stereo_euroc -s data/euroc/EuRoC.yaml -d data/euroc/V1_01_easy --track`, then `tools/eval/ate.py`: cam0 -> body via `T_BS`, SE3 alignment, no scale):
  - 2912 / 2912 frames tracked, no frame lost.
  - **ATE RMSE 0.1361 m** (mean 0.124, median 0.130, max 0.263), track length 57.62 m against 58.56 m ground truth. (Before the orientation check was switched on in the tracker's matcher: RMSE 0.1435 m, length 57.64 m.)
  - About 44 ms per frame, of which 1.1 ms is `Tracker::track` and the rest `buildFrame` (features + stereo matching); measured with another job running, an earlier quiet run gave 38.9 ms.

---

### Phase 5 — Bag of words (M)

**Goal:** your own bag-of-words (BoW) vocabulary, compatible with `ORBvoc.txt`.

BoW = represent an image as a histogram of "visual words", for fast image similarity search.

**What you learn:** vocabulary trees, TF-IDF weighting, direct and inverted indexes.

**Tasks**

- [x] **[YOU]** Load `ORBvoc.txt` (tree with branching k = 10, depth L = 6). (`bow/vocabulary.*`, `Vocabulary::loadText`; agent-written draft on the user's request, not yet reviewed by the user.)
- [x] **[YOU]** Transform descriptors → `BowVector`. (`Vocabulary::transform`, L1-normalized TF-IDF; types in `core/bow_types.hpp`; same status.)
- [x] **[YOU]** `FeatureVector` direct index (node 4 levels up from the leaves). (`transform(descriptors, levelsUp = 4)`; `KeyFrame::bow` / `bowFeatures` hold them, filled by the caller; same status.)
- [x] **[YOU]** L1 score between two BoW vectors. (`Vocabulary::score`; same status.)
- [x] **[YOU]** `SearchByBoW` in the matcher. (`features/bow_matching.*`, `searchByBoW(a, b, params)`: one function for keyframe-vs-frame and keyframe-vs-keyframe, validity flags select the keypoints that have map points; same status.)
- [x] **[AGENT]** `ORBvoc.txt` → binary converter (faster loading). (`vocab_convert` target in `src/bow`, `Vocabulary::saveBinary` / `loadBinary`.)
- [x] **[AGENT]** Google Benchmark for BoW transform. (`benchmarks/bow_benchmark.cpp`: transform, score, `searchByBoW`; real vocabulary when `ORB_VOCAB_PATH` is set, else a synthetic k = 10, L = 4 tree.)
- [x] **[AGENT]** gtest: self-score, loader round-trip (text vs binary). (`tests/bow_test.cpp`, `tests/bow_matching_test.cpp`; tiny k = 3, L = 3 vocabulary built in the test.)

**Exit criteria**

- [x] Self-score = 1.0. (Tiny vocabulary, and the real `ORBvoc.txt`: loaded k = 10, L = 6, 1 082 073 nodes, 971 814 words; the real-file test runs only with `ORB_VOCAB_PATH` set, run once on gcc-debug.)
- [ ] `SearchByBoW` agrees with projection matches. (Not done: needs real frames; the gtest checks it only against a synthetic known match set.)

**Measured (gcc-debug, not release):** text load of `ORBvoc.txt` about 1.75 s, binary (49 MB) about 0.14 s; transform of 1000 random descriptors 1.3 ms, `searchByBoW` of 1000 x 1000 random descriptors 0.2 ms (real vocabulary, levelsUp = 4).

---

### Phase 6 — Map, keyframes, local mapping, single-thread (XL)

**Goal:** a full local SLAM system, running in **single-thread mode first**.

Keyframe = a selected frame stored in the map. Covisibility graph = keyframes linked when they see the same map points. Spanning tree = a minimal tree over keyframes, used later for loop correction.

**What you learn:** map data structures, graph maintenance, triangulation, local BA, map culling.

**Tasks**

- [x] **[YOU]** `KeyFrame` and `MapPoint` (`src/map/keyframe.*`, `src/map/map_point.*`; written by an agent at the user's request):
  - [x] Representative descriptor (the one with the smallest median distance to the others).
  - [x] Mean viewing direction (normal).
  - [x] Valid distance range (scale invariance), plus the predicted pyramid level.
- [x] **[YOU]** Covisibility graph: weights = shared points, mirrored edges (`Map::updateCovisibility`), best-N query (`Map::bestCovisibleKeyFrames`).
- [x] **[YOU]** Spanning tree (`KeyFrame::parent` / `children`, `Map::spanningTreeRoot`; parent set at the first `updateCovisibility`, children re-attached on `eraseKeyFrame`; checked by `invariantViolations`; `LoopClosing` / essential graph use it).
- [x] **[YOU]** `TrackLocalMap`: match against the local map, then motion-only BA (`buildLocalMap` + `trackLocalMap`, `src/tracking`).
- [x] **[YOU]** Stereo keyframe decision: fewer than 100 tracked close points **and** more than 70 new close points could be created (`needNewKeyFrame`; new keyframes get map points from stereo depth, `insertKeyFrame`).
  - Real data, V1_01_easy, full run, gcc-release, single thread, no local mapping yet (`stereo_euroc --track`, then `tools/eval/ate.py`): 2912 / 2912 frames tracked, **ATE RMSE 0.0393 m** (mean 0.0363, median 0.0351, max 0.0888), track length 58.00 m against 58.56 m ground truth; 67 keyframes, 22297 map points at the end; about 2.1 ms per frame in `Tracker::track`. (Phase 4 VO with `VoMap`, same run: 2912 / 2912, RMSE 0.1361 m.)
  - Same run with `--local-ba` (local BA on every new keyframe, no culling / triangulation / fusion yet): 2912 / 2912 tracked, **ATE RMSE 0.0411 m** (mean 0.0383, median 0.0377, max 0.0823), track length 58.07 m; 66 keyframes, 22110 map points; 2.7 ms per frame in `Tracker::track` (baseline run on the same day: 0.0393 m, 67 / 22297, 2.1 ms). No gain yet: without map point culling and new-point triangulation, BA only polishes the stereo-depth points.
- [x] **[YOU]** `LocalMapping` (single-thread step `processKeyFrame(SharedMap&, KeyFrameId, LocalMappingParams, stop_token)`, `src/mapping/local_mapping.*`, tests `local_mapping_test.cpp`; written by an agent at the user's request). Each stage is read -> compute (no lock) -> apply, with its own on/off flag; no thread yet (Phase 7). Wired in the tracker behind `TrackerParams::localMapping` / `stereo_euroc --track --local-mapping` (default off; `--local-ba` still runs BA alone, via `LocalMappingParams::bundleAdjustmentOnly`):
  - [x] Process new keyframe (descriptor / normal / distance range of its points, covisibility).
  - [x] Map point culling (`cullMapPoints`). Needs the visible / found counters: `trackLocalMap` returns the map points that were in view (`LocalMapResult::visible`: matched points, plus local points projected inside the image and within the view angle) and the tracker adds visible / found through `Map::addPointSearchCounts` on every tracked frame, only when `localMapping` is on (so the default run and its baseline are untouched, checked: same 0.0393 m).
  - [x] Triangulation of new points (`triangulateNewPoints` / `applyNewPoints`).
  - [x] `SearchInNeighbors` fusion of duplicate points (`searchInNeighbors` / `applyFusion`).
  - [x] Local BA with Ceres (`DENSE_SCHUR`): kernel `optim::localBundleAdjustment` (`src/optim/local_ba.*`), map side `buildLocalBaInput` / `applyLocalBa` (`src/mapping/local_ba_adapter.*`); skipped if the stop token is set, and nothing is applied if it fires during the solve.
  - [x] Keyframe culling: drop keyframes whose points are 90% redundant (`findRedundantKeyFrames` / `cullKeyFrames`).
  - Real data, V1_01_easy, full run, gcc-release, single thread, `stereo_euroc --track --local-mapping`: 2912 / 2912 tracked, **ATE RMSE 0.0367 m** (mean 0.0344, median 0.0358, max 0.0879), 117 keyframes and 8432 map points at the end; about 4.9 ms per frame in `Tracker::track` (default run after the same fixes: 0.0390 m, 79 keyframes, 25967 points, 2.5 ms). Before the fixes: 0.0382 m, 92 keyframes, 5756 points, 3.2 ms (default 0.0393 m, 67 keyframes, 22297 points). Investigation of the shrinking map (ablation on the same sequence, before the fixes): all stages off 22297 points / 67 keyframes; culling alone 6305 / 106 (ATE 0.0492 m); + triangulation 7769 (0.0739 m); + fusion 7471 (0.0444 m); + local BA 5780 (0.0382 m); keyframe culling removes only 4 keyframes. So the loss comes from point culling together with the keyframe decision, not from fusion or triangulation. Measurements: the visible / found counters are wired correctly (per-point traces: found follows the frames where the point is matched); the age, found-ratio (0.25) and stereo-weighted observation (<= 3) rules are those of the original; 1 in 3 of the points created at a keyframe is not matched even in the next frame (keypoint not re-detected, descriptor changed, or the keypoint already belongs to another point), and after two more keyframes 80 % of the new stereo points still have only the observation of their creating keyframe, so they are culled correctly. Defects found and fixed: (1) `buildLocalMap` counted the reference keyframe's points seen by >= 3 keyframes; the original counts weighted observations (`Observations()`: a stereo observation is 2), so two stereo keyframes are enough. That made `referenceMatches` far too small, the `inliers < 0.75 * referenceMatches` rule rarely fired, keyframes were too far apart (one per 43 frames in the default run) and young points had no second keyframe to be seen by before the observation rule culled them. Fixed with `Map::weightedObservations` (also used by culling): +25 keyframes, 5756 -> 8432 points, ATE 0.0382 -> 0.0367 m. (2) Fusion used the raw `[minDistance, maxDistance]` range of a point; the original widens it by 0.8 / 1.2 (`kMinDistanceFactor`, `kMaxDistanceFactor`): fewer duplicates were found. (3) A fusion merge dropped the visible / found counters of the removed point; the kept point now adds them (as the original's `Replace`). (4) Triangulation matched every keypoint pair on the epipolar line without the original's orientation consistency check (three fullest bins of 30); without the bag of words this check is what removes most wrong pairs (`TriangulationParams::orientationBins`). With these fixes the map is 8432 points / 117 keyframes, not close to the default run's 25967 / 79: the default run never culls, so it keeps the points that the culling rules (correctly, as in the original) remove. More keyframes than in the default run follow from the weighted `referenceMatches` (default run: 67 -> 79). The run prints `final map: N keyframes, M map points`. Accuracy is slightly better than the default run (no loop closing yet, so the drift is still there).
- [x] **[YOU]** Memory model (see `docs/architecture.md`; `src/map/map.*`):
  - [x] The `Map` owns `KeyFrame` and `MapPoint` objects in slot-map arenas (one array per type).
  - [x] Objects refer to each other by generational IDs (`{index, generation}`), not pointers. Deleting an object bumps its slot's generation, so a stale ID fails lookup cleanly. This replaces `shared_ptr`/`weak_ptr` and the "bad" flag.
  - [x] Each `KeyFrame` / `MapPoint` also gets a creation `serial` from a counter that only goes up and is never reused. Use it for ordering and per-round markers. Use the slot ID only for lookup.
  - [x] Iterate in ID order, not heap-address order, so runs are deterministic.
  - [x] Map updates follow read → compute → apply: copy a small problem out under a shared lock, run the pure kernel with no lock held, then apply the result under an exclusive lock, skipping stale IDs. (`SharedMap::read` / `write`; the tracker reads the last-frame points and the local map, computes without the lock, and writes only keyframe insertions.)
  - [x] Two-way observation sync: changed only through `Map` functions; debug check `Map::invariantViolations` with gtests (`tests/map_test.cpp`).
- [x] **[AGENT]** Generic `SlotMap<T>` container with generational IDs, plus gtests (insert, erase, stale-ID lookup, stable iteration order). (`src/core/slot_map.hpp`, `tests/slot_map_test.cpp`)
- [x] **[AGENT]** Google Benchmark: local BA problem size vs time. (`benchmarks/local_ba_benchmark.cpp`)
- [x] **[AGENT]** Script to run all MH and V1 sequences and collect ATE. (`tools/eval/run_ate_table.py`)

**Exit criteria**

- [ ] MH and V1 sequences finish.
- [ ] ATE within about 2× of the paper, **without** loop closing.

---

### Phase 7 — Threads (M)

**Goal:** move LocalMapping to its own thread, safely.

**What you learn:** producer/consumer queues, cancellation, data races.

**Tasks**

- [x] **[YOU]** `LocalMapping` on `std::jthread` with `std::stop_token`. (`LocalMapper`, `src/mapping/local_mapper.*`, tests `local_mapper_test.cpp`; written by an agent at the user's request, not yet reviewed by the user. The thread starts in the constructor, runs `processKeyFrame` for each queued keyframe and is stopped and joined in the destructor. Wired in `Tracker` behind `TrackerParams::threaded` / `stereo_euroc --track --local-mapping --threaded`; `Tracker::finish()` waits for the queue.)
- [x] **[YOU]** Keyframe queue between Tracking and LocalMapping. (`LocalMapper::insertKeyFrame`: FIFO under one small mutex, which is never held together with the map lock.)
- [x] **[YOU]** `AcceptKeyFrames` flag (Tracking asks before inserting). (`LocalMapper::acceptKeyFrames` = queue empty and idle; `needNewKeyFrame` takes `mapperIdle` / `mapperQueue`: when local mapping is busy a wanted keyframe is inserted only while fewer than 3 wait, as the original does for stereo.)
- [x] **[YOU]** Abort-BA signal: the `std::stop_token` passed into local BA (stop local BA when a new keyframe arrives). (One stop source per keyframe: fired by `insertKeyFrame`, by `interruptBa` (the tracker calls it when it wants a keyframe but the mapper is busy), at the start if more keyframes already wait, and when the worker stops. A BA stopped mid-solve applies its partial result (as the original does); a token that already fired (a keyframe waits) also skips fusion and keyframe culling, and shutdown drops the queue.)
- [x] **[YOU]** One `std::shared_mutex` on the `Map`. Readers: tracking's local-map extraction and the viewer snapshot. Writers: the `apply(...)` calls. No per-object mutexes. (This is `SharedMap` from Phase 6: every access in tracking, mapping and the viewer goes through `read` / `write`; the new thread adds no lock on the map. Test `Threaded.*` runs a reader thread that takes the shared lock all the time while tracking and mapping write.)
- [x] **[YOU]** Keep the single-thread mode as a build/run option. (Default: `threaded = false`, nothing changes. Runtime option, not a build option. In threaded mode loop closing is switched off (it needs the map at rest; Phase 9 gives it its thread). Results are not deterministic: median of 5 runs.)
- [x] **[AGENT]** TSan CI job (Linux only; MSVC has no TSan).

**Exit criteria**

- [ ] TSan clean.
- [ ] ATE matches single-thread mode within noise.

---

### Phase 8 — Relocalization (M)

**Goal:** recover when tracking is lost.

PnP = Perspective-n-Point: compute camera pose from 3D–2D matches. RANSAC = random sample consensus, a robust fitting method.

**What you learn:** inverted indexes, place recognition, robust pose estimation.

**Tasks**

- [x] **[YOU]** `KeyFrameDatabase` inverted index (word → keyframes). (`src/map/keyframe_database.*`, held by the `Map` (`Map::keyFrameDatabase`, `Map::setKeyFrameBow`; `eraseKeyFrame` / `clear` keep it in step), so it follows the map lock and keyframe culling needs no extra call. Agent-written draft at the user's request, not yet reviewed by the user.)
- [x] **[YOU]** Relocalization candidate search. (`KeyFrameDatabase::detectRelocalizationCandidates(map, bow)`: words shared with more than 0.8 x the best count, L1 score, groups with the 10 best covisible neighbors by accumulated score, groups above 0.75 x the best, best member of each, best group first. `detectLoopCandidates(map, query, minScore, connected)` is the same query for Phase 9. Same status.)
- [x] **[YOU]** PnP + RANSAC: start with `cv::solvePnPRansac`. (`relocalize` in `src/tracking/tracker.*`: `searchByBoW` of each candidate's map points against the frame (nnRatio 0.75, at least 15 matches), `cv::solvePnPRansac` (AP3P, 300 iterations, 4 px; OpenCV draws its samples from a fixed-seed generator, so it is deterministic: tested), `optimizePose`, guided projection of the keyframe's other points (radius 10, distance 100, then radius 3, distance 64 if 30..50 inliers), accepted at 50 inliers; then the usual local map tracking. Wired in `Tracker`: used when the motion model and the last-pose search both fail, only with a vocabulary (`TrackerParams::vocabulary`, `relocalization`); a tracker with a vocabulary keeps its map while lost if it has more than 5 keyframes (the original's rule), else drops it after `maxLostFrames` as before. Without a vocabulary nothing changes (same 0.0367 m run). `TrackingResult::relocalized`. Same status.)
- [ ] **[YOU]** Optional later: your own EPnP.
- [x] **[AGENT]** Test harness that drops N frames on purpose. (`stereo_euroc --track --drop-frames START,COUNT` replaces those frames by black images; gtests `Relocalization.*` in `tests/tracker_test.cpp` drop 30 blank frames on the synthetic plane scene, `tests/keyframe_database_test.cpp`.)

**Exit criteria**

- [x] System recovers after artificially dropping 30 frames. Real data, V1_01_easy, full run, gcc-release, single thread, `stereo_euroc --track --local-mapping --vocab ORBvoc.bin --drop-frames 1000,30` (binary vocabulary from `vocab_convert`): the 30 black frames are lost, **frame 1030 (the first real one after the gap) is relocalized**, tracking continues to the end: 2882 / 2912 frames tracked (the 30 dropped have no pose), 1 relocalization, **ATE RMSE 0.0370 m** (mean 0.0345, max 0.0896), 116 keyframes; the same run without the gap: 0.0367 m (identical to the run without `--vocab`: 117 keyframes, 8432 points, so the vocabulary does not change the trajectory); the same gap without `--vocab`: the map is dropped after 10 lost frames and a new map starts, ATE 0.2356 m. Single run of each, not a median of 5. The relocalization needs 50 inliers: not tried on harder gaps (V1_02 / V1_03, or a gap with a long motion) and not on the other sequences.

**What was run (agent):** `tools/dev/build.sh gcc-debug` and `tools/dev/test.sh gcc-debug` (all tests pass, including 9 `KeyFrameDatabase.*` and 6 `Relocalization.*`), `tools/dev/build.sh gcc-release`, the three real runs above. Not run: clang / ASan / TSan presets, lint (`lint_changed.sh`), Windows presets.

---

### Phase 9 — Loop closing (XL)

**Goal:** detect revisited places and remove accumulated drift.

Sim3 = similarity transform (rotation, translation, scale). Essential graph = spanning tree + strong covisibility edges + loop edges; a sparse graph used for fast pose-graph optimization.

**What you learn:** place recognition, closed-form alignment, pose-graph optimization, global BA.

**Tasks**

- [x] **[YOU]** Loop detection with 3-keyframe consistency check.
  - Agent-written draft, not yet reviewed by you: `LoopClosing::processKeyFrame(SharedMap&, KeyFrameId)` (`src/loop/loop_closing.*`, single thread, called by the tracker after local mapping, `--loop-closing`, needs `--local-mapping --vocab`). No detection until 10 keyframes after the last loop; minimum score = lowest BoW score against the covisible neighbors; `KeyFrameDatabase::detectLoopCandidates` (neighbors excluded); `loop::LoopConsistency<KeyFrameId>` (threshold 3, tests in `tests/loop_consistency_test.cpp`). The matching helpers (`src/loop/loop_matching.*`: BoW match, `searchBySim3`, projection with a corrected pose) reuse `searchByBoW` / `searchByProjection`.
- [x] **[YOU]** `Sim3Solver`: Horn's closed-form method.
  - Agent-written draft, not yet reviewed by you: `loop::Sim3Solver` (`src/loop/sim3_solver.*`, RANSAC + Horn quaternion method, fixed seed, `iterate(n)` returns `std::expected`, tests in `tests/sim3_solver_test.cpp`). Used by `LoopClosing`: RANSAC 5 iterations per candidate in turn, more than 20 inliers (the original accepts `> 20`), 300 iterations, then a guided search with the result and a refinement `optim::optimizeRelativePose` (`src/optim/relative_pose.*`, Ceres, fixed-scale SE3 with the two reprojection errors, Huber, 5 iterations, then 10 after a rejection (5 if nothing was rejected), chi2 10; a match rejected in round 1 stays rejected in the final count; test `tests/relative_pose_test.cpp`) instead of g2o's `OptimizeSim3`. The guided search (`searchBySim3`, radius 7.5, Hamming limit 100 = `TH_HIGH` as in the original (`LoopClosingParams::sim3MaxDescriptorDistance`; the projection searches use 50), both directions; a target keypoint that an earlier pair holds is not hidden from the search, the point's pair is dropped instead) starts from the raw RANSAC pose; the refinement recounts the inliers with the final pose (as `OptimizeSim3` does). A loop is accepted with at least 20 inliers after the refinement and at least 40 matches after projecting the loop neighborhood (keypoints that already hold a match are skipped inside the projection search). The 4x4 eigenproblem of Horn's method is a small Jacobi routine (Eigen's fixed 4x4 solver triggers a false `-Wnull-dereference` of GCC 15 at -O3 under `-Werror`).
  - Scale is fixed to 1 for stereo, like the original (`bFixScale = true`): the Sim3 is an SE3 everywhere.
  - Why: stereo measures depth directly from a known baseline, so scale is observable and does not drift. Only rotation and translation need correction. Estimating scale would add noise for no benefit.
- [x] **[YOU]** `CorrectLoop` + map point fusion.
  - Agent-written draft, not yet reviewed by you: `LoopClosing::correct`. Corrected poses of the current keyframe's neighbors by propagation (`Tic * Scw`), their points moved with them, matched loop points merged into the current keyframe (`applyFusion`), the loop neighborhood fused into every corrected keyframe (`fuseIntoKeyFrame`, radius 4, reuses `mapping/fusion`), new covisibility links, essential graph, global BA. Each stage is read, compute (no lock), apply (`SharedMap`). The loop point always survives a merge and the Sim3 fusion tests only the descriptor distance inside the radius (no reprojection test), as the original. Difference: the spanning tree is not stored in the map: the parent of a keyframe is its strongest covisible neighbor at the time `processKeyFrame` first sees it (kept in `LoopClosing`, re-derived if the parent was culled), earlier loop edges are kept in `LoopClosing`. After a loop the tracker takes the corrected pose and points of the keyframe as its last frame (the velocity is relative and stays valid); with `--loop-closing` the written trajectory is rebuilt from the final keyframe poses (every frame keeps its pose relative to its reference keyframe), the per-frame poses go to `<trajectory>.online.tum`.
- [x] **[YOU]** Essential-graph optimization with Ceres (sparse solver).
  - Agent-written draft, not yet reviewed by the user: `optim/essential_graph.*` (`optimizeEssentialGraph`: pure function, SE3 6-DOF poses because the stereo scale is fixed, residual `log(Tji * Tiw * Tjw^-1)`, Ceres SPARSE_NORMAL_CHOLESKY, 20 iterations, no robust loss) and its map side `loop/loop_adapters.*` (`buildEssentialGraphInput`: all keyframes, the loop keyframe fixed; loop connections, spanning tree, earlier loop edges, covisibility edges with weight >= 100, each pair once; `applyEssentialGraph`: poses, then points follow their reference keyframe or the keyframe that corrected them).
- [x] **[YOU]** Global BA in a separate thread, then merge results into the map.
  - Agent-written at the user's request, not yet reviewed by the user: `optim/global_ba.*` (`globalBundleAdjustment`: `localBundleAdjustment` with only keyframe 0 fixed, SPARSE_SCHUR, 10 plain least-squares iterations (`GlobalBaParams::robust = false`, as `bRobust = false` of the original), stop token) and `loop/loop_adapters.*` (`buildGlobalBaInput`, `applyGlobalBa`, and `mergeGlobalBa` for the threaded case).
  - Default (`LoopClosingParams::threadedGlobalBa = false`): synchronous inside `LoopClosing::correct` after the essential graph, deterministic, same results as before. Threaded (`threadedGlobalBa = true`, `stereo_euroc --threaded-global-ba`, needs `--loop-closing`): `correct` reads the problem (keyframes and points as the map is right after the essential graph) and starts a `std::jthread` that runs the BA with no lock and then merges. The merge takes the "mapping gate" (a `shared_mutex`, held shared by the single-thread local mapping step through `LoopClosing::holdMapping()`, like the original stops local mapping during the merge) and the exclusive map lock. Keyframes of the problem get their optimized pose (keyframe 0 keeps its pose); a keyframe created meanwhile gets `Tchild,parent(old) * Tparent(corrected)` by a walk of the spanning tree from the root (parents first); a point of the problem gets its optimized position, a point created meanwhile moves with its reference keyframe (`R_new^-1 * (R_old * X)`); IDs erased meanwhile are skipped and counted (`GlobalBaOutcome`, logged by `Tracker::finish`).
  - Stop: a new loop stops and joins the running BA before its correction (`stopGlobalBa()`, the token reaches Ceres and also the wait for the gate); so does `map.clear()` of the tracker and the destructor (`jthread`). The map revision recorded at detection is compared before the correction: if a merge landed between detection and correction the detection is dropped (`LoopClosingStats::staleDetection`, the loop is found again at the next keyframe), which also covers known limitation 1 below for this race. `Tracker::finish` waits for the thread, so the final trajectory is rebuilt after the merge.
  - Not done: threaded local mapping (`--threaded`) still excludes loop closing; the tracker keeps its last-frame pose and points from before a merge (one frame of mismatch, as in the original); no real-data ATE run of `--threaded-global-ba` yet (non-deterministic: compare the median of 5 runs). Tests: `tests/loop_closing_test.cpp`, `LoopClosingThreadedBa.*` (merge removes the drift, keyframes added meanwhile follow their parents and their points keep their camera-frame position, a stop discards the result, destruction joins, a move keeps the thread valid), also under TSan.
- [x] **[AGENT]** Script: run all sequences 5 times, report median ATE table.

**Exit criteria**

- [x] Full ATE table, median of 5 runs. (gcc-release, single thread, `tools/eval/run_ate_table.py --extra-args "--track --local-mapping --vocab ORBvoc.bin --loop-closing"`, V1_01 - V2_03, uncommitted working tree of branch phase-10-viewer; MH_* not available. All 5 runs of each sequence gave the same RMSE to 4 digits: the single-thread run is deterministic, so the median equals every run. Rows below.)
- [x] Within about 1.5x of the paper on most sequences. (All five sequences with a paper value are at 0.60x - 1.04x of it.)
- [ ] V2_03 failure is acceptable (the paper fails too). (Ours does not lose tracking: 5/5 runs finish with ATE 0.2131 m, poor but no crash; no paper value to compare.)

| Sequence | median ATE [m] (5 runs) | paper [m] | ratio | `--threaded-global-ba`, median of 5 [m] |
|---|---|---|---|---|
| V1_01_easy | 0.0353 | 0.035 | 1.01x | - |
| V1_02_medium | 0.0209 | 0.020 | 1.04x | 0.0198 (all 5 equal) |
| V1_03_difficult | 0.0287 | 0.048 | 0.60x | - |
| V2_01_easy | 0.0282 | 0.037 | 0.76x | - |
| V2_02_medium | 0.0231 | 0.035 | 0.66x | 0.0249 (runs 0.0249 x4, 0.0219 x1) |
| V2_03_difficult | 0.2131 | fails | - | - |

The single-run table below predates later changes (V1_03 0.0662 -> 0.0287, V2_01 0.0649 -> 0.0282); the values above are the current ones. Not run: clang / ASan / TSan presets, MH_* sequences.

**What was run (agent, loop closing):** `tools/dev/build.sh gcc-debug` and `tools/dev/test.sh gcc-debug` (all tests pass, including `LoopClosing.*` on a synthetic ring of 40 keyframes with accumulated drift: the loop closes at the last keyframe, the mean center error after alignment drops below 5 cm with global BA and by at least 30 % with the essential graph alone, no loop on an open arc; `LoopMatching.*`, `RelativePose.*`), `tools/dev/build.sh gcc-release`. Real data, gcc-release, single thread, `stereo_euroc --track --local-mapping --vocab ORBvoc.bin [--loop-closing]`, **one run each** (not a median of 5), ATE RMSE with `tools/eval/ate.py`:

| Sequence | without `--loop-closing` | with (final, rebuilt from keyframes) | with, online (per-frame, `.online.tum`) | loops closed | paper |
|---|---|---|---|---|---|
| V1_01_easy | 0.0367 m | 0.0352 m | 0.0367 m | 0 | 0.035 |
| V1_02_medium | 0.0458 m | 0.0205 m | 0.0227 m | 1 | 0.020 |
| V1_03_difficult | 0.1028 m | 0.0662 m | 0.1222 m | 2 | 0.048 |
| V2_01_easy | 0.0547 m | 0.0649 m (worse) | 0.0564 m | 1 | 0.037 |
| V2_02_medium | 0.0969 m | 0.0231 m | 0.0609 m | 2 | 0.035 |

(The "with" column of V1_02, V2_01, V2_02 was rerun after the review fixes of the relative-pose classification, the BoW weight skip, the guided search, the culled-reference chain, the Sim3 acceptance (`> 20`) and the essential-graph failure handling: before, 0.0190 / 0.0676 / 0.0246 m, after (Hamming limit 100 restored) 0.0205 / 0.0649 / 0.0231 m; V1_01 and V1_03 were not rerun. One run each.)

(Before the review fixes of the Sim3 refinement, guided search, fusion and global BA: V1_02 0.0214 m, V2_01 0.0670 m; the others were not run then.)

- The two columns are not exactly comparable: without the flag the trajectory is the per-frame online pose, with it the trajectory is rebuilt from the final keyframe poses. V1_01 closes no loop, so its 0.0367 -> 0.0352 comes from that rebuild alone (local BA keeps correcting the keyframes).
- Comparison with the original ORB-SLAM2 on V1_01 - V2_03 (one run each, ATE, keyframes, points, loops, time): `docs/compare_original.md`, `tools/eval/compare_original.py`.
- V1_01: no loop. The original ORB-SLAM2 closes none either (3 runs of the patched original in WSL2: no "Loop detected!"). About 110 keyframe queries have consistent candidates, none reaches 20 bag-of-words matches.
- V1_02: the loop at frame 866 (40 Sim3 inliers, 198 matches after projection) moves the camera by 0.05 m. V1_03: 2 loops (e.g. frame 1450, 40 inliers, camera moved 0.23 m). V2_02: 2 loops (frames 649 and 895, 46 and 36 inliers).
- V2_01: the loop at frame 2054 has only 28 Sim3 inliers (92 matches after projection), all on one surface 4.1 - 5.3 m away, and the Sim3 places the current keyframe about 0.25 m away from where the ground truth puts it (distance to the loop keyframe 1.47 m, truth 1.72 m, before the correction 1.67 m). The pose graph spreads this over the map. Not fixed: no stricter acceptance test than the counts above (20 refined inliers, 40 total matches) was added. Open for you to decide (for example a minimum spread of the inliers, or more inliers for the final decision).
- Idea for V2_01, not implemented: the right-image residual (`uR`, the stereo disparity of the keypoints) is not part of the Sim3 refinement (two monocular reprojection errors only). A deviation to test: add the `uR` residual of the matched keypoints to `optimizeRelativePose` and to the inlier test, or require the loop to agree with the stereo depth. The review fixes barely changed V2_01 (0.0676 -> 0.0649 m, still worse than without loop closing).
- Known limitations of the agent draft (not fixed): (1) the candidate and Sim3 stages compute under the shared read lock and the correction is applied without checking that the map did not change in between; in the single-thread build nothing else runs, but a threaded version needs a `mapRevision` check before the apply step. (2) Keyframes are ordered by creation serial where the order matters (spanning tree, global BA input, loop candidate scan), but `std::set` / `std::map` keyed by the slot ID still break some ties by ID. (3) The image bounds of the projection search are assumed to be [0, 2 cx] x [0, 2 cy] (the original uses the undistorted image corners). (4) The "10 keyframes since the last loop" test counts the keyframes seen by `processKeyFrame`, not keyframe ids. (5) The loop candidate order is the scan order by seed keyframe age, like the original, not sorted by score (relocalization keeps best group first).
- Not run: V2_03, the 5-run median table, clang / ASan / TSan presets, lint (`lint_changed.sh`), Windows presets.

---

### Phase 10 — Viewer + polish (M)

**Goal:** a live viewer and tooling for long-term work.

**Owner:** **[YOU or AGENT]** — user's choice for the viewer.

**Design rules**

- The viewer reads **thread-safe snapshots** (copy under a mutex, or a double buffer).
- The viewer **never** touches live map objects.
- SLAM must build and run with the viewer disabled (`viewer` feature off).

**Tasks**

- [x] **[AGENT]** GLFW window with OpenGL 3.1 + Dear ImGui docking: `thirdparty/glviz`. First use: `stereo_euroc --show` (raw vs rectified pair).
- [x] **[YOU or AGENT]** Rectified image with keypoints and matches. (Agent, on the user's request; so are the other viewer items.)
- [x] **[YOU or AGENT]** 3D map points.
- [x] **[YOU or AGENT]** Keyframe frustums. (`makeMapSnapshot` in `src/map/map_snapshot.hpp` fills `MapSnapshot`; the app publishes it when the map changed.)
- [x] **[YOU or AGENT]** Covisibility edges. (Drawn from 100 shared points up, like the original, with the spanning tree; slider and checkboxes in the Display panel.)
- [x] **[YOU or AGENT]** Trajectory vs ground truth.
- [x] **[YOU or AGENT]** ImGui panels: stats, pause, step.
- [ ] **[AGENT]** Tracy profiling zones (behind the `profiling` feature). Done in `src/core/profiling.hpp` (option `ORB_ENABLE_PROFILING`), built against a local Tracy 0.14.1. Not ticked: the vcpkg port (0.15.0) was not built and no trace was captured.
- [ ] **[AGENT]** Nightly regression benchmark on 2 sequences. Done: `tools/eval/nightly_regression.sh` (V1_01, V2_01 with limits) and `.github/workflows/nightly.yml`. Not ticked: the workflow never ran on GitHub, and it skips until `NIGHTLY_RUNNER` and `EUROC_DIR` point at a runner with the data.
- [x] **[AGENT]** Optional: map save/load. (`src/io/map_file.hpp`, `stereo_euroc --save-map`; loading is a library function, the app cannot start from a saved map.)

**Exit criteria**

- [ ] Viewer shows a live map without slowing tracking noticeably.
- [ ] Build with viewer disabled still passes CI.

---

## 8. Debugging strategy

- **Deterministic single-thread mode from day one.**
  - Fixed RANSAC seeds.
  - One thread, same input → same output.
  - Makes bugs reproducible and diffs meaningful.
- **Log per-frame data** with spdlog (keypoint count, stereo matches, tracked points, pose).
- **Unit test each block** on synthetic data before running a full sequence.
- **Optional reference oracle:**
  - Build the original ORB-SLAM2 in WSL2 or Docker.
  - Patch it to dump per-frame keypoints, stereo matches and poses.
  - Diff your output against it, phase by phase.
  - It needs small patches to build with OpenCV 4. **VERIFY** the exact patches.
- **Cross-check** against ORB-SLAM3 and stella_vslam source when behavior is unclear.

### Deviations from original ORB-SLAM2

Known, deliberate differences (so that a diff against the original oracle is not a surprise):

- **Stereo median test** keeps a match if `SAD <= 1.5 * 1.4 * median`; the original keeps it only if `SAD < ...`. The difference matters at median 0 (perfect-match images), where the original would drop every match.
- **Disparity == maxDisparity** is accepted (range check is inclusive on both ends).
- **Row lookup** of the left keypoint uses `lround(v)`; the original truncates the float to an int.
- **Keypoint grid** cell = `floor((x - minX) * cellsPerPixel)`; the original uses `round`, which puts a keypoint in the next cell from the half-cell mark on.
- **`featuresInArea` order**: cells are visited row-major (the original is column-major), so the result order differs. The set of results is the same.
- **SAD window bounds check** covers the whole shifted window on both sides of the search range; the original checks less carefully and can read outside the level image.
- **Keypoints are AoS `cv::KeyPoint`** (the architecture document prefers SoA). Revisit if profiling asks for it.
- **`KeypointGrid` / `featuresInArea` live in `src/features/keypoint_grid.*`** (moved out of `map/frame.hpp`, same namespace and names), because `searchByProjection` is a `features` kernel and `features` must not depend on `map`.
- **`searchByProjection` is one-to-one**: a keypoint claimed by several map points keeps only the closest one (the original allows duplicates). The ratio test (`nnRatio`) is off by default for the last-frame search, as in the original. The level range is a fixed `level - 1 .. level + 1` (parameters `levelsBelow` / `levelsAbove`); the original picks the range from the forward / backward camera motion.
- **(Phase 4, replaced in Phase 6 by the keyframe map, see below.) VO map was a flat struct of arrays (`VoMap`)** with a "last observed frame" per point; points unseen for more than 2 frames are dropped. The original matches against `LastFrame` points only. Matched points take the newest descriptor (the original keeps a distinctive descriptor per point).
- **Map initialization** needs `minInitPoints = 50` keypoints with a stereo depth (the original: more than 500 keypoints). The stereo VO has no keyframe yet: new points are created after every tracked frame from the nearest unmatched keypoints (all close ones, at least 100), like the original's temporary points.
- **Fallback tracking** (no bag of words yet): when the motion model fails the search is repeated around the last pose with a 4 x wider radius. After `maxLostFrames` (10) failures the map is dropped and the tracker initializes again at the last good pose (the original resets the whole system).
- **Pose optimizer solves the normal equations with a hand-written 6 x 6 Cholesky**, not `Eigen::LDLT`: GCC 15 `-O3` reports a false `-Wnull-dereference` inside Eigen's LDLT (an error with warnings-as-errors). It lives in `detail::solveSpd6` (`optim/spd_solve.hpp`); a pivot below `1e-12` times its diagonal entry counts as singular and stops the optimization at the pose reached.
- **Pose optimizer rounds continue from the refined pose.** Each round starts from the pose the previous round found; the original restarts every round from the initial pose (only the outlier flags carry over).
- **Plain Gauss-Newton**, no Levenberg-Marquardt damping and no cost check after a step; the original uses g2o's LM. A step is never rejected here, so a very bad initial pose can diverge (the constant-velocity prediction is close enough in practice).
- **Orientation histogram uses 30 bins of 12 degrees** (`orientationBins = 30`, bin = `round(angle * 30 / 360)`). As far as we can tell the original computes the bin with `factor = 1 / HISTO_LENGTH` (= 1/30) instead of `HISTO_LENGTH / 360`, so its bins are effectively 30 degrees wide (about 12 used); kept as a quirk-free variant here. Not verified against a patched build.
- **`addNewPoints` counts only the points it adds.** The original's `nPoints` (the temporary points of `UpdateLastFrame`) also includes the keypoints that already have a map point, and stops at `depth > thDepth && nPoints > 100`; here the 100-point minimum applies to new points only, so a few more far points can be added.
- **`addNewPoints` became `selectNewPointKeypoints`** (same rule, now used for the temporary points of the last frame and for the new points of a keyframe).

Phase 6 (map, keyframes, tracking against the local map; written by an agent at the user's request):

- **`SlotMap<T>` is header-only in `core`** (`core/slot_map.hpp`), IDs are `SlotId<T>` (`KeyFrameId`, `MapPointId` do not convert into each other). Freed slots are reused last-in first-out; a slot whose generation would wrap is retired. `clear()` bumps every generation (old IDs stay stale) and refills from index 0.
- **One serial counter for keyframes and points** (the `Map`'s `nextSerial`, starts at 1, survives `clear()`).
- **`Map` is a class**, not a struct: the arenas are private, readers get const access, every change goes through `addKeyFrame`, `addMapPoint`, `addObservation`, `eraseObservation`, `eraseMapPoint`, `updateMapPoint`, `updateCovisibility`, `clear`. `SharedMap` wraps it with the one `std::shared_mutex` (`read` / `write` return the callable's result by value, so no reference leaves the lock). `Map::revision()` goes up on every change (the viewer overlay uses it to know when to copy the points).
- **`eraseObservation` erases a point left without observations** and hands the reference keyframe to the oldest remaining observer. The original sets the bad flag at <= 2 observations; that is culling policy and comes with local mapping.
- **Covisibility** is recomputed per keyframe by `updateCovisibility` (like the original's `UpdateConnections`) and mirrored into the neighbors, so edges are always symmetric; weight >= 15, else only the strongest edge. Edges are sorted by weight, ties by serial (the edge keeps a copy of the neighbor's serial). Erasing points does not update weights by itself.
- **`MapPoint::normal` is a unit vector** (camera -> point). The original keeps the mean of the unit rays without normalizing it again. The projection matcher wants the opposite direction (point -> camera), so tracking negates it when it builds the search arrays.
- **Representative descriptor** uses the lower median of each row of the distance table (as the original's `0.5 * (N - 1)` index).
- **Keyframe insertion does part of the "process new keyframe" work inline** (also without local mapping) (`insertKeyFrame`): the keyframe observes its tracked map points, their descriptor / normal / distance range are updated, new points come from the stereo depth (close ones + at least 100, counting only new ones), then the covisibility is updated. No triangulation, fusion, culling or local BA: the map grows (V1_01_easy: 67 keyframes, 22297 points).
- **The motion model searches the last frame**: its map points (point descriptor, level and angle of the last frame's keypoint) plus temporary points from its stereo depth (the original's `UpdateLastFrame` points, never stored in the map). This replaces `VoMap`.
- **Local map**: K1 = keyframes observing a matched point (votes), reference = most votes (ties: the older keyframe; if no matched point is in the map, the previous reference alone); K2 = for each K1 keyframe the first of its 10 best covisible neighbors not in the local map yet; at most 80 keyframes. No spanning-tree parent / children yet. Points: once each, in serial order, without the ones matched already; frustum check = in front, distance in [0.8 min, 1.2 max]; the view angle (cos >= 0.5) and the image bounds are checked by `searchByProjection`.
- **Local map search**: one fixed radius of 4 px at level 0 (the original uses 2.5 px for points seen almost head-on and 4 px otherwise), levels `predicted - 1 .. predicted + 1` (original: `predicted - 1 .. predicted`), ratio 0.8, no orientation check. A keypoint matched to a map point keeps it; a match to a temporary point is replaced. No visible / found counters yet (they serve culling).
- **Tracking success** after the local map: >= 30 map point inliers (temporary points help the pose but do not count), as the original.
- **Keyframe decision (single thread)**: local mapping is always idle and `minFrames` = 0, so the original's "enough time passed" conditions are always true; what remains is `(inliers < 0.75 * referenceMatches || (trackedClose < 100 && nonTrackedClose > 70)) && inliers > 15`, with `referenceMatches` = points of the reference keyframe with a weighted observation count >= 3 (a stereo observation counts 2, as the original's `Observations()`; >= 2 while the map has <= 2 keyframes). Relocalization conditions are left out (no relocalization yet).

Phase 7 (local mapping thread; written by an agent at the user's request):

- **Compute on a detached copy.** Triangulation, fusion and keyframe culling copy the keyframes they visit (`Map::extract`, with their points; fresh IDs, translated back for the apply) under the shared lock and compute with no lock held. Recent-point culling still scans the points under the shared lock (a cheap filter), the decision is made outside.
- **The stop token is also the backlog signal** (the original's `CheckNewKeyFrames`): once a keyframe waits, fusion, local BA and keyframe culling of the one in progress are skipped. Keyframe culling never culls a keyframe newer than the one in progress.
- **A BA stopped mid-solve applies its partial result**, as the original does (round 2 is skipped, outliers are classified from the iterate reached). Global BA discards a stopped result.
- **A busy mapper takes a keyframe only for a strong reason** (inliers < 0.25 of the reference, close points, or `maxFramesSinceKeyFrame` = 20 frames since the last keyframe) and only while fewer than 3 wait, like the original; `interruptBa` uses the same gate.
- **The tracker anchors its last pose to the reference keyframe** (`lastReference` + `lastTcr`) and rebuilds `lastTcw` from the reference at the start of each frame, so a BA that moved the reference does not leak into the velocity or the search. `tcr` is computed in the same map state as the pose (a reference that was culled is resolved through `Map::resolveReference`).
- **`--threaded` cannot be combined with `--loop-closing`** (the app rejects it; the tracker also keeps loop closing off in that mode).

---

## 9. Agent task list (consolidated)

### Phase 0
- [x] `vcpkg.json` with pinned baseline and features `viewer`, `tests`, `benchmarks`, `profiling`
- [x] `CMakePresets.json` (msvc, clang-cl, gcc, clang; debug/release; asan; tsan on Linux)
- [x] Warnings-as-errors policy
- [x] `.clang-format`
- [x] GitHub Actions CI (Windows + Linux) with vcpkg binary caching
- [x] Eigen 5 + Sophus + Ceres compile-and-run smoke test (fallback: Eigen 3.4.x override)
- [x] gtest and Google Benchmark wiring

### Phase 1
- [x] EuRoC loader
- [x] TUM trajectory writer
- [x] Config loader (`cv::FileStorage` + `std::expected`)
- [x] Eval scripts (evo + cam0 → body frame via `T_BS`)

### Phase 2
- [x] ORB extractor gtests (rotation invariance etc.)
- [x] ORB extractor benchmark

### Phase 3
- [x] Depth overlay debug dump (`writeDepthOverlay`, `stereo_euroc --dump-depth <dir>`)
- [x] Grid and depth gtests

### Phase 4
- [x] `tools/eval/ate.py`: dependency-free ATE (cam0 -> body, SE3 alignment) for machines without evo
- [x] Pose optimizer synthetic gtests
- [x] Pose optimizer benchmark
- [x] Matcher benchmark

### Phase 5
- [x] `ORBvoc.txt` → binary converter
- [x] BoW transform benchmark
- [x] BoW gtests

### Phase 6
- [x] Generic `SlotMap<T>` container (generational IDs) + gtests
- [ ] Local BA benchmark
- [ ] Multi-sequence ATE script

### Phase 7
- [x] TSan CI job (Linux only)

### Phase 8
- [x] Frame-drop test harness

### Phase 9
- [x] 5-run median ATE table script
- [x] Loop detection + consistency, Sim3 (RANSAC + refinement), CorrectLoop + fusion, essential graph (agent drafts, not yet reviewed)
- [ ] Global BA in a thread + merge (synchronous version only)

### Phase 10
- [x] Viewer (if the user chooses to delegate it)
- [ ] Tracy profiling
- [ ] Nightly regression benchmark on 2 sequences
- [x] Optional map save/load

---

## 10. Risks

| Risk | Impact | Mitigation |
|---|---|---|
| Eigen 5 compatibility | Sophus/Ceres were mainly developed against Eigen 3.4. Build or runtime errors possible. | Phase 0 smoke test (compile + run). Fallback: vcpkg `overrides` pinning Eigen 3.4.x. |
| Non-determinism | Multi-threaded runs give different results. Hard to debug and compare. | Single-thread deterministic mode with fixed seeds. Report median of 5 runs. |
| GPL licensing | A close re-implementation is likely a derivative work of GPLv3 code. | License this repo under GPLv3. |
| Ceres vs g2o speed for local BA | Not benchmarked. Ceres may be slower than the original g2o for local BA. | Measure with Google Benchmark. Tune solver options (`DENSE_SCHUR`, threads). |
| Viewer ports | glfw3 on Linux needs system X11 dev packages; CI does not install them. | Viewer stays opt-in (`ORB_BUILD_VIEWER`, feature `viewer`). Port and feature names verified at the baseline. |
| OpenCV / Ceres vcpkg feature names unverified | Missing modules or sparse solver. | **VERIFY** in the vcpkg ports tree during Phase 0. |
| Frame mismatch in evaluation | Wrong ATE if cam0 estimate is compared to body-frame ground truth. | Always convert with `T_BS` before `evo_ape`. |
| Single map lock stalls tracking | Tracking waits while loop correction or the Global BA merge is applied. | Keep exclusive sections short (apply only). Measure with Tracy. Split locks only if measured. |
| Global BA merge complexity | Keyframes created during Global BA must get their correction through the spanning tree. | Design the delta carefully. Test on a synthetic map. |
| Two-way observation sync | KeyFrame → points and MapPoint → observations can disagree. | Change them only through Map functions. Add a debug invariant check. Add gtests. |
| Stale IDs | Every lookup can fail after deletion. | Lookup returns a pointer or optional. Handle failure at every call site. |

---

## 11. Sources

| Source | Link |
|---|---|
| ORB-SLAM2 paper (arXiv) | https://arxiv.org/abs/1610.06475 |
| ORB-SLAM2 original code | https://github.com/raulmur/ORB_SLAM2 |
| ORB-SLAM3 | https://github.com/UZ-SLAMLab/ORB_SLAM3 |
| stella_vslam | https://github.com/stella-cv/stella_vslam |
| EuRoC MAV dataset index | https://projects.asl.ethz.ch/datasets/euroc-mav/ |
| EuRoC on ETH Research Collection | DOI 10.3929/ethz-b-000690084 |
| evo | https://github.com/MichaelGrupp/evo |
| vcpkg ports | https://github.com/microsoft/vcpkg/tree/master/ports |
| C++23 compiler support | https://en.cppreference.com/w/cpp/compiler_support/23.html |
| Architecture (this repo) | [docs/architecture.md](architecture.md) |

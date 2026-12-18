# Architecture review

Date: 2026-12-16. Scope: `docs/architecture.md`, `docs/ROADMAP.md`, `docs/VIEWER_UX_HANDOVER.md`, and the code in `src/`, `tests/`, `benchmarks/`, `tools/`.
Status at review time: Phases 0-4 done (Phase 4 VO runs on V1_01_easy). Phase 5 (BoW) is next. Viewer work (Phase 10) is ahead of schedule.

Markers follow `CLAUDE.md`: **[YOU]** = core SLAM logic the user writes, **[AGENT]** = infrastructure.

## 1. Summary

The design is sound and the code follows it. The risks are in what is not built yet: the real `Map`, the worker threads, and who owns them. Four design gaps should be closed in `architecture.md` before Phase 6 starts:

1. Results computed outside the lock can overwrite newer map changes (stale-result problem).
2. Partial local BA results and the global BA merge are still undecided.
3. `cv::Mat` descriptors share memory on copy, which breaks the "copy out under lock" rule.
4. No layer owns the workers, queues and the single-thread / multi-thread switch.

## 2. What is already good (verified in code)

| Rule | Status | Evidence |
|---|---|---|
| `optim` must not depend on `map` | Holds | `orb_slam2_optim` links only Eigen + Sophus; no `#include "map/` in `src/optim` |
| No inheritance hierarchies | Holds | No `virtual` and no `: public` in `src/` |
| No raw/shared pointers to SLAM objects | Holds | `shared_ptr` only inside `SnapshotBuffer<T>` and viewer-local code |
| `std::expected` for config and I/O | Holds | config, sensor_config, euroc_loader, euroc_groundtruth, stereo_rectifier, tum_writer, depth_overlay. Only `try/catch` is CLI11's `ParseError` in `main.cpp` |
| Poses use Sophus, not `cv::Mat` | Holds | `Frame::tcw`, `TrackingResult::tcw` are `SE3d` |
| Viewer reads snapshots only | Holds | `orb_slam2_viewer` does not link `map` or `tracking`; hand-off via `SnapshotBuffer` + `EventQueue`; GL only on the main thread |
| No OpenCV in `core` headers | Holds | `opencv_core` is PRIVATE in `orb_slam2_core` |
| No global mutable state / singletons | Holds | none found by grep |
| Target graph is acyclic | Holds | `core <- features <- map <- tracking <- app`; `optim` leaf; `io` branch off `core`; viewer -> `io` + glviz |

## 3. Current gaps between design and code

These are expected for the current phase. Listed so nothing is forgotten.

- `map/` contains only `Frame`. No `SlotMap`, `KeyFrame`, `MapPoint`, `Map` yet.
- `tracking::VoMap` is an interim SoA map (comment: "Phase 6 replaces it").
- `bow/`, `mapping/`, `loop/` directories do not exist yet.
- `features` exposes `cv::Mat` / `cv::KeyPoint` publicly (`opencv_core` PUBLIC), so OpenCV types reach `map` and `tracking`. The doc prefers SoA `Features`; the roadmap records AoS `cv::KeyPoint` as a deliberate deviation.
- `orb_slam2_viewer` links `orb_slam2::io` PUBLIC. The doc says the viewer depends on `core` snapshots. Check if the `io` link is really needed.
- `app/main.cpp` (~640 lines) holds `Options`, `Pipeline`, the worker thread and `ShowSession` (SLAM -> viewer conversion). The doc says filling `MapSnapshot` is part of map/mapping work.

## 4. Recommendations (ranked)

### R1. Close the stale-result gap in read -> compute -> apply  [YOU, design]

Generational IDs catch **deleted** objects. They do not catch objects that were **changed** while a kernel ran without the lock.

Example: local BA copies 10 keyframe poses and starts solving. Loop closing then corrects those poses. Local BA's `apply` writes the old poses back. The loop correction is lost with no error.

Proposal:
- Add a map epoch counter. Loop correction and the global BA merge increment it. Each result carries the epoch it was read at. `apply` drops (or re-bases) results with an old epoch.
- Keep the original protocol as well: LoopClosing requests LocalMapping to stop and waits until it has stopped before correcting.
- Write both into `architecture.md` section 6 (threading).

### R2. Decide the two open questions before Phase 6  [YOU, design]

- **Partial local BA after stop.** `architecture.md` section 9: "Decide whether to apply it. Check what the original does." From memory (not verified): the original skips the second optimization round on abort but still writes back the results it has. Verify in `Optimizer::LocalBundleAdjustment` and record the rule.
- **Global BA merge.** The doc already plans to propagate the correction through the spanning tree and correct new points through their reference keyframe. Combine this with the epoch from R1.

### R3. Value-type descriptors in KeyFrame and MapPoint  [YOU, design]

Copying a `cv::Mat` shares its buffer. A "copy out under the lock" can then share memory with the live map: a data race that TSan may not catch reliably. `map/frame.hpp` already warns: "A KeyFrame must clone() the descriptors it keeps".

Proposal: store descriptors as a value type, e.g. `std::array<std::uint8_t, 32>` (or 4 x `std::uint64_t`) per keypoint. It copies safely, and Hamming distance becomes a simple popcount. Keep `cv::Mat` for images only.

### R4. Add a system layer that owns workers and queues  [check marker: Phase 7]

The doc describes workers but not who owns them. Today the only candidate is `main.cpp`.

Proposal:
- Each worker = a pure `step(...)` function + a generic thread loop, e.g. `runWorker(queue, step, stopToken)`.
- Single-thread deterministic mode calls `step` inline after each frame. Same code in both modes; tests drive `step` directly.
- Move `Pipeline` and the SLAM -> snapshot conversion out of `main.cpp` into a library target so integration tests can run them.
- Define keyframe-queue rules now: capacity, and whether Tracking waits or skips the keyframe when full (original: Tracking asks `AcceptKeyFrames`). Consider reusing `core/event_queue.hpp`.

### R5. Safety nets before Phase 6  [AGENT tooling around YOU code]

- **Map invariant checker** `checkInvariants(map)`: `KeyFrame::points` and `MapPoint::observations` agree, covisibility is symmetric, the spanning tree has no cycle, no stale IDs stored. Run it in tests and after every `apply` in debug builds. The doc calls observation sync "the main invariant of the Map"; nothing checks it automatically yet.
- **Synthetic stereo world generator**: known 3D points, known camera path including a loop, keypoints and descriptors generated from them. Tests tracking, mapping and loop closing against exact ground truth without images.
- **Golden trajectory test** in single-thread mode: same input -> same output (hash or tolerance on the TUM file).

### R6. Reprioritize viewer work and update the docs  [AGENT]

- The viewer is polished while BoW and the Map (the learning goal) are not started. `ShowSession` is built on `VoMap`, so much of it will be rewritten when the real Map exists. Suggest freezing viewer features until a real `MapSnapshot` is produced from `Map`.
- `ROADMAP.md` Phase 10 checkboxes do not reflect the committed viewer work.
- `architecture.md` section 10 "Still open": the roadmap's Phase 10 rules do not mention `MapSnapshot` in `core` yet.
- `VIEWER_UX_HANDOVER.md` says its work is uncommitted; git log shows it committed (e.g. 7773c77, 63e09ba).
- Phase 1-3 exit criteria are unticked (real-data checks pending). Phase 0 "CI is green" is unticked.
- `CLAUDE.md` and the roadmap mention Google Benchmark 1.10.0; the registry has 1.9.5.

### R7. Measure first  [lower priority]

- **Single map lock.** Measure with Tracy before splitting, as the doc says. Extra item: on Linux, `std::shared_mutex` may let a steady stream of readers delay the writer (not verified on this setup). Rate-limit viewer snapshots to about 10-20 Hz.
- **Pose optimizer** is plain Gauss-Newton without damping or a cost check (roadmap deviation). A bad initial pose could diverge. Algorithm work, [YOU].
- **AoS vs SoA** for map objects: keep AoS until Google Benchmark shows a need (doc already says this).
- **Ceres vs g2o speed** for local BA: not benchmarked yet.
- **`Frame` lives in `map/`** but has no map dependency. Moving it would leave `map` meaning only "the Map". Cosmetic.

## 5. Suggested order

1. R1 + R2 + R3: update `architecture.md` (design only, before Phase 6 code).
2. R6 doc fixes.
3. Generic `SlotMap` with strong `SlotId` / `Serial` types + tests ([AGENT] per `architecture.md`).
4. R5 synthetic world generator, then the invariant checker harness once `Map` exists.
5. R4 system layer at Phase 7 (confirm marker first).
6. R7 items when profiling data exists.

## 6. Open items needing the user's decision

- Phase 7 worker infrastructure: [YOU] or [AGENT]?
- Freeze viewer features until Phase 6 delivers `MapSnapshot`?
- Value-type descriptors (R3): accept, or keep `cv::Mat` with a strict `clone()` rule?

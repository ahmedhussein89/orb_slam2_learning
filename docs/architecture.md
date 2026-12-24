# ORB-SLAM2 Architecture

This document describes how the code is organized: what kinds of code exist, how the map is stored, and how threads share it.
`ROADMAP.md` is still the source of truth for phases and scope. Section 10 lists how the roadmap was updated to match this document.

All code below is **signatures and data shapes only**. Names are illustrative. Function bodies are **[YOU]** tasks.

---

## 1. Summary

Style: **functional core, data-oriented state, thin imperative shell.**

- **Functional core:** algorithms are pure functions. Same input gives same output. No hidden state.
- **Data-oriented state:** the map is plain data stored in arrays ("arenas"), addressed by stable IDs, not by pointers.
- **Thin imperative shell:** a few worker threads. Each one repeats the same steps: **read** a small problem from the map, **compute** with a pure function, **apply** the result back.

There is no inheritance and there are no virtual class hierarchies.

---

## 2. Design principles

- **Struct + free functions by default.** Use a class only when there is an invariant to protect or a resource to own (C++ Core Guidelines C.2).
  - Classes: `StereoCamera` (consistent intrinsics and baseline), `Vocabulary` (owns the tree), `SlotMap` (owns storage, keeps IDs valid), worker threads (own a `std::jthread`).
  - Sophus `SE3d` and `Sim3d` are fine as they are.
- **Pure kernels.** A kernel is a function that does one algorithm step.
  - No globals, no hidden state, no locks inside.
  - All parameters are passed explicitly (a `Params` struct per kernel).
  - Deterministic: random choices (RANSAC) take a seed from the params.
- **Data-oriented means "design around access patterns".** It does not mean "SoA everywhere".
  - SoA = structure of arrays: one array per field, instead of one array of structs (AoS = array of structs).
  - Use SoA for hot per-frame data. Keypoints: `x`, `y`, `octave`, `angle`, `response` in separate arrays. Descriptors: contiguous 32-byte rows.
  - Map objects (`KeyFrame`, `MapPoint`) start as plain structs (AoS) inside slot maps. Change the layout only where a benchmark shows a problem.
- **Plain loops in hot kernels.** Avoid heavy `std::ranges` pipelines there. They can be slow in MSVC debug builds, because many small calls are not inlined. Ranges are fine in cold code.

---

## 3. The four kinds of code

| Kind | What it is | Examples | Rules |
|---|---|---|---|
| **A. Plain data** | Values. Copy and compare freely. No identity. | `Features`, `Frame`, `StereoCamera`, `BowVector`, `Sophus::SE3d` | No pointers into the map. May use IDs. |
| **B. Pure kernels** | Free functions that do one algorithm step. | `extract_orb`, `match_stereo`, `search_by_projection`, `optimize_pose`, `local_ba`, `essential_graph_opt`, `global_ba`, `solve_sim3`, `bow_transform` | No locks, no globals, explicit params, deterministic. Unit-testable on synthetic data. |
| **C. The Map** | The only shared mutable state. | `Map` with slot-map arenas of `KeyFrame` and `MapPoint` | Changed only by `apply(...)` functions, under the map lock. |
| **D. Workers** | Threads that run the read → compute → apply loop. | Tracking, LocalMapping, LoopClosing, GlobalBA | Thin. Glue code only. No algorithm logic. |

### Kernels by module

| Kernel | Module | Input | Output |
|---|---|---|---|
| `extract_orb` | `features` | Rectified gray image, `OrbParams` | `Features` (SoA keypoints + descriptors) |
| `match_stereo` | `features` | Left and right `Features`, both image pyramids (for the SAD window), `StereoCamera` | `StereoMatches`: right-image x (`uR`) and depth per left keypoint, or "none" |
| `search_by_projection` | `features` | Frame features + grid, projected candidates (pixel, predicted octave, descriptor), search radius | Matches: keypoint index → candidate index |
| `search_by_bow` | `features` | Two `FeatureVector`s + their descriptors | Matches: keypoint index pairs |
| `bow_transform` | `bow` | `Vocabulary`, descriptors | `BowVector` + `FeatureVector` |
| `optimize_pose` | `optim` | `PoseProblem`, `StereoCamera`, `PoseParams` | `PoseResult` (pose, inlier flags) |
| `local_ba` | `optim` | `BAProblem`, `std::stop_token` | `BAResult` (poses, points, outlier flags) |
| `essential_graph_opt` | `optim` | `PoseGraphProblem` (nodes, edges, fixed nodes) | Corrected poses |
| `global_ba` | `optim` | `BAProblem` for the whole map, `std::stop_token` | `BAResult` |
| `triangulate` | `mapping` | Two poses, two keypoints, `StereoCamera` | Optional 3D point |
| `need_new_keyframe` | `tracking` | Tracking counts (tracked / untracked close points), params | `bool` |
| `solve_sim3` | `loop` | Matched 3D–3D points, `RansacParams` (with seed), fixed scale | Optional `Sim3d` + inlier flags |

`features`, `bow` and `optim` kernels never see the `Map`. They take plain arrays.
`tracking`, `mapping` and `loop` build those arrays from the map (read), and turn results back into map changes (apply).

---

## 4. Map data model

### Slot map in simple words

A **slot map** (also called an arena) is one array per object type.

- An ID is two numbers: `{index, generation}`.
- `index` says which slot in the array.
- `generation` counts how many times that slot was reused.
- Deleting an object frees the slot and **bumps its generation**.
- A lookup with an old ID sees a different generation and **fails cleanly** (returns "not found"). It never points to freed or reused memory.

This replaces `shared_ptr` / `weak_ptr` and the original "bad" flag: a stale ID is the new "bad".

### Creation serial

Each `KeyFrame` and `MapPoint` also gets a `std::uint64_t serial`.

- The `Map` assigns it once, at creation, from a counter that only goes up.
- It never changes and is never reused.

Why: freed slots are reused, so the slot ID does not follow creation order. A new keyframe can get a lower index than an old one. But the original ORB-SLAM2 relies on its ever-increasing `mnId`:

- As g2o vertex IDs (g2o = the graph optimizer the original uses). Points get `mnId + maxKFid` so they do not clash with keyframe IDs.
- For per-round markers such as `mnBALocalForKF` and `mnTrackReferenceForFrame`. A marker stores "which keyframe or frame last touched me", so the same object is not added twice in one round.
- For "first keyframe" checks (`mnId == 0`).

Rule:

- The **slot ID** is only for lookup and validity.
- The **serial** is for ordering, per-round markers (store the serial of the keyframe or frame that set the marker) and "first" checks.
- When creation order matters, sort by serial.

### Shape sketch (fields only)

```cpp
struct KeyFrameId { std::uint32_t index; std::uint32_t gen; };
struct MapPointId { std::uint32_t index; std::uint32_t gen; };

struct KeypointRef { KeyFrameId kf; std::uint32_t kp_index; };      // one observation, seen from the point
struct Observation { KeyFrameId kf; MapPointId point; std::uint32_t kp_index; };
struct CovisEdge   { KeyFrameId kf; int weight; };                  // weight = number of shared points

struct KeyFrame {
  std::uint64_t serial;                 // creation order, never reused
  std::uint64_t timestamp_ns;
  Sophus::SE3d T_cw;                    // world → camera
  Features features;                    // SoA keypoints + descriptors (left image)
  std::vector<float> uR, depth;         // stereo, per keypoint (negative = none)
  BowVector bow;
  FeatureVector feat_vec;
  std::vector<MapPointId> points;       // per keypoint; invalid ID = no point
  std::vector<CovisEdge> covis;         // sorted by weight, ties broken by ID
  KeyFrameId parent;                    // spanning tree
  std::vector<KeyFrameId> children;
  std::vector<KeyFrameId> loop_edges;
};

struct MapPoint {
  std::uint64_t serial;                      // creation order, never reused
  Eigen::Vector3d pos_w;
  std::array<std::uint8_t, 32> descriptor;   // representative descriptor
  Eigen::Vector3d normal;                    // mean viewing direction
  float min_dist, max_dist;                  // valid distance range
  std::vector<KeypointRef> observations;
  KeyFrameId ref_kf;
  int n_visible, n_found;
};

struct Map {
  SlotMap<KeyFrame, KeyFrameId> keyframes;
  SlotMap<MapPoint, MapPointId> points;
  std::uint64_t next_serial;            // only goes up
};
```

Observations are stored on both sides (`KeyFrame::points` and `MapPoint::observations`). Keeping both sides in sync is the main invariant of the `Map`. All changes go through a small set of functions (add observation, erase point, fuse points, ...) so the two sides never disagree.

The generic container interface could look like this:

```cpp
template <class T, class Id>
class SlotMap {
 public:
  Id insert(T value);
  bool erase(Id id);                 // bumps the generation
  T* get(Id id);                     // nullptr if the ID is stale
  const T* get(Id id) const;
  // iteration: live slots in index order
};
```

### Why

1. **Determinism.** The original uses `std::set<MapPoint*>` and `std::map<KeyFrame*, ...>`. These iterate in heap-address order, which changes between runs. Slot maps iterate in index order, and slot reuse follows a fixed rule (e.g. a LIFO free list), so single-thread runs give the same order every time.
2. **No reference cycles.** IDs do not own anything. No `shared_ptr` cycles between keyframes and points.
3. **Cheap viewer snapshots.** Walk two arrays, copy positions into flat buffers.
4. **Easy map save/load.** IDs are plain numbers and can be written to disk. Pointers cannot.
5. **Simpler for TSan.** TSan = ThreadSanitizer, finds data races. One lock around one data structure gives TSan fewer, clearer cases than many per-object locks.

### Ownership

| Part | Owner |
|---|---|
| Generic `SlotMap` container + its tests | **[AGENT]** (infrastructure) |
| `Map`, `KeyFrame`, `MapPoint`, all map logic | **[YOU]** |

---

## 5. Read → compute → apply

Every worker that touches the map follows the same pattern:

```
lock shared      → copy out a small problem (plain arrays + the IDs they came from)
unlock
pure kernel      → no lock held; gets a std::stop_token for long work
lock exclusive   → apply(map, result), skipping any ID that went stale meanwhile
unlock
```

The original already does this for local BA: it copies the local map into g2o, optimizes, and copies back under `mMutexMapUpdate`.
Here it is the **rule everywhere**. It replaces the original's per-object mutexes (`mMutexPos`, `mMutexFeatures`, `mMutexConnections`, ...).

### Pose optimization (motion-only BA)

```cpp
struct PoseProblem {
  Sophus::SE3d initial;
  std::span<const Eigen::Vector3d> points_w;
  std::span<const Eigen::Vector3d> obs;    // (uL, v, uR); uR < 0 => mono
  std::span<const float> inv_sigma2;
};

struct PoseResult {
  Sophus::SE3d pose;
  std::vector<std::uint8_t> inlier;
  int n_inliers;
};

PoseResult optimize_pose(const PoseProblem&, const StereoCamera&, const PoseParams&);
```

### Local BA

`optim` does not know about map IDs (see section 6). So there are two layers:

```cpp
// optim: indices only
struct BAObservation { std::uint32_t pose_index, point_index; Eigen::Vector3d meas; float inv_sigma2; };
struct BAProblem {
  std::vector<Sophus::SE3d> poses;
  std::vector<std::uint8_t> pose_fixed;
  std::vector<Eigen::Vector3d> points;
  std::vector<BAObservation> obs;
};
struct BAResult {
  std::vector<Sophus::SE3d> poses;
  std::vector<Eigen::Vector3d> points;
  std::vector<std::uint8_t> obs_outlier;
  bool stopped;                          // stop_token fired
};
BAResult local_ba(const BAProblem&, const StereoCamera&, const BAParams&, std::stop_token);

// mapping: IDs, built from BAResult + the index → ID tables kept during "read"
struct LocalBAResult {
  std::vector<std::pair<KeyFrameId, Sophus::SE3d>> poses;
  std::vector<std::pair<MapPointId, Eigen::Vector3d>> points;
  std::vector<Observation> outliers;     // observations to remove
};
void apply(Map&, const LocalBAResult&);
```

### Ceres and purity

Ceres is imperative: it changes parameter blocks in place.
That is fine. The kernel copies the problem into its own local buffers, runs Ceres on them, and copies the answer into the result. Copy in, solve, copy out: that is the pure boundary. Nothing outside the kernel sees the mutation.

---

## 6. Module dependencies

Dependencies go one way. There are no cycles.

```
                         core
     ┌──────────┬─────────┼──────────┬───────────┐
     ▼          ▼         ▼          ▼           ▼
  features    optim       io      (MapSnapshot)  viewer (optional)
     │          │                                reads MapSnapshot only
     ▼          │
    bow         │
     │          │
     ▼          │
    map         │
     │          │
  ┌──┼──────────┼───┐
  ▼  ▼          ▼   ▼
tracking    mapping    loop      (each calls features, bow, optim kernels)
  └──────────┬─────────┘
             ▼
      apps/stereo_euroc          (+ io, + viewer when enabled)
```

- `optim` depends **only on `core`** (camera model + problem structs). It does **not** depend on `map`.
  - Why: the optimizers can be unit-tested on synthetic problems (known pose, added noise, outliers) without building a map.
  - Why: benchmarks can create problems of any size directly ("local BA problem size vs time").
- `map` uses `features` and `bow` because keyframes store descriptors and BoW vectors.
- Map save/load (`io/map_file.hpp`) is its own target, `map_io`, because it needs `map`; `io` itself does not.
- `MapSnapshot` is a plain struct in `core`. The `map` module fills it; the viewer only reads it. So the viewer never depends on `map`, and SLAM builds with the viewer off.

---

## 7. Threads and concurrency

### Locking

- **One `std::shared_mutex` on the `Map`.**
  - Readers (shared lock): Tracking extracting the local map, the viewer snapshot publisher.
  - Writers (exclusive lock): every `apply(...)` call.
- A small wrapper can make it hard to forget the lock:

```cpp
class SharedMap {
 public:
  template <class F> auto read(F&& f) const;   // shared lock, calls f(const Map&)
  template <class F> auto write(F&& f);        // exclusive lock, calls f(Map&)
 private:
  mutable std::shared_mutex mutex_;
  Map map_;
};
```

### Threads and cancellation

- Workers run on `std::jthread` and stop through `std::stop_token`.
- The original "abort BA" flag becomes a `std::stop_token` passed into `local_ba`. Tracking requests a stop when it has a new keyframe. The same token is the backlog signal (`CheckNewKeyFrames`): once it fires, fusion, BA and keyframe culling of the keyframe in progress are skipped. A stopped BA still applies its partial result. Shutdown drops the queued keyframes.
- Keyframe queue: Tracking → LocalMapping → LoopClosing.
- `AcceptKeyFrames` flag: Tracking asks LocalMapping before inserting a keyframe. A busy mapper takes a keyframe only for a strong reason (inliers below 0.25 of the reference, the close-point condition, or max frames since the last keyframe) and only while fewer than 3 wait.
- Tracking's own map writes are small (visibility counters, the new keyframe). They are batched into one `apply` per frame.

### Viewer snapshots

After each `apply`, the writer builds a plain snapshot and publishes it through `SnapshotBuffer<T>` (`core/snapshot_buffer.hpp`). It is a mutex plus a `std::shared_ptr<const T>` swap with a version counter. `publish(T)` stores a new snapshot and returns its version. `latest()` returns the current `shared_ptr<const T>`. The viewer holds no lock while drawing and keeps its snapshot alive through the `shared_ptr`. `std::atomic<std::shared_ptr>` is not used (libc++ 18 lacks it).

```cpp
struct MapSnapshot {                                    // core/snapshot.hpp
  std::uint64_t version;                                // set by publish
  std::vector<std::array<float, 12>> keyFramePoses;     // 3x4 T_wc per keyframe, row-major
  std::vector<float> points;                            // xyz per map point
  std::vector<std::uint8_t> pointFlags;                 // one flag mask per map point
  std::vector<std::array<std::uint32_t, 2>> covisEdges; // indices into keyFramePoses
  std::vector<float> covisWeights;                      // shared points per covisEdges entry
  std::vector<std::array<std::uint32_t, 2>> treeEdges;  // spanning-tree edges (parent, child), same indexing
  std::array<float, 12> currentPose;
};
```

Edges use snapshot-local indices (position in `keyFramePoses`), not slot IDs, because slots are reused. A `FrameSnapshot` (timestamp, gray image with width/height/stride, keypoints, `uRight`, stats) goes through its own buffer. `makeMapSnapshot` (`map/map_snapshot.hpp`) fills `MapSnapshot` under the shared lock; the app publishes it after a tracked frame that changed the map.

The viewer never touches live map objects.

### Viewer thread and playback gate

With `--show` the window (GLFW, GL) lives on the main thread and the frame loop runs on a `std::jthread`. The worker waits on a `PlaybackGate` (`core/playback_gate.hpp`: run/pause/step/speed over a `condition_variable_any` and a `stop_token`) between frames; the UI only calls the gate. Per-frame data crosses as immutable values: `SnapshotBuffer<ViewerFrame>` for the latest frame, `EventQueue<EstimatedPose>` for poses that must not be dropped. GL textures are filled on the main thread only. The gate lives in the app loop, never inside SLAM code.

### Single-thread deterministic mode

Kept as an option from day one. Same code, same kernels: the workers' step functions are called inline after each frame instead of on their own threads. With fixed RANSAC seeds, the same input gives the same output.

### Data flow

```
EuRoC loader (io)
   │  stereo pair + timestamp (ns)
   ▼
Rectify (cv::remap)
   ▼
Build Frame: extract_orb (left, right) → match_stereo
   ▼
Tracking
   predict pose (constant velocity)
   → search_by_projection → optimize_pose
   → track local map (read) → search_by_projection → optimize_pose
   → need_new_keyframe
   │
   ▼  keyframe queue
LocalMapping:  insert KF → cull points → triangulate → fuse → local_ba → cull KFs
   │
   ▼  keyframe queue
LoopClosing:   detect (BoW) → solve_sim3 → correct loop → essential_graph_opt
   │
   ▼
GlobalBA thread: global_ba → merge into map (apply)
```

---

## 8. Why not pure functional, why not classic OOP

**Why not pure functional programming (FP)?**

- FP and data-oriented design pull in opposite directions. FP prefers immutable copies. Data-oriented code changes contiguous arrays in place.
- An immutable (persistent) map structure scatters data across memory and would add a dependency outside the approved list (ROADMAP section 3).
- Local BA moves many map points every keyframe. Rebuilding immutable structures for that is wasteful.
- So: pure functions for algorithms, mutable arrays for state.

**Why not classic OOP, as in the original?**

- The original is a graph of raw pointers between `KeyFrame`s and `MapPoint`s, with a mutex inside each object.
- Lock order and object lifetime are hard to reason about.
- Containers ordered by pointer address make runs non-deterministic.

---

## 9. Risks and open questions

| Risk / question | Impact | Plan |
|---|---|---|
| One map lock may stall Tracking while a large `apply` runs (loop correction). | Tracking misses its frame budget. | **To measure** with Tracy. Split locks only if the measurement shows a real stall. |
| Global BA merge is the hardest delta. Keyframes created while GBA runs are not in the GBA result. | Wrong poses after merge if done naively. | Propagate the correction to new keyframes through the spanning tree (child pose relative to corrected parent), and correct new points through their reference keyframe. Design this carefully before Phase 9. |
| Every map access must handle stale IDs. | Same burden as the old "bad" flag. A missed check means using a wrong object. | `get` returns `nullptr` for stale IDs. Tests for delete-then-lookup. |
| Partial results after a stop. | `local_ba` stopped early returns a partial result. | **Decided:** local mapping applies it, as the original does (it skips round 2 and still writes back the poses, points and outliers it has). The solver ends with `SOLVER_TERMINATE_SUCCESSFULLY` so Ceres keeps the iterate. Global BA still discards a stopped result (the original does too). |
| Premature SoA for map objects. | Harder code with no proven gain. | Keep AoS in the slot maps. Measure with Google Benchmark first. |
| Determinism with threads. | Thread interleaving changes the order of applies. | Determinism is promised only in single-thread mode. Multi-thread results: median of 5 runs. |
| Mixing up the slot ID and the serial. | Wrong order or wrong markers after slot reuse. Bugs show up only after deletions. | Distinct strong types for IDs and serials. No implicit conversion between them. |

---

## 10. Impact on the roadmap

**Status: approved by the user. `ROADMAP.md` has been updated.**

The old Phase 6 plan (`shared_ptr` ownership, `weak_ptr` observations, a "bad" flag) is gone. `ROADMAP.md` now has:

- **Phase 6, Memory model:** slot-map arenas + generational IDs, stale IDs instead of the "bad" flag, ID-order iteration, read → compute → apply (sections 4 and 5).
- **Phase 6, creation serial:** a sub-bullet for the `serial` field, used for ordering and markers; the slot ID is for lookup only (section 4).
- **Phase 6, [AGENT] task:** generic `SlotMap<T>` container + gtests (also in section 9 of the roadmap).
- **Phase 7, locking:** one `std::shared_mutex` on the `Map`, no per-object mutexes. The abort-BA signal is the `std::stop_token` passed into local BA (section 7).
- **Risks table:** new rows for the single map lock, the Global BA merge, two-way observation sync, and stale IDs (section 9).

Still open:

- Phase 10 wording: `MapSnapshot` in `core`, double-buffered (section 7). The roadmap's Phase 10 design rules do not say this yet.

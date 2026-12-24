/// @file
/// `Map` (keyframes and map points) and `SharedMap` (the map behind a shared mutex).
#pragma once

#include "core/profiling.hpp"
#include "core/slot_map.hpp"
#include "map/keyframe.hpp"
#include "map/keyframe_database.hpp"
#include "map/map_point.hpp"

#include <Eigen/Core>
#include <cstddef>
#include <cstdint>
#include <expected>
#include <map>
#include <mutex>
#include <optional>
#include <shared_mutex>
#include <span>
#include <string>
#include <utility>
#include <vector>

namespace orb {

struct MapExtract;

/// The map: keyframes and map points in two slot-map arenas, linked by generational IDs (docs/architecture.md,
/// section 4). Observations are stored on both sides (`KeyFrame::points` and `MapPoint::observations`); every change
/// goes through the functions below, which keep the two sides in step. Lookups with a stale ID return nullptr.
///
/// Not thread safe on its own: share it through `SharedMap` (one shared mutex). Iteration is in slot order, so a
/// single-thread run is deterministic. Each object gets a creation serial from one counter that only goes up (it
/// survives `clear`); use it for ordering and markers, the ID only for lookup.
///
/// Locking: the const functions are the read side, the non-const ones the write side. Reach the map through
/// `SharedMap::read` / `SharedMap::write` from any thread that does not own it exclusively. Pointers returned by
/// `keyFrame` / `mapPoint` are valid only while that lock is held and no write happens.
class Map final {
 public:
  /// Covisibility edges need at least this many shared points (if a keyframe has none that strong, it keeps one edge
  /// to its strongest neighbor).
  static constexpr int kMinCovisibilityWeight = 15;

  // ---- Read (shared lock) ----

  /// All keyframes (iterate in slot order with `SlotMap::forEach`).
  [[nodiscard]] const SlotMap<KeyFrame>& keyFrames() const { return keyFrameArena; }
  /// All map points (iterate in slot order with `SlotMap::forEach`).
  [[nodiscard]] const SlotMap<MapPoint>& mapPoints() const { return mapPointArena; }
  /// The keyframe of `handle`, or nullptr if the ID is stale or invalid.
  [[nodiscard]] const KeyFrame* keyFrame(KeyFrameId handle) const { return keyFrameArena.get(handle); }
  /// The map point of `handle`, or nullptr if the ID is stale or invalid.
  [[nodiscard]] const MapPoint* mapPoint(MapPointId handle) const { return mapPointArena.get(handle); }

  /// Inverted index word -> keyframes over the keyframes that have a bag of words (`setKeyFrameBow`).
  [[nodiscard]] const KeyFrameDatabase& keyFrameDatabase() const { return keyFrameIndex; }

  /// Where a keyframe that was erased with `eraseKeyFrame` was, relative to the keyframe that took its place.
  struct ErasedKeyFrame final {
    KeyFrameId parent;  ///< The best covisible neighbor at the time (may have been erased since).
    Sophus::SE3d tcp;   ///< `tcw(erased) * tcw(parent)^-1` at the time of the erase.
  };

  /// A pose given relative to a reference keyframe that may be gone: `trelative * tcw(alive)` is the pose in the world.
  struct ResolvedReference final {
    KeyFrameId alive;
    Sophus::SE3d trelative;  ///< Reference keyframe relative to `alive` (identity if the reference is alive).
  };

  /// Follows the records of erased keyframes (the original's `mTcp` chain through the spanning-tree parents) from
  /// `reference` to a keyframe that is alive. Nullopt if the chain ends in a keyframe that was erased without a
  /// neighbor, or the ID was never in this map.
  [[nodiscard]] std::optional<ResolvedReference> resolveReference(KeyFrameId reference) const;

  /// Root of the spanning tree over the keyframes: the first keyframe added (see `KeyFrame::parent` / `children`). A
  /// keyframe's parent is its strongest covisible neighbor at its first `updateCovisibility`; when a keyframe is erased
  /// its children move to the covisible keyframe that they share the most points with (the original's rule), so the
  /// tree stays connected. Invalid if the map has no keyframe (or the root was erased without children).
  [[nodiscard]] KeyFrameId spanningTreeRoot() const { return treeRoot; }

  /// Goes up on every change of the map (for snapshot publishers: "did anything change?").
  [[nodiscard]] std::uint64_t revision() const { return mapRevision; }

  /// Up to `count` neighbors of `handle` in the covisibility graph, strongest first (ties: older serial first). Empty
  /// for a stale ID.
  [[nodiscard]] std::vector<KeyFrameId> bestCovisibleKeyFrames(KeyFrameId handle, std::size_t count) const;

  /// The point's observation count as the original ORB-SLAM2 keeps it (`MapPoint::Observations()`): an observation by a
  /// keypoint with a stereo match counts `stereoWeight` times (2 in the original), any other once. 0 for a stale ID.
  /// @param point Point to count.
  /// @param stereoWeight Weight of a stereo observation.
  [[nodiscard]] int weightedObservations(MapPointId point, int stereoWeight = 2) const;

  /// Detached copy of `keyFrames` (stale IDs skipped) and every map point they observe, for computing without a lock
  /// (read -> compute -> apply). The copy is a `Map` of its own with its own IDs (translate with the tables of
  /// `MapExtract`). Serials, poses, covisibility weights and the spanning tree links are kept; whatever points outside
  /// the copied keyframes (covisibility edges, observations, parents) is dropped. A search over the copy therefore
  /// sees the same keyframes and points as one over the map only if `keyFrames` holds everything it touches: choose
  /// the set from what the algorithm visits. The bag of words is not copied, the descriptors are shared (immutable).
  /// @param keyFrames Keyframes to copy.
  [[nodiscard]] MapExtract extract(std::span<const KeyFrameId> keyFrames) const;

  /// Debug check of the map invariants: observations agree on both sides, every ID in the map is live, every point has
  /// at least one observation and its reference keyframe among them, at most one observation per keyframe and point,
  /// serials are unique, covisibility edges are mirrored with the same weight, spanning tree parents and children agree
  /// and have no cycle. Returns one message per violation
  /// (empty = consistent). Cost: linear in the number of observations and edges.
  [[nodiscard]] std::vector<std::string> invariantViolations() const;

  /// Rebuilds a map from saved objects (`io/map_file.hpp`) as they are: serials, covisibility, spanning tree and
  /// derived data are taken over, not recomputed. The records of erased keyframes are not part of it.
  /// @param keyFrames Keyframes; every ID inside the objects must be `{position in its vector, generation 0}`.
  /// @param points Map points, same rule.
  /// @param root Spanning tree root (invalid = none).
  /// @return The map, or the first broken invariant.
  [[nodiscard]] static std::expected<Map, std::string> restore(std::vector<KeyFrame> keyFrames,
                                                               std::vector<MapPoint> points, KeyFrameId root);

  // ---- Write (exclusive lock) ----

  /// Stores a keyframe: assigns its serial, sets one invalid point ID per keypoint and clears its covisibility.
  KeyFrameId addKeyFrame(KeyFrame keyFrame);

  /// Creates a point at `positionW` with its first observation (keypoint `keypoint` of `keyFrame`, which becomes the
  /// reference keyframe) and computes its descriptor, normal and distance range. Returns an invalid ID (and changes
  /// nothing) if the keyframe is stale, the keypoint does not exist, or the keypoint already observes a point.
  /// @param positionW Point position, world frame.
  /// @param keyFrame Creating keyframe (becomes `MapPoint::referenceKeyFrame`).
  /// @param keypoint Index into `KeyFrame::keypoints`.
  MapPointId addMapPoint(const Eigen::Vector3d& positionW, KeyFrameId keyFrame, std::uint32_t keypoint);

  /// Links point and keypoint on both sides. Returns false (and changes nothing) if an ID is stale, the keypoint does
  /// not exist or already observes a point, or the keyframe already observes this point. The derived point data is not
  /// updated: call `updateMapPoint` after the last observation of a batch.
  /// @param point Point to link.
  /// @param keyFrame Observing keyframe.
  /// @param keypoint Index into `KeyFrame::keypoints`.
  bool addObservation(MapPointId point, KeyFrameId keyFrame, std::uint32_t keypoint);

  /// Unlinks point and keyframe on both sides. A point left without observations is erased; otherwise its derived
  /// data is updated, and if it lost its reference keyframe the oldest remaining observer takes over. Returns false if
  /// there was no such observation.
  bool eraseObservation(MapPointId point, KeyFrameId keyFrame);

  /// Erases the point and its observations in all keyframes. Returns false for a stale ID.
  bool eraseMapPoint(MapPointId point);

  /// Recomputes the representative descriptor, the normal and the distance range of a point from its observations.
  /// Returns false for a stale ID.
  bool updateMapPoint(MapPointId point);

  /// Recomputes the covisibility edges of `handle` from the points it observes (weight = shared points) and mirrors
  /// them in the neighbors (edges to `handle` that disappeared are removed there too). Returns false for a stale ID.
  /// Only edges with at least `kMinCovisibilityWeight` shared points are kept, except the strongest one if none
  /// reaches it. Call it after the keyframe's observations changed; other keyframes' edges toward it are not
  /// recomputed from their side.
  bool updateCovisibility(KeyFrameId handle);

  /// Sets the pose of a keyframe (world -> camera), e.g. from bundle adjustment. Returns false for a stale ID. Derived
  /// data (map point normals, covisibility) is not updated.
  bool setKeyFramePose(KeyFrameId handle, const Sophus::SE3d& tcw);

  /// Stores the bag of words of a keyframe and (re)indexes it in the keyframe database; `eraseKeyFrame` and `clear`
  /// remove it again. Returns false for a stale ID. Does not change `revision()` (nothing a snapshot shows).
  bool setKeyFrameBow(KeyFrameId handle, BowVector bow, FeatureVector features);

  /// Sets the position of a map point. Returns false for a stale ID. Call `updateMapPoint` afterwards to refresh the
  /// normal and the distance range.
  bool setMapPointPosition(MapPointId point, const Eigen::Vector3d& positionW);

  /// Adds to the visible / found counters of a point (see `MapPoint::visible`). Returns false for a stale ID.
  bool addPointSearchCounts(MapPointId point, int visible, int found);

  /// Erases a keyframe: unlinks all its observations (points left without observations are erased, the reference
  /// keyframe of the others is handed over), removes its covisibility edges, then recomputes the covisibility of its
  /// former neighbors (so none is left without an edge). Returns false for a stale ID. The caller decides which
  /// keyframes may go (e.g. never the first one).
  bool eraseKeyFrame(KeyFrameId handle);

  /// Erases every keyframe and map point (all IDs become stale; the erase records are dropped too). The serial counter
  /// keeps counting.
  void clear();

 private:
  /// Mutable lookup for the write functions (nullptr for a stale ID).
  KeyFrame* mutableKeyFrame(KeyFrameId handle) { return keyFrameArena.get(handle); }
  MapPoint* mutableMapPoint(MapPointId handle) { return mapPointArena.get(handle); }
  /// Makes `child` hang from `parent` in the spanning tree (both live; `child` must have no parent yet).
  void attachToTree(KeyFrameId child, KeyFrameId parent);
  /// Takes `handle` out of the spanning tree before it is erased and gives its children new parents.
  void detachFromTree(KeyFrameId handle);
  /// Appends one message per spanning tree violation (used by `invariantViolations`).
  void checkSpanningTree(std::vector<std::string>& out) const;
  /// Sorts edges by weight (descending), then serial (ascending).
  static void sortEdges(std::vector<CovisibilityEdge>& edges);
  /// The (orphan, candidate parent) pair with the most shared points; weight 0 if no orphan touches a candidate.
  struct OrphanLink final {
    int weight = 0;
    std::size_t orphan = 0;  ///< Index into the orphans.
    KeyFrameId parent;
  };
  [[nodiscard]] OrphanLink strongestOrphanLink(std::span<const KeyFrameId> orphans,
                                               std::span<const KeyFrameId> candidates) const;
  /// Removes the oldest of `orphans` from it, makes it the new spanning tree root and returns it (invalid if none).
  KeyFrameId promoteOldestOrphan(std::vector<KeyFrameId>& orphans);
  /// Shared map point count per other keyframe for the points of `keyFrame` (ordered by ID: no dependence on hashing).
  [[nodiscard]] std::map<KeyFrameId, int> sharedPointCounts(KeyFrameId handle, const KeyFrame& keyFrame) const;
  /// Replaces the edges of `handle` by `edges` and mirrors them into the neighbors (old edges are dropped first).
  void mirrorCovisibility(KeyFrameId handle, std::vector<CovisibilityEdge> edges);
  /// Appends one message per violation found in one keyframe / one map point (used by `invariantViolations`).
  void checkKeyFrame(KeyFrameId handle, const KeyFrame& keyFrame, std::vector<std::string>& out) const;
  void checkMapPoint(MapPointId handle, const MapPoint& point, std::vector<std::string>& out) const;

  SlotMap<KeyFrame> keyFrameArena;
  SlotMap<MapPoint> mapPointArena;
  KeyFrameDatabase keyFrameIndex;
  KeyFrameId treeRoot;
  std::map<KeyFrameId, ErasedKeyFrame> erasedKeyFrames;  ///< Kept for `resolveReference`; `clear` empties it.
  std::uint64_t nextSerial = 1;                          ///< Shared by keyframes and points; only goes up.
  std::uint64_t mapRevision = 0;
};

/// A part of a map copied by `Map::extract`. `map` has fresh IDs (slot index = position in the tables); the tables
/// give the original ID of each copied object and back. Translating an ID the extract does not hold gives an invalid
/// ID.
struct MapExtract final {
  Map map;
  std::vector<KeyFrameId> keyFrameOrigins;  ///< Original ID of each copied keyframe, by slot index.
  std::vector<MapPointId> pointOrigins;     ///< Original ID of each copied map point, by slot index.

  [[nodiscard]] KeyFrameId original(KeyFrameId copied) const;
  [[nodiscard]] MapPointId original(MapPointId copied) const;
  [[nodiscard]] KeyFrameId copyOf(KeyFrameId original) const;
  [[nodiscard]] MapPointId copyOf(MapPointId original) const;
};

/// The map behind one `std::shared_mutex` (docs/architecture.md, section 7). Readers get a const map under a shared
/// lock, writers the map under an exclusive lock; the callable's result is returned by value, so no reference into the
/// map can leave the lock.
///
/// Follow read -> compute -> apply: copy what is needed out under `read`, compute without a lock, then change the map
/// in one `write`. Do not call `read` or `write` from inside the callable (the mutex is not recursive).
class SharedMap final {
 public:
  /// Calls `func(const Map&)` under a shared lock and returns its result.
  /// @tparam F Callable taking `const Map&`; its result must not refer into the map (pointers, spans, references).
  template <class F>
  auto read(const F& func) const {
    const std::shared_lock lock = [this] {
      ORB_ZONE("map lock wait (read)");
      return std::shared_lock(mutex);
    }();
    return func(std::as_const(map));
  }

  /// Calls `func(Map&)` under an exclusive lock and returns its result.
  /// @tparam F Callable taking `Map&`; its result must not refer into the map.
  template <class F>
  auto write(const F& func) {
    const std::unique_lock lock = [this] {
      ORB_ZONE("map lock wait (write)");
      return std::unique_lock(mutex);
    }();
    return func(map);
  }

 private:
  mutable std::shared_mutex mutex;
  Map map;
};

}  // namespace orb

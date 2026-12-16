#pragma once

#include "core/slot_map.hpp"
#include "map/keyframe.hpp"
#include "map/map_point.hpp"

#include <Eigen/Core>
#include <cstddef>
#include <cstdint>
#include <mutex>
#include <shared_mutex>
#include <string>
#include <utility>
#include <vector>

namespace orb {

/// The map: keyframes and map points in two slot-map arenas, linked by generational IDs (docs/architecture.md,
/// section 4). Observations are stored on both sides (`KeyFrame::points` and `MapPoint::observations`); every change
/// goes through the functions below, which keep the two sides in step. Lookups with a stale ID return nullptr.
///
/// Not thread safe on its own: share it through `SharedMap` (one shared mutex). Iteration is in slot order, so a
/// single-thread run is deterministic. Each object gets a creation serial from one counter that only goes up (it
/// survives `clear`); use it for ordering and markers, the ID only for lookup.
class Map final {
 public:
  /// Covisibility edges need at least this many shared points (if a keyframe has none that strong, it keeps one edge
  /// to its strongest neighbor).
  static constexpr int kMinCovisibilityWeight = 15;

  // ---- Read ----

  [[nodiscard]] const SlotMap<KeyFrame>& keyFrames() const { return keyFrameArena; }
  [[nodiscard]] const SlotMap<MapPoint>& mapPoints() const { return mapPointArena; }
  [[nodiscard]] const KeyFrame* keyFrame(KeyFrameId handle) const { return keyFrameArena.get(handle); }
  [[nodiscard]] const MapPoint* mapPoint(MapPointId handle) const { return mapPointArena.get(handle); }

  /// Goes up on every change of the map (for snapshot publishers: "did anything change?").
  [[nodiscard]] std::uint64_t revision() const { return mapRevision; }

  /// Up to `count` neighbors of `handle` in the covisibility graph, strongest first. Empty for a stale ID.
  [[nodiscard]] std::vector<KeyFrameId> bestCovisibleKeyFrames(KeyFrameId handle, std::size_t count) const;

  /// Debug check of the map invariants: observations agree on both sides, every ID in the map is live, every point has
  /// at least one observation and its reference keyframe among them, at most one observation per keyframe and point,
  /// serials are unique, covisibility edges are mirrored with the same weight. Returns one message per violation
  /// (empty = consistent). Cost: linear in the number of observations and edges.
  [[nodiscard]] std::vector<std::string> invariantViolations() const;

  // ---- Write ----

  /// Stores a keyframe: assigns its serial, sets one invalid point ID per keypoint and clears its covisibility.
  KeyFrameId addKeyFrame(KeyFrame keyFrame);

  /// Creates a point at `positionW` with its first observation (keypoint `keypoint` of `keyFrame`, which becomes the
  /// reference keyframe) and computes its descriptor, normal and distance range. Returns an invalid ID (and changes
  /// nothing) if the keyframe is stale, the keypoint does not exist, or the keypoint already observes a point.
  MapPointId addMapPoint(const Eigen::Vector3d& positionW, KeyFrameId keyFrame, std::uint32_t keypoint);

  /// Links point and keypoint on both sides. Returns false (and changes nothing) if an ID is stale, the keypoint does
  /// not exist or already observes a point, or the keyframe already observes this point. The derived point data is not
  /// updated: call `updateMapPoint` after the last observation of a batch.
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
  bool updateCovisibility(KeyFrameId handle);

  /// Erases every keyframe and map point (all IDs become stale). The serial counter keeps counting.
  void clear();

 private:
  KeyFrame* mutableKeyFrame(KeyFrameId handle) { return keyFrameArena.get(handle); }
  MapPoint* mutableMapPoint(MapPointId handle) { return mapPointArena.get(handle); }
  /// Sorts edges by weight (descending), then serial (ascending).
  static void sortEdges(std::vector<CovisibilityEdge>& edges);

  SlotMap<KeyFrame> keyFrameArena;
  SlotMap<MapPoint> mapPointArena;
  std::uint64_t nextSerial = 1;  ///< Shared by keyframes and points; only goes up.
  std::uint64_t mapRevision = 0;
};

/// The map behind one `std::shared_mutex` (docs/architecture.md, section 7). Readers get a const map under a shared
/// lock, writers the map under an exclusive lock; the callable's result is returned by value, so no reference into the
/// map can leave the lock.
class SharedMap final {
 public:
  template <class F>
  auto read(const F& func) const {
    const std::shared_lock lock(mutex);
    return func(std::as_const(map));
  }

  template <class F>
  auto write(const F& func) {
    const std::unique_lock lock(mutex);
    return func(map);
  }

 private:
  mutable std::shared_mutex mutex;
  Map map;
};

}  // namespace orb

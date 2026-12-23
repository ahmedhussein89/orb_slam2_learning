/// @file
/// Map culling for local mapping: removal of poor recent map points and of redundant keyframes. Both follow read ->
/// compute -> apply (docs/architecture.md, section 4): the `find*` functions only read a const `Map` (hold the shared
/// lock) and return IDs; the `cull*` functions change the map (hold the exclusive lock), skip stale IDs, and keep the
/// map invariants and the covisibility graph consistent.
#pragma once

#include "map/map.hpp"

#include <span>
#include <vector>

namespace orb {

inline constexpr double kDefaultMinFoundRatio = 0.25;
inline constexpr double kDefaultRedundantRatio = 0.9;

/// Rules for the recent map points. Defaults are the stereo behavior of the original.
struct MapPointCullingParams final {
  /// A point is culled if `found / visible` is below this.
  double minFoundRatio = kDefaultMinFoundRatio;
  /// A point is only checked while fewer than this many keyframes were created after it (up to and including the
  /// current one). Points that survive this long are kept for good.
  int checkedKeyFrames = 3;
  /// The observation-count rule applies from this many keyframes after creation on.
  int minAgeForObservationCheck = 2;
  /// A point is culled by the observation rule if its weighted observation count is at most this. Mono: 2, stereo: 3.
  int maxWeightedObservations = 3;
  /// Weight of an observation with a stereo match (the original counts it twice, so one stereo observation weighs as
  /// much as two mono ones). Observations without a stereo match weigh 1.
  int stereoObservationWeight = 2;
};

/// Rules for keyframe culling.
struct KeyFrameCullingParams final {
  /// A keyframe is redundant if more than this fraction of its checked points is redundant.
  double redundantRatio = kDefaultRedundantRatio;
  /// A point is redundant in a keyframe if at least this many other keyframes observe it.
  int minOtherObservers = 3;
  /// An other keyframe only counts if its keypoint level is at most (level in the culled keyframe) + this. 0 = same or
  /// finer level only; the original allows one level coarser.
  int scaleLevelSlack = 1;
};

/// Read side of the recent-point culling: the points created within the last `checkedKeyFrames` keyframes before
/// `current` that fail a rule: (1) `found / visible < minFoundRatio`, or (2) at least `minAgeForObservationCheck`
/// keyframes old and a weighted observation count of `maxWeightedObservations` or less. Age = number of keyframes with
/// a creation serial above the point's and not above `current`'s. Points created after `current` (its own new points)
/// have age 0. The result is in slot order, so it is deterministic. Empty for a stale `current`.
/// @param map Map to read (shared lock).
/// @param current The keyframe being processed by local mapping.
/// @param params Culling rules.
[[nodiscard]] std::vector<MapPointId> findCullableMapPoints(const Map& map, KeyFrameId current,
                                                            const MapPointCullingParams& params = {});

/// A recent map point and what the culling rules need to know about it (`collectPointCullingCandidates`).
struct PointCullingCandidate final {
  MapPointId point;
  int age = 0;  ///< Keyframes created after the point, up to and including the current one.
  int visible = 1;
  int found = 1;
  int weightedObservations = 0;
};

/// Read side of `findCullableMapPoints`: the points that are still young enough to be checked, with their counters.
/// Empty for a stale `current`. Hold the shared lock; the result is plain data.
[[nodiscard]] std::vector<PointCullingCandidate> collectPointCullingCandidates(
    const Map& map, KeyFrameId current, const MapPointCullingParams& params = {});

/// Compute side of `findCullableMapPoints` (pure, no map, no lock): the candidates that fail a rule, in input order.
[[nodiscard]] std::vector<MapPointId> selectCullableMapPoints(std::span<const PointCullingCandidate> candidates,
                                                              const MapPointCullingParams& params = {});

/// Apply side (exclusive lock): erases the points (stale IDs are skipped) and recomputes the covisibility of the
/// keyframes that observed them. Returns the number of points erased.
/// @param map Map to change.
/// @param points IDs from `findCullableMapPoints`.
int cullMapPoints(Map& map, std::span<const MapPointId> points);

/// True if keyframe `keyFrame` carries no information the others do not already have: more than `redundantRatio` of
/// its map points are observed by `minOtherObservers` other keyframes at a comparable scale level. Stereo: only the
/// close points count (depth known and not above the keyframe's `thDepth`, 35 m by convention). The oldest keyframe of
/// the map (lowest serial, the origin) is never redundant, nor is a stale ID or a keyframe without such points.
/// @param map Map to read (shared lock).
/// @param keyFrame Keyframe to test.
/// @param params Culling rules.
[[nodiscard]] bool isKeyFrameRedundant(const Map& map, KeyFrameId keyFrame, const KeyFrameCullingParams& params = {});

/// Read side of the keyframe culling: the covisibility neighbors of `current` (not `current` itself) that
/// `isKeyFrameRedundant` accepts, in covisibility order (strongest first). Neighbors created after `current` (higher
/// serial: they wait in the local mapping queue) are never candidates, so a queued keyframe cannot disappear before it
/// is processed. Culling one keyframe can make another one necessary, so `cullKeyFrames` tests again before each erase.
/// Empty for a stale `current`.
/// @param map Map to read (shared lock).
/// @param current The keyframe being processed by local mapping.
/// @param params Culling rules.
[[nodiscard]] std::vector<KeyFrameId> findRedundantKeyFrames(const Map& map, KeyFrameId current,
                                                             const KeyFrameCullingParams& params = {});

/// The keyframes `findRedundantKeyFrames` looks at, for `Map::extract` (compute without a lock): `current`, its
/// covisibility neighbors, every keyframe that observes a point of those neighbors, and the oldest keyframe of the map
/// (which is never redundant). Empty for a stale `current`. Hold the shared lock.
[[nodiscard]] std::vector<KeyFrameId> keyFrameCullingNeighborhood(const Map& map, KeyFrameId current);

/// Apply side (exclusive lock): erases each candidate that is still redundant at the time (`Map::eraseKeyFrame`: the
/// covisibility is updated, points left without observers go). Stale IDs are skipped. Returns the number of keyframes
/// erased.
/// @param map Map to change.
/// @param candidates IDs from `findRedundantKeyFrames`.
/// @param params Culling rules (the same as for the find call).
int cullKeyFrames(Map& map, std::span<const KeyFrameId> candidates, const KeyFrameCullingParams& params = {});

}  // namespace orb

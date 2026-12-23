/// @file
/// Fusion of duplicate map points between a keyframe and its covisible neighbors (the original's `SearchInNeighbors`),
/// read -> compute -> apply: `searchInNeighbors` only reads the map, `applyFusion` writes the result.
#pragma once

#include "features/keypoint_grid.hpp"
#include "map/map.hpp"

#include <cstddef>
#include <cstdint>
#include <vector>

namespace orb {

inline constexpr std::size_t kDefaultNumFirstNeighbors = 10;
inline constexpr std::size_t kDefaultNumSecondNeighbors = 5;
inline constexpr float kDefaultFusionRadius = 3.0F;
inline constexpr int kDefaultFusionDescriptorDistance = 50;  // `TH_LOW`
inline constexpr float kDefaultFusionMinViewCos = 0.5F;
inline constexpr double kDefaultFusionChi2Mono = 5.991;    // 2 dof, 95 %
inline constexpr double kDefaultFusionChi2Stereo = 7.815;  // 3 dof, 95 %

/// Settings of `searchInNeighbors`. Defaults are the original ORB-SLAM2 values (stereo).
struct FusionParams final {
  std::size_t numFirstNeighbors = kDefaultNumFirstNeighbors;    ///< Best covisible keyframes of the current one.
  std::size_t numSecondNeighbors = kDefaultNumSecondNeighbors;  ///< Best covisible keyframes of each first-level one.
  float radius = kDefaultFusionRadius;  ///< Search radius [px] at level 0 (scaled by the level).
  int maxDescriptorDistance = kDefaultFusionDescriptorDistance;  ///< Hamming distance limit.
  float minViewCos = kDefaultFusionMinViewCos;   ///< A point seen from a larger angle than acos(this) is skipped.
  double chi2Mono = kDefaultFusionChi2Mono;      ///< Reprojection test of a mono keypoint.
  double chi2Stereo = kDefaultFusionChi2Stereo;  ///< Reprojection test of a stereo keypoint.
  /// Apply the reprojection chi-square test to a match. Off for the loop closing fusion (the original's Sim3 `Fuse`
  /// accepts the best descriptor inside the radius).
  bool checkReprojection = true;
  /// A merge produced by `fuseIntoKeyFrame` keeps the candidate point (`FusionMerge::first`) instead of the one with
  /// more observations. Loop closing: the loop point always survives.
  bool keepCandidate = false;
  /// Image area in level-0 pixels. Keyframes do not store the image size: if empty (default), [0, 2 cx] x [0, 2 cy] of
  /// the keyframe's camera is used.
  ImageBounds imageBounds;
};

/// "These two points are the same": the point with more observations survives (ties: the older one).
struct FusionMerge final {
  MapPointId first;
  MapPointId second;
  bool keepFirst = false;  ///< `first` survives whatever the observation counts are.
};

/// "This point is also seen by this keypoint" (the keypoint observed no point so far).
struct FusionLink final {
  MapPointId point;
  KeyFrameId keyFrame;
  std::uint32_t keypoint = 0;
};

/// Result of `searchInNeighbors`: plain data, valid after the lock is released (IDs may be stale by then).
struct FusionPlan final {
  std::vector<FusionMerge> merges;
  std::vector<FusionLink> links;
};

/// What `applyFusion` did.
struct FusionStats final {
  int pointsMerged = 0;       ///< Duplicate points removed.
  int observationsAdded = 0;  ///< New observations of existing points (links and moved observations).
};

/// Read side. Targets = the best covisible neighbors of `current` (first level) and the best neighbors of those (second
/// level, without `current` and repeats). The map points of `current` are projected into each target; then the points
/// of all targets into `current`. A point is projected only if the target does not observe it yet, it is within its
/// distance range and seen from within acos(`minViewCos`) of its normal; the best keypoint within the radius (levels
/// predicted - 1 .. predicted, descriptor distance, reprojection chi2 test) is the match. A match whose keypoint
/// observes another point gives a merge, one whose keypoint observes none gives a link. Deterministic.
/// @param map Map to read (hold the shared lock).
/// @param current The keyframe whose neighborhood is fused (the newest keyframe).
[[nodiscard]] FusionPlan searchInNeighbors(const Map& map, KeyFrameId current, const FusionParams& params = {});

/// The keyframes `searchInNeighbors` looks at, for `Map::extract` (compute without a lock): `current`, its first-level
/// neighbors and their second-level neighbors. Empty for a stale `current`. Hold the shared lock.
[[nodiscard]] std::vector<KeyFrameId> fusionNeighborhood(const Map& map, KeyFrameId current,
                                                         const FusionParams& params = {});

/// Read side, one target: projects `candidates` (map points, any keyframes) into `target` with the target's own pose
/// and appends the merges and links to `plan`, with the same rules and settings as `searchInNeighbors` (`radius` is the
/// search radius: loop closing uses 4). Candidates the target already observes are skipped. Used by loop closing to
/// fuse the points of the loop keyframe's neighborhood into the corrected keyframes.
void fuseIntoKeyFrame(const Map& map, KeyFrameId target, const std::vector<MapPointId>& candidates,
                      const FusionParams& params, FusionPlan& plan);

/// Apply side (hold the exclusive lock). Merges move the observations of the dropped point to the kept one (an
/// observation of a keyframe that already sees the kept point is dropped) and erase it; links add observations. Stale
/// IDs and keypoints that are taken now are skipped, so applying a plan is idempotent. Finally the point data
/// (descriptor, normal, distance range) of the points of `current` and of the changed ones is refreshed, and the
/// covisibility of `current` and of every keyframe whose observations changed is recomputed. The map invariants hold
/// afterwards.
FusionStats applyFusion(Map& map, KeyFrameId current, const FusionPlan& plan);

}  // namespace orb

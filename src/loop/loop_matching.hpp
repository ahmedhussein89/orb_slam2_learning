/// @file
/// Matching steps of loop closing that need keyframes and map points (the kernels below them are pure): the
/// bag-of-words match of two keyframes, the guided match with a known relative pose (the original's `SearchBySim3`) and
/// the projection of a set of map points into a keyframe with a corrected pose (`SearchByProjection` with a Sim3). All
/// of them only read the map.
#pragma once

#include "features/bow_matching.hpp"
#include "map/map.hpp"

#include <sophus/se3.hpp>

#include <span>
#include <vector>

namespace orb::loop {

/// Pairs of keypoints (`first` of keyframe 1, `second` of keyframe 2) whose descriptors match and that both observe a
/// live map point. `BowMatch::distance` is the Hamming distance.
using KeypointPairs = std::vector<BowMatch>;

/// Bag-of-words match of two keyframes, restricted to keypoints that observe a live map point. Defaults of the original
/// loop closing: ratio 0.75, orientation check.
/// @param map Map both keyframes live in (read side).
/// @return Empty if either keyframe is stale or has no bag of words.
[[nodiscard]] KeypointPairs matchByBow(const Map& map, KeyFrameId first, KeyFrameId second,
                                       const BowMatchParams& params = {.nnRatio = 0.75F});

/// More pairs with a known relative pose: the map points of each keyframe are projected into the other with `t12`
/// (`p1 = t12 * p2`, camera frames; scale 1) and a keypoint within `radius` (pixels at level 0, scaled by the level)
/// with a descriptor distance of at most `maxDescriptorDistance` (`TH_HIGH` = 100 as in the original) is a match; a
/// pair counts only when both directions pick each other. Keypoints that are in `existing` are not matched again: they
/// are not searched from, and a point whose best match is one of them gets no pair (no fallback to a worse keypoint).
/// Returns only the NEW pairs.
[[nodiscard]] KeypointPairs searchBySim3(const Map& map, KeyFrameId first, KeyFrameId second, const Sophus::SE3d& t12,
                                         std::span<const BowMatch> existing, float radius = 7.5F,
                                         int maxDescriptorDistance = 100);

/// Projects `points` (live map points in the world frame of the map) into keyframe `target` as seen at pose `tcw`
/// (the corrected pose; the keyframe's own pose in the map is not used) and returns the matches as one entry per
/// keypoint of the target (invalid ID = no match). Keypoints that already hold an entry in `matched` are excluded from
/// the search (not matched, and not taken by a worse match), so pass the matches found so far in `matched` and the
/// result extends it. A point is skipped when it is already in `matched`, is outside its distance range, or is seen
/// from more than acos(0.5) away from its normal.
/// @return Number of matches added.
int searchByProjectionWithPose(const Map& map, KeyFrameId target, const Sophus::SE3d& tcw,
                               std::span<const MapPointId> points, std::vector<MapPointId>& matched,
                               float radius = 10.0F, int maxDescriptorDistance = 50);

}  // namespace orb::loop

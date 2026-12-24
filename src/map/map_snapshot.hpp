/// @file
/// Fills the viewer's `MapSnapshot` (core) from the map, so the viewer never depends on `map`.
#pragma once

#include "core/snapshot.hpp"
#include "map/map.hpp"

#include <sophus/se3.hpp>

#include <optional>

namespace orb {

/// Copies what the viewer draws out of the map: keyframe poses, map points, covisibility edges (each pair once, with
/// its weight) and spanning tree edges (parent, child). Call it under `SharedMap::read` (the copy
/// is independent of the map) and hand it to the viewer through
/// a `SnapshotBuffer`.
/// @param map Read side of the map.
/// @param currentTcw Pose of the current frame (world -> camera); without it `currentPose` stays all zeros (no camera).
/// @note Points get no flags (`kPointNone`): the map does not know which points the tracker uses now.
[[nodiscard]] MapSnapshot makeMapSnapshot(const Map& map, const std::optional<Sophus::SE3d>& currentTcw = std::nullopt);

}  // namespace orb

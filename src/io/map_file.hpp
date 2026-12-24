/// @file
/// Map file: the whole `Map` (keyframes with features, bag of words and pose, map points, covisibility graph, spanning
/// tree) in one binary file.
#pragma once

#include "io/io_error.hpp"
#include "map/map.hpp"

#include <expected>
#include <filesystem>

namespace orb {

/// Writes `map` to `path` (overwrites). Poses, positions and serials are stored exactly. Not stored: the records of
/// erased keyframes (`Map::resolveReference`), which only serve IDs held by a running tracker.
/// @param map Read side of the map: call it under `SharedMap::read`.
[[nodiscard]] std::expected<void, IoError> saveMap(const std::filesystem::path& path, const Map& map);

/// Reads a file written by `saveMap`. Keyframes and points keep their order and serials but get new IDs. A truncated
/// or damaged file, or one whose map breaks an invariant (`Map::invariantViolations`), gives `IoErrc::Malformed`.
[[nodiscard]] std::expected<Map, IoError> loadMap(const std::filesystem::path& path);

}  // namespace orb

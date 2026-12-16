#pragma once

#include "features/brief_pattern.hpp"
#include "map/keyframe.hpp"

#include <Eigen/Core>
#include <array>
#include <cstddef>
#include <cstdint>
#include <span>
#include <vector>

namespace orb {

/// One observation of a map point, seen from the point: keypoint `keypoint` of keyframe `keyFrame`.
struct MapObservation final {
  KeyFrameId keyFrame;
  std::uint32_t keypoint = 0;

  bool operator==(const MapObservation&) const = default;
};

/// A 3D point of the map. Plain data, owned by the `Map` and referenced by `MapPointId`. `serial` and `observations`
/// belong to the Map (they are changed only through `Map` functions); the derived fields (descriptor, normal, distance
/// range) are recomputed from the observations by `Map::updateMapPoint`.
struct MapPoint final {
  std::uint64_t serial = 0;  ///< Creation order, set by `Map::addMapPoint`. Never reused.
  Eigen::Vector3d positionW = Eigen::Vector3d::Zero();

  /// Representative descriptor: the observation descriptor with the smallest median distance to the others.
  std::array<std::uint8_t, kDescriptorBytes> descriptor{};
  Eigen::Vector3d normal = Eigen::Vector3d::Zero();  ///< Unit mean viewing direction (camera -> point), world frame.
  /// Distances [m] from a camera at which the point can be seen at all pyramid levels (scale invariance): at
  /// `maxDistance` it would appear at level 0, at `minDistance` at the coarsest level.
  double minDistance = 0.0;
  double maxDistance = 0.0;

  std::vector<MapObservation> observations;  ///< In the order they were added; at most one per keyframe.
  KeyFrameId referenceKeyFrame;              ///< Keyframe that created the point (or the oldest remaining observer).
};

/// Valid distance range of a point.
struct DistanceRange final {
  double minDistance = 0.0;
  double maxDistance = 0.0;
};

// ---- Pure helpers (no map access) -----------------------------------------------------------------------------------

/// Index of the representative descriptor: the one whose median Hamming distance to all the descriptors (itself
/// included, distance 0) is the smallest. Ties: the lowest index. Each pointer addresses `kDescriptorBytes` bytes.
/// Returns 0 for an empty list.
[[nodiscard]] std::size_t representativeDescriptorIndex(std::span<const std::uint8_t* const> descriptors);

/// Unit mean of the unit vectors from each camera center to the point. Zero if there are no centers (or they cancel).
[[nodiscard]] Eigen::Vector3d meanViewingDirection(const Eigen::Vector3d& positionW,
                                                   std::span<const Eigen::Vector3d> cameraCenters);

/// Distance range of a point seen at distance `distance` by a keypoint of pyramid level `octave`: the point would be at
/// level 0 from `distance * scaleFactors[octave]` and at the coarsest level from that divided by the largest scale.
[[nodiscard]] DistanceRange scaleInvariantDistances(double distance, int octave, std::span<const float> scaleFactors);

/// Pyramid level at which a point with `maxDistance` is expected when seen from `distance`:
/// ceil(log(maxDistance / distance) / log(scaleFactor)), clamped to the existing levels.
[[nodiscard]] int predictOctave(double maxDistance, double distance, std::span<const float> scaleFactors);

}  // namespace orb

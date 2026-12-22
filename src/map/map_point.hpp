/// @file
/// `MapPoint`: a 3D landmark of the map with its observations, plus pure helpers for its derived data.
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
  std::uint32_t keypoint = 0;  ///< Index into `KeyFrame::keypoints` (and `KeyFrame::points`).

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
  /// Unit mean viewing direction in the world frame, pointing from the cameras towards the point (camera -> point).
  /// Zero if unknown. Note the matcher's convention is the opposite (point -> camera,
  /// `ProjectionCandidates::normals`): negate it when building search candidates.
  Eigen::Vector3d normal = Eigen::Vector3d::Zero();
  /// Distances [m] from a camera at which the point can be seen at all pyramid levels (scale invariance): at
  /// `maxDistance` it would appear at level 0, at `minDistance` at the coarsest level.
  double minDistance = 0.0;  ///< [m]
  double maxDistance = 0.0;  ///< [m]

  std::vector<MapObservation> observations;  ///< In the order they were added; at most one per keyframe.
  KeyFrameId referenceKeyFrame;              ///< Keyframe that created the point (or the oldest remaining observer).

  /// Search statistics for culling: how many frames the point was expected to be seen in (inside the frustum) and in
  /// how many it was found. Both start at 1 (as in the original) so the ratio is 1 until tracking reports. Changed
  /// through `Map::addPointSearchCounts`.
  int visible = 1;
  int found = 1;
};

/// A point is expected to be visible from a camera at distance `kMinDistanceFactor * minDistance` up to
/// `kMaxDistanceFactor * maxDistance` (the original's "distance invariance" margins).
inline constexpr double kMinDistanceFactor = 0.8;
inline constexpr double kMaxDistanceFactor = 1.2;

/// Valid distance range of a point.
struct DistanceRange final {
  double minDistance = 0.0;  ///< [m]
  double maxDistance = 0.0;  ///< [m]
};

// ---- Pure helpers (no map access) -----------------------------------------------------------------------------------

/// Index of the representative descriptor: the one whose median Hamming distance to all the descriptors (itself
/// included, distance 0) is the smallest. Ties: the lowest index. Each pointer addresses `kDescriptorBytes` bytes.
/// Returns 0 for an empty list.
/// @param descriptors Pointers to the descriptor rows, `kDescriptorBytes` bytes each.
/// @note With three or more descriptors the median is the lower median of the distances to all of them.
[[nodiscard]] std::size_t representativeDescriptorIndex(std::span<const std::uint8_t* const> descriptors);

/// Unit mean of the unit vectors from each camera center to the point. Zero if there are no centers (or they cancel).
/// Direction is camera -> point (see `MapPoint::normal`); a center coinciding with the point is skipped.
/// @param positionW Point position, world frame.
/// @param cameraCenters Camera centers, world frame.
[[nodiscard]] Eigen::Vector3d meanViewingDirection(const Eigen::Vector3d& positionW,
                                                   std::span<const Eigen::Vector3d> cameraCenters);

/// Distance range of a point seen at distance `distance` by a keypoint of pyramid level `octave`: the point would be at
/// level 0 from `distance * scaleFactors[octave]` and at the coarsest level from that divided by the largest scale.
/// @param distance Distance [m] from the observing camera to the point.
/// @param octave Pyramid level of the keypoint (clamped to the existing levels).
/// @param scaleFactors scaleFactor^level per level. If empty, both limits equal `distance`.
[[nodiscard]] DistanceRange scaleInvariantDistances(double distance, int octave, std::span<const float> scaleFactors);

/// Pyramid level at which a point with `maxDistance` is expected when seen from `distance`:
/// ceil(log(maxDistance / distance) / log(scaleFactor)), clamped to the existing levels.
/// @param maxDistance `MapPoint::maxDistance` [m].
/// @param distance Current camera-to-point distance [m].
/// @param scaleFactors scaleFactor^level per level. Returns 0 if fewer than 2 levels or a distance is not positive.
[[nodiscard]] int predictOctave(double maxDistance, double distance, std::span<const float> scaleFactors);

}  // namespace orb

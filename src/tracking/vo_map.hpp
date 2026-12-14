#pragma once

#include "features/brief_pattern.hpp"

#include <Eigen/Core>
#include <cstddef>
#include <cstdint>
#include <vector>

namespace orb {

/// The map of the visual odometry (Phase 4): a flat list of 3D points, as a struct of arrays (entry `i` of every array
/// describes point `i`). Plain data, no identity, no covisibility, no keyframes: it is only the memory of "what did I
/// see in the last few frames". Phase 6 replaces it with the real map (slot-map arenas of KeyFrame and MapPoint).
struct VoMap final {
  std::vector<Eigen::Vector3d> positions;  ///< World frame.
  /// Descriptor of the latest observation, `kDescriptorBytes` (32) contiguous bytes per point.
  std::vector<std::uint8_t> descriptors;
  std::vector<int> levels;                       ///< Pyramid level (keypoint octave) of the latest observation.
  std::vector<float> angles;                     ///< Keypoint angle [deg] of the latest observation.
  std::vector<std::uint64_t> lastObservedFrame;  ///< Serial of the frame that last matched (or created) the point.

  [[nodiscard]] std::size_t size() const { return positions.size(); }
  [[nodiscard]] bool empty() const { return positions.empty(); }
};

/// Appends a point. `descriptor` points to `kDescriptorBytes` bytes (copied).
void addPoint(VoMap& map, const Eigen::Vector3d& positionW, const std::uint8_t* descriptor, int level, float angle,
              std::uint64_t frameSerial);

/// Records a new observation of point `index`: its descriptor, level and angle follow the newest keypoint.
void refreshPoint(VoMap& map, std::size_t index, const std::uint8_t* descriptor, int level, float angle,
                  std::uint64_t frameSerial);

/// Removes the points whose last observation is older than `oldestKept` (`lastObservedFrame < oldestKept`). The order
/// of the remaining points is kept. Returns the number of removed points.
std::size_t removeUnobservedBefore(VoMap& map, std::uint64_t oldestKept);

}  // namespace orb

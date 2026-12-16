#include "map/map_point.hpp"

#include "features/hamming.hpp"

#include <algorithm>
#include <cmath>
#include <limits>

namespace orb {

std::size_t representativeDescriptorIndex(std::span<const std::uint8_t* const> descriptors) {
  const std::size_t count = descriptors.size();
  if (count <= 2) {
    return 0;  // with one or two descriptors every choice has the same median
  }

  // Full symmetric distance table, then the (lower) median of each row.
  std::vector<int> distances(count * count, 0);
  for (std::size_t i = 0; i < count; ++i) {
    for (std::size_t j = i + 1; j < count; ++j) {
      const int distance = descriptorDistance(descriptors[i], descriptors[j]);
      distances[(i * count) + j] = distance;
      distances[(j * count) + i] = distance;
    }
  }
  std::size_t best = 0;
  int bestMedian = std::numeric_limits<int>::max();
  std::vector<int> row(count);
  const auto mid = static_cast<std::ptrdiff_t>((count - 1) / 2);
  for (std::size_t i = 0; i < count; ++i) {
    std::copy_n(distances.begin() + static_cast<std::ptrdiff_t>(i * count), count, row.begin());
    std::nth_element(row.begin(), row.begin() + mid, row.end());
    const int median = row[static_cast<std::size_t>(mid)];
    if (median < bestMedian) {
      bestMedian = median;
      best = i;
    }
  }
  return best;
}

Eigen::Vector3d meanViewingDirection(const Eigen::Vector3d& positionW, std::span<const Eigen::Vector3d> cameraCenters) {
  Eigen::Vector3d sum = Eigen::Vector3d::Zero();
  for (const Eigen::Vector3d& center : cameraCenters) {
    const Eigen::Vector3d ray = positionW - center;
    const double length = ray.norm();
    if (length > 0.0) {
      sum += ray / length;
    }
  }
  const double length = sum.norm();
  return length > 0.0 ? Eigen::Vector3d(sum / length) : Eigen::Vector3d::Zero();
}

DistanceRange scaleInvariantDistances(double distance, int octave, std::span<const float> scaleFactors) {
  if (scaleFactors.empty()) {
    return {.minDistance = distance, .maxDistance = distance};
  }
  const auto level = static_cast<std::size_t>(std::clamp(octave, 0, static_cast<int>(scaleFactors.size()) - 1));
  const double maxDistance = distance * static_cast<double>(scaleFactors[level]);
  return {.minDistance = maxDistance / static_cast<double>(scaleFactors.back()), .maxDistance = maxDistance};
}

int predictOctave(double maxDistance, double distance, std::span<const float> scaleFactors) {
  if (scaleFactors.size() < 2 || distance <= 0.0 || maxDistance <= 0.0) {
    return 0;
  }
  const double logScale = std::log(static_cast<double>(scaleFactors[1]));
  const double level = std::ceil(std::log(maxDistance / distance) / logScale);
  const auto maxLevel = static_cast<double>(scaleFactors.size() - 1);
  return static_cast<int>(std::clamp(level, 0.0, maxLevel));
}

}  // namespace orb

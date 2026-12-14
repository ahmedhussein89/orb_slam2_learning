#include "tracking/vo_map.hpp"

#include <algorithm>
#include <cstring>

namespace orb {

void addPoint(VoMap& map, const Eigen::Vector3d& positionW, const std::uint8_t* descriptor, int level, float angle,
              std::uint64_t frameSerial) {
  map.positions.push_back(positionW);
  map.descriptors.insert(map.descriptors.end(), descriptor, descriptor + kDescriptorBytes);
  map.levels.push_back(level);
  map.angles.push_back(angle);
  map.lastObservedFrame.push_back(frameSerial);
}

void refreshPoint(VoMap& map, std::size_t index, const std::uint8_t* descriptor, int level, float angle,
                  std::uint64_t frameSerial) {
  std::memcpy(map.descriptors.data() + index * static_cast<std::size_t>(kDescriptorBytes), descriptor,
              static_cast<std::size_t>(kDescriptorBytes));
  map.levels[index] = level;
  map.angles[index] = angle;
  map.lastObservedFrame[index] = frameSerial;
}

std::size_t removeUnobservedBefore(VoMap& map, std::uint64_t oldestKept) {
  // Stable in-place compaction: copy every kept point down to `out`.
  std::size_t out = 0;
  const std::size_t n = map.size();
  const auto bytes = static_cast<std::size_t>(kDescriptorBytes);
  for (std::size_t i = 0; i < n; ++i) {
    if (map.lastObservedFrame[i] < oldestKept) continue;
    if (out != i) {
      map.positions[out] = map.positions[i];
      std::memcpy(map.descriptors.data() + out * bytes, map.descriptors.data() + i * bytes, bytes);
      map.levels[out] = map.levels[i];
      map.angles[out] = map.angles[i];
      map.lastObservedFrame[out] = map.lastObservedFrame[i];
    }
    ++out;
  }
  map.positions.resize(out);
  map.descriptors.resize(out * bytes);
  map.levels.resize(out);
  map.angles.resize(out);
  map.lastObservedFrame.resize(out);
  return n - out;
}

}  // namespace orb

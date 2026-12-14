#pragma once

#include "features/brief_pattern.hpp"

#include <bit>
#include <cstdint>
#include <cstring>

namespace orb {

/// Number of differing bits between two 256-bit descriptors (`kDescriptorBytes` bytes each). Range 0..256. Uses four
/// 64-bit XOR + popcount steps; memcpy avoids alignment and aliasing problems with the byte rows of a cv::Mat.
[[nodiscard]] inline int descriptorDistance(const unsigned char* a, const unsigned char* b) noexcept {
  static_assert(kDescriptorBytes % sizeof(std::uint64_t) == 0);
  int distance = 0;
  for (int i = 0; i < kDescriptorBytes; i += static_cast<int>(sizeof(std::uint64_t))) {
    std::uint64_t wordA = 0;
    std::uint64_t wordB = 0;
    std::memcpy(&wordA, a + i, sizeof(wordA));
    std::memcpy(&wordB, b + i, sizeof(wordB));
    distance += std::popcount(wordA ^ wordB);
  }
  return distance;
}

}  // namespace orb

#pragma once

#include <array>
#include <cstddef>

namespace orb {

/// Number of binary tests in an ORB descriptor (256 bits = 32 bytes).
inline constexpr int kDescriptorBits = 256;

/// Descriptor length in bytes.
inline constexpr int kDescriptorBytes = kDescriptorBits / 8;

/// Number of integers in the pattern table: 256 tests x 4 coordinates (x1, y1, x2, y2).
inline constexpr std::size_t kBriefPatternSize = static_cast<std::size_t>(kDescriptorBits) * 4U;

/// The learned rBRIEF sampling pattern ("bit_pattern_31"). Test i compares the pixel at (x1, y1) with the pixel at
/// (x2, y2), both relative to the keypoint (stored at indices 4i .. 4i + 3). All offsets lie inside a 31 x 31 patch.
extern const std::array<int, kBriefPatternSize> kBitPattern31;

}  // namespace orb

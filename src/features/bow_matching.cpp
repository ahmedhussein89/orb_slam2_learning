#include "features/bow_matching.hpp"

#include "core/bow_types.hpp"
#include "features/brief_pattern.hpp"
#include "features/hamming.hpp"

#include <algorithm>
#include <cassert>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <numeric>
#include <span>
#include <tuple>
#include <vector>

namespace orb {
namespace {

constexpr std::uint32_t kNone = std::numeric_limits<std::uint32_t>::max();
constexpr float kFullTurn = 360.0F;
constexpr std::size_t kTopBins = 3;
constexpr float kBinKeepRatio = 0.1F;

bool isValid(const BowMatchSide& side, std::uint32_t index) {
  // NOLINTNEXTLINE(cppcoreguidelines-pro-bounds-avoid-unchecked-container-access): hot loop, index asserted
  return side.valid.empty() || side.valid[index] != 0;
}

/// Pointer to the descriptor of keypoint `index` (bounds checked by the subspan).
const std::uint8_t* descriptorOf(const BowMatchSide& side, std::uint32_t index) {
  return side.descriptors.subspan(static_cast<std::size_t>(index) * kDescriptorBytes, kDescriptorBytes).data();
}

/// Keeps the matches in the three fullest bins of the histogram of (angle A - angle B); a second or third bin counts
/// only if it holds at least 10 % of the fullest bin. Ties go to the lower bin index.
void filterByOrientation(std::vector<BowMatch>& matches, const BowMatchSide& sideA, const BowMatchSide& sideB,
                         int numBins) {
  if (matches.empty() || numBins <= 0) {
    return;
  }
  const auto bins = static_cast<std::size_t>(numBins);
  std::vector<std::size_t> binOf(matches.size());
  std::vector<int> count(bins, 0);
  for (std::size_t idx = 0; idx < matches.size(); ++idx) {
    const BowMatch& match = matches.at(idx);
    // NOLINTNEXTLINE(cppcoreguidelines-pro-bounds-avoid-unchecked-container-access): indices asserted in range
    float rotation = std::fmod(sideA.keypoints[match.first].angle - sideB.keypoints[match.second].angle, kFullTurn);
    if (rotation < 0.0F) {
      rotation += kFullTurn;
    }
    binOf.at(idx) = static_cast<std::size_t>(std::lround(rotation * static_cast<float>(numBins) / kFullTurn) % numBins);
    ++count.at(binOf.at(idx));
  }
  std::vector<std::size_t> order(bins);
  std::ranges::iota(order, std::size_t{0});
  const std::size_t numTop = std::min<std::size_t>(kTopBins, bins);
  std::ranges::partial_sort(order, order.begin() + static_cast<std::ptrdiff_t>(numTop),
                            [&count](std::size_t lhs, std::size_t rhs) {
                              return count.at(lhs) != count.at(rhs) ? count.at(lhs) > count.at(rhs) : lhs < rhs;
                            });
  std::vector<bool> keepBin(bins, false);
  const int fullest = count.at(order.at(0));
  for (std::size_t i = 0; i < numTop; ++i) {
    if (i == 0 || static_cast<float>(count.at(order.at(i))) >= kBinKeepRatio * static_cast<float>(fullest)) {
      keepBin.at(order.at(i)) = true;
    }
  }
  std::size_t kept = 0;
  for (std::size_t idx = 0; idx < matches.size(); ++idx) {
    if (keepBin.at(binOf.at(idx))) {
      matches.at(kept++) = matches.at(idx);
    }
  }
  matches.resize(kept);
}

/// Best candidates of A against B under one shared node (ratio test and distance limit applied).
void matchNode(const BowMatchSide& sideA, const BowMatchSide& sideB, const std::vector<std::uint32_t>& nodeA,
               const std::vector<std::uint32_t>& nodeB, const BowMatchParams& params, std::vector<BowMatch>& matches) {
  for (const std::uint32_t indexA : nodeA) {
    if (!isValid(sideA, indexA)) {
      continue;
    }
    const std::uint8_t* descriptorA = descriptorOf(sideA, indexA);
    int best = std::numeric_limits<int>::max();
    int second = std::numeric_limits<int>::max();
    std::uint32_t bestIndex = kNone;
    for (const std::uint32_t indexB : nodeB) {
      if (!isValid(sideB, indexB)) {
        continue;
      }
      const int distance = descriptorDistance(descriptorA, descriptorOf(sideB, indexB));
      if (distance < best) {
        second = best;
        best = distance;
        bestIndex = indexB;
      } else if (distance < second) {
        second = distance;
      }
    }
    if (bestIndex == kNone || best > params.maxDescriptorDistance) {
      continue;
    }
    if (static_cast<float>(best) >= params.nnRatio * static_cast<float>(second)) {
      continue;
    }
    matches.push_back({.first = indexA, .second = bestIndex, .distance = best});
  }
}

}  // namespace

std::vector<BowMatch> searchByBoW(const BowMatchSide& sideA, const BowMatchSide& sideB, const BowMatchParams& params) {
  assert(sideA.descriptors.size() == sideA.keypoints.size() * kDescriptorBytes);
  assert(sideB.descriptors.size() == sideB.keypoints.size() * kDescriptorBytes);
  assert(sideA.valid.empty() || sideA.valid.size() == sideA.keypoints.size());
  assert(sideB.valid.empty() || sideB.valid.size() == sideB.keypoints.size());

  std::vector<BowMatch> matches;
  auto nodeA = sideA.features.begin();
  auto nodeB = sideB.features.begin();
  while (nodeA != sideA.features.end() && nodeB != sideB.features.end()) {
    if (nodeA->first < nodeB->first) {
      nodeA = sideA.features.lower_bound(nodeB->first);
      continue;
    }
    if (nodeB->first < nodeA->first) {
      nodeB = sideB.features.lower_bound(nodeA->first);
      continue;
    }
    matchNode(sideA, sideB, nodeA->second, nodeB->second, params, matches);
    ++nodeA;
    ++nodeB;
  }

  // One-to-one: of the matches that share a keypoint of B keep the closest (ties: the smaller index of A).
  std::ranges::sort(matches, [](const BowMatch& lhs, const BowMatch& rhs) {
    return std::tie(lhs.second, lhs.distance, lhs.first) < std::tie(rhs.second, rhs.distance, rhs.first);
  });
  const auto duplicates =
      std::ranges::unique(matches, [](const BowMatch& lhs, const BowMatch& rhs) { return lhs.second == rhs.second; });
  matches.erase(duplicates.begin(), duplicates.end());
  std::ranges::sort(matches, [](const BowMatch& lhs, const BowMatch& rhs) { return lhs.first < rhs.first; });

  if (params.checkOrientation) {
    filterByOrientation(matches, sideA, sideB, params.orientationBins);
  }
  return matches;
}

}  // namespace orb

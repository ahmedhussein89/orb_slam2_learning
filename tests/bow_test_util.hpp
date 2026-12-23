// Shared by bow_test.cpp and bow_matching_test.cpp: a tiny full vocabulary (k = 3, L = 3, 27 words) whose descent is
// predictable. Bytes 8*(d-1) .. 8*d - 1 of a descriptor encode the child chosen at depth d (one of three patterns at
// Hamming distance 4 or 8 from each other); bytes 24..31 are free, they do not influence the descent.
#pragma once

#include "bow/vocabulary.hpp"

#include <algorithm>
#include <array>
#include <cstdint>
#include <cstdlib>
#include <optional>
#include <random>
#include <string>
#include <vector>

namespace bowtest {

// std::getenv is deprecated (C4996, an error here) on MSVC, so read the variable through _dupenv_s there.
inline std::optional<std::string> envVar(const char* name) {
#ifdef _MSC_VER
  char* buffer = nullptr;
  std::size_t size = 0;
  if (_dupenv_s(&buffer, &size, name) != 0 || buffer == nullptr) return std::nullopt;
  std::string value(buffer);
  std::free(buffer);
  return value;
#else
  const char* value = std::getenv(name);
  if (value == nullptr) return std::nullopt;
  return std::string(value);
#endif
}

constexpr int kBranching = 3;
constexpr int kLevels = 3;
constexpr int kWords = 27;
constexpr std::array<std::uint8_t, 3> kPattern = {0x00, 0xFF, 0x0F};

using Descriptor = std::array<std::uint8_t, orb::kDescriptorBytes>;

/// Descriptor of the node with the child digits `digits[0..depth)`; the tail bytes are zero.
inline Descriptor nodeDescriptor(const std::array<int, 3>& digits, int depth) {
  Descriptor d{};
  for (int level = 0; level < depth; ++level) {
    for (int byte = 0; byte < 8; ++byte)
      d[static_cast<std::size_t>(level * 8 + byte)] =
          kPattern[static_cast<std::size_t>(digits[static_cast<std::size_t>(level)])];
  }
  return d;
}

inline std::array<int, 3> leafDigits(int word) { return {word / 9, (word / 3) % 3, word % 3}; }

/// A descriptor that ends in leaf `word`, with random tail bytes.
inline Descriptor leafDescriptor(int word, std::mt19937& rng) {
  Descriptor d = nodeDescriptor(leafDigits(word), 3);
  for (int byte = 24; byte < orb::kDescriptorBytes; ++byte)
    d[static_cast<std::size_t>(byte)] = static_cast<std::uint8_t>(rng() & 0xFFU);
  return d;
}

/// Weight of word `word`.
inline double wordWeight(int word) { return 1.0 + 0.25 * word; }

/// Nodes in file order (breadth first): ids 1..3 depth 1, 4..12 depth 2, 13..39 the leaves = words 0..26.
inline std::vector<orb::Vocabulary::NodeData> tinyNodes() {
  std::vector<orb::Vocabulary::NodeData> nodes;
  const auto add = [&nodes](orb::NodeId parent, bool leaf, const Descriptor& d, double weight) {
    orb::Vocabulary::NodeData n;
    n.parent = parent;
    n.isLeaf = leaf;
    std::ranges::copy(d, n.descriptor.begin());
    n.weight = weight;
    nodes.push_back(n);
  };
  for (int i = 0; i < 3; ++i) add(0, false, nodeDescriptor({i, 0, 0}, 1), 0.0);
  for (int i = 0; i < 9; ++i)
    add(static_cast<orb::NodeId>(1 + i / 3), false, nodeDescriptor({i / 3, i % 3, 0}, 2), 0.0);
  for (int i = 0; i < 27; ++i)
    add(static_cast<orb::NodeId>(4 + i / 3), true, nodeDescriptor(leafDigits(i), 3), wordWeight(i));
  return nodes;
}

inline orb::Vocabulary tinyVocabulary() {
  const auto nodes = tinyNodes();
  auto voc = orb::Vocabulary::fromNodes(kBranching, kLevels, 0, 0, nodes);
  return std::move(*voc);
}

/// Descriptors of `words` (random tails) as one contiguous buffer.
inline std::vector<std::uint8_t> descriptorsOf(const std::vector<int>& words, std::mt19937& rng) {
  std::vector<std::uint8_t> out;
  for (const int w : words) {
    const Descriptor d = leafDescriptor(w, rng);
    out.insert(out.end(), d.begin(), d.end());
  }
  return out;
}

}  // namespace bowtest

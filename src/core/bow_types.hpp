/// @file
/// Plain data types of the bag-of-words module. They live in `core` so that `features` (SearchByBoW) and `map`
/// (keyframe storage) can use them without depending on the vocabulary itself (`bow`).
#pragma once

#include <cstdint>
#include <map>
#include <vector>

namespace orb {

/// Id of a vocabulary node. The root is 0; the other nodes are numbered 1.. in the order of the vocabulary file.
using NodeId = std::uint32_t;
/// Id of a visual word: the index of a leaf among the leaves, in file order.
using WordId = std::uint32_t;

/// Sparse histogram of visual words: word -> TF-IDF weight. `Vocabulary::transform` L1-normalizes it (the weights sum
/// to 1). Ordered, so iteration (and therefore scoring) is deterministic.
using BowVector = std::map<WordId, double>;

/// Direct index: vocabulary node (`levelsUp` levels above the leaves) -> indices of the descriptors below it, in
/// ascending order. Only descriptors that fall under the same node can be matched by `searchByBoW`.
using FeatureVector = std::map<NodeId, std::vector<std::uint32_t>>;

}  // namespace orb

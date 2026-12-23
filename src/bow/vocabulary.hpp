/// @file
/// `Vocabulary`: the visual-word tree (branching k, depth L) of a bag-of-words model, compatible with the text file
/// `ORBvoc.txt` of ORB-SLAM2 (k = 10, L = 6, 32-byte ORB descriptors, TF-IDF weights, L1 scoring).
#pragma once

#include "core/bow_types.hpp"
#include "features/brief_pattern.hpp"

#include <array>
#include <cstddef>
#include <cstdint>
#include <expected>
#include <filesystem>
#include <span>
#include <string>
#include <vector>

namespace orb {

enum class VocabularyErrorKind : std::uint8_t {
  fileNotOpen,  ///< The file does not exist or cannot be read / written.
  parseError,   ///< The content is not a valid vocabulary (bad number, wrong field count, broken tree).
};

/// Error of the vocabulary loaders and writers (std::expected, no exceptions).
struct VocabularyError {
  VocabularyErrorKind kind = VocabularyErrorKind::parseError;
  std::string message;  ///< Human-readable text, includes the file path (and the line for the text format).
};

/// Immutable vocabulary tree. Node 0 is the root (it has no descriptor); every other node holds a 32-byte descriptor
/// (the cluster center), its TF-IDF weight and its parent. Leaves are the visual words.
///
/// Built only by `load*` / `fromNodes`; afterwards it is read-only, so it can be shared between threads.
class Vocabulary final {
 public:
  /// One node as stored in the file (the root is implicit).
  struct NodeData final {
    NodeId parent = 0;  ///< Must be smaller than the node's own id (parents come first in the file).
    bool isLeaf = false;
    std::array<std::uint8_t, kDescriptorBytes> descriptor{};
    double weight = 0.0;  ///< TF-IDF weight of the word (leaves only; 0 otherwise).
  };

  /// Loads a vocabulary file in either format: the binary one if the file starts with its magic bytes, else the text
  /// one.
  [[nodiscard]] static std::expected<Vocabulary, VocabularyError> load(const std::filesystem::path& path);

  /// Loads the text format: first line `k L scoring weighting`, then one node per line
  /// `parentId isLeaf d0 .. d31 weight`; node ids are the 1-based line numbers of the nodes, the root is 0.
  [[nodiscard]] static std::expected<Vocabulary, VocabularyError> loadText(const std::filesystem::path& path);

  /// Loads the binary format written by `saveBinary` (same content as the text file, much faster to read).
  [[nodiscard]] static std::expected<Vocabulary, VocabularyError> loadBinary(const std::filesystem::path& path);

  /// Builds a vocabulary from nodes in file order (node `i` gets id `i + 1`). Checks the tree: parents precede their
  /// children, every inner node has a child, every leaf has none. Used by the loaders and by tests.
  [[nodiscard]] static std::expected<Vocabulary, VocabularyError> fromNodes(int branching, int levels, int scoring,
                                                                            int weighting,
                                                                            std::span<const NodeData> nodes);

  /// Writes the binary format. Little-endian hosts only (the file is the raw arrays).
  [[nodiscard]] std::expected<void, VocabularyError> saveBinary(const std::filesystem::path& path) const;

  [[nodiscard]] int branching() const noexcept { return branchingFactor; }
  [[nodiscard]] int levels() const noexcept { return numLevels; }
  [[nodiscard]] int scoring() const noexcept { return scoringType; }      ///< Value of the file header (0 = L1 norm).
  [[nodiscard]] int weighting() const noexcept { return weightingType; }  ///< Value of the file header (0 = TF-IDF).
  [[nodiscard]] std::size_t nodeCount() const noexcept { return nodeParents.size(); }  ///< Including the root.
  [[nodiscard]] std::size_t wordCount() const noexcept { return numWords; }

  /// Result of `transform`.
  struct Transformed final {
    BowVector bow;
    FeatureVector features;
  };

  /// Maps every descriptor to a word and the node `levelsUp` levels above the leaves.
  ///
  /// Each descriptor descends from the root, at every node to the child with the smallest Hamming distance (ties:
  /// the first child in file order). Reaching a leaf adds the leaf's weight to `bow[word]`; afterwards `bow` is
  /// L1-normalized (sum 1), or left empty when there are no descriptors. A descriptor whose word has weight <= 0 is
  /// skipped in both `bow` and `features` (as DBoW2 does). The ancestor of the leaf that is
  /// `levelsUp` levels higher (the leaf itself for 0, the root's child for `levelsUp >= levels - 1`) collects the
  /// descriptor index in `features`.
  /// @param descriptors `n * 32` contiguous bytes, one descriptor per keypoint.
  [[nodiscard]] Transformed transform(std::span<const std::uint8_t> descriptors, int levelsUp = 4) const;

  /// Word and leaf node of one descriptor (the descent of `transform`).
  struct WordHit final {
    WordId word = 0;
    NodeId leaf = 0;
    NodeId ancestor = 0;  ///< The node `levelsUp` levels above the leaf.
    double weight = 0.0;
  };
  [[nodiscard]] WordHit lookup(const std::uint8_t* descriptor, int levelsUp = 4) const;

  /// L1 similarity of two BoW vectors that are L1-normalized: `1 - 0.5 * |lhs - rhs|_1`, in [0, 1]. 1 for equal
  /// vectors (self score), 0 for vectors without a common word.
  [[nodiscard]] static double score(const BowVector& lhs, const BowVector& rhs);

 private:
  Vocabulary() = default;

  /// Per-node arrays in file order with the root at index 0 (a dummy entry), the input of `build`.
  struct Arrays final {
    std::vector<NodeId> parents;
    std::vector<std::uint8_t> isLeaf;
    std::vector<std::uint8_t> descriptors;  ///< `size * 32` bytes.
    std::vector<double> weights;
  };

  /// Validates the tree, derives word ids and the child lists. `arrays` must have at least the root and one node.
  [[nodiscard]] static std::expected<Vocabulary, VocabularyError> build(int branching, int levels, int scoring,
                                                                        int weighting, Arrays arrays);

  static constexpr WordId kNotAWord = 0xFFFFFFFFU;
  static constexpr int kMaxDepth = 63;

  int branchingFactor = 0;
  int numLevels = 0;
  int scoringType = 0;
  int weightingType = 0;
  std::size_t numWords = 0;

  // Struct of arrays over all nodes including the root (index = NodeId).
  std::vector<NodeId> nodeParents;
  std::vector<std::uint8_t> nodeDescriptors;  ///< `nodeCount * 32` bytes.
  std::vector<double> nodeWeights;
  std::vector<WordId> nodeWordIds;  ///< Per node; `kNotAWord` for inner nodes.
  std::vector<NodeId> childStarts;  ///< CSR: children of node n are childIds[childStarts[n] .. childStarts[n + 1]).
  std::vector<NodeId> childIds;
};

}  // namespace orb

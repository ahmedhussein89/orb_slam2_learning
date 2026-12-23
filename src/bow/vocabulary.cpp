#include "bow/vocabulary.hpp"

#include "core/bow_types.hpp"
#include "features/brief_pattern.hpp"
#include "features/hamming.hpp"

#include <algorithm>
#include <array>
#include <bit>
#include <charconv>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <expected>
#include <filesystem>
#include <fstream>
#include <ios>
#include <iterator>
#include <limits>
#include <memory>
#include <span>
#include <string>
#include <string_view>
#include <system_error>
#include <type_traits>
#include <utility>
#include <vector>

namespace orb {
namespace {

using Error = std::unexpected<VocabularyError>;

Error fail(VocabularyErrorKind kind, std::string message) {
  return Error(VocabularyError{.kind = kind, .message = std::move(message)});
}

constexpr std::size_t kMagicBytes = 8;
constexpr std::array<char, kMagicBytes> kBinaryMagic = {'O', 'R', 'B', 'V', 'O', 'C', 'B', '1'};
constexpr std::size_t kHeaderBytes = 32;
constexpr unsigned kMaxByteValue = 255U;
constexpr double kHalf = 0.5;

/// Header of the binary file; the arrays follow: parents (u32), isLeaf (u8), descriptors (32 x u8), weights (f64),
/// each with `nodes` entries (the root is not stored).
struct BinaryHeader {
  std::array<char, kMagicBytes> magic;
  std::int32_t branching;
  std::int32_t levels;
  std::int32_t scoring;
  std::int32_t weighting;
  std::uint64_t nodes;
};
static_assert(sizeof(BinaryHeader) == kHeaderBytes);

bool readFile(const std::filesystem::path& path, std::string& content) {
  std::ifstream file(path, std::ios::binary);
  if (!file) {
    return false;
  }
  file.seekg(0, std::ios::end);
  const auto size = file.tellg();
  if (size < 0) {
    return false;
  }
  file.seekg(0, std::ios::beg);
  content.resize(static_cast<std::size_t>(size));
  file.read(content.data(), static_cast<std::streamsize>(content.size()));
  return file.good() || file.eof();
}

/// Parses an unsigned decimal at `pos` after skipping blanks; advances `pos`.
template <typename T>
bool parseInt(std::string_view text, std::size_t& pos, T& value) {
  while (pos < text.size() && (text.at(pos) == ' ' || text.at(pos) == '\t' || text.at(pos) == '\r')) {
    ++pos;
  }
  const std::string_view rest = text.substr(pos);
  const auto result = std::from_chars(std::to_address(rest.begin()), std::to_address(rest.end()), value);
  if (result.ec != std::errc{}) {
    return false;
  }
  pos += static_cast<std::size_t>(result.ptr - rest.data());
  return true;
}

/// Skips line breaks and blanks at `pos`, counting the lines.
void skipBlankLines(std::string_view text, std::size_t& pos, std::size_t& line) {
  while (pos < text.size() && (text.at(pos) == '\n' || text.at(pos) == '\r' || text.at(pos) == ' ')) {
    if (text.at(pos) == '\n') {
      ++line;
    }
    ++pos;
  }
}

/// Parses the 32 descriptor bytes of one node line and appends them. Returns the index of the first bad byte, or -1.
int parseDescriptor(std::string_view text, std::size_t& pos, std::vector<std::uint8_t>& out) {
  for (int byteIndex = 0; byteIndex < kDescriptorBytes; ++byteIndex) {
    unsigned value = 0;
    if (!parseInt(text, pos, value) || value > kMaxByteValue) {
      return byteIndex;
    }
    out.push_back(static_cast<std::uint8_t>(value));
  }
  return -1;
}

}  // namespace

std::expected<Vocabulary, VocabularyError> Vocabulary::build(int branching, int levels, int scoring, int weighting,
                                                             Arrays arrays) {
  const std::size_t count = arrays.parents.size();
  if (branching < 1 || levels < 1) {
    return fail(VocabularyErrorKind::parseError, "branching and levels must be >= 1");
  }
  if (count < 2) {
    return fail(VocabularyErrorKind::parseError, "vocabulary has no nodes");
  }

  Vocabulary voc;
  voc.branchingFactor = branching;
  voc.numLevels = levels;
  voc.scoringType = scoring;
  voc.weightingType = weighting;

  std::vector<int> depth(count, 0);
  std::vector<NodeId> childCount(count, 0);
  voc.nodeWordIds.assign(count, kNotAWord);
  WordId nextWord = 0;
  for (std::size_t id = 1; id < count; ++id) {
    const NodeId parent = arrays.parents.at(id);
    if (parent >= id) {
      return fail(VocabularyErrorKind::parseError, "node " + std::to_string(id) + ": parent after child");
    }
    if (arrays.isLeaf.at(parent) != 0) {
      return fail(VocabularyErrorKind::parseError, "node " + std::to_string(id) + ": parent is a leaf");
    }
    depth.at(id) = depth.at(parent) + 1;
    if (depth.at(id) > kMaxDepth) {
      return fail(VocabularyErrorKind::parseError, "tree deeper than 63 levels");
    }
    ++childCount.at(parent);
    if (arrays.isLeaf.at(id) != 0) {
      voc.nodeWordIds.at(id) = nextWord++;
    }
  }
  for (std::size_t id = 0; id < count; ++id) {
    if (arrays.isLeaf.at(id) == 0 && childCount.at(id) == 0) {
      return fail(VocabularyErrorKind::parseError, "inner node " + std::to_string(id) + " has no children");
    }
  }
  voc.numWords = nextWord;

  // Child lists (CSR), children of one parent in file order.
  voc.childStarts.assign(count + 1, 0);
  for (std::size_t id = 0; id < count; ++id) {
    voc.childStarts.at(id + 1) = voc.childStarts.at(id) + childCount.at(id);
  }
  voc.childIds.resize(count - 1);
  std::vector<NodeId> fill(voc.childStarts.begin(), std::prev(voc.childStarts.end()));
  for (std::size_t id = 1; id < count; ++id) {
    voc.childIds.at(fill.at(arrays.parents.at(id))++) = static_cast<NodeId>(id);
  }

  voc.nodeParents = std::move(arrays.parents);
  voc.nodeDescriptors = std::move(arrays.descriptors);
  voc.nodeWeights = std::move(arrays.weights);
  return voc;
}

std::expected<Vocabulary, VocabularyError> Vocabulary::fromNodes(int branching, int levels, int scoring, int weighting,
                                                                 std::span<const NodeData> nodes) {
  Arrays arrays;
  const std::size_t count = nodes.size() + 1;
  arrays.parents.assign(count, 0);
  arrays.isLeaf.assign(count, 0);
  arrays.descriptors.assign(count * kDescriptorBytes, 0);
  arrays.weights.assign(count, 0.0);
  for (std::size_t i = 0; i < nodes.size(); ++i) {
    const NodeData& node =
        nodes[i];  // NOLINT(cppcoreguidelines-pro-bounds-avoid-unchecked-container-access): i < nodes.size()
    arrays.parents.at(i + 1) = node.parent;
    arrays.isLeaf.at(i + 1) = node.isLeaf ? 1 : 0;
    std::ranges::copy(node.descriptor,
                      arrays.descriptors.begin() + static_cast<std::ptrdiff_t>((i + 1) * kDescriptorBytes));
    arrays.weights.at(i + 1) = node.weight;
  }
  return build(branching, levels, scoring, weighting, std::move(arrays));
}

std::expected<Vocabulary, VocabularyError> Vocabulary::loadText(const std::filesystem::path& path) {
  std::string content;
  if (!readFile(path, content)) {
    return fail(VocabularyErrorKind::fileNotOpen, "cannot read vocabulary: " + path.string());
  }
  const std::string_view text = content;
  const auto where = [&](std::size_t line) { return path.string() + ":" + std::to_string(line) + ": "; };

  std::size_t pos = 0;
  std::array<int, 4> header{};  // k, L, scoring, weighting
  if (!std::ranges::all_of(header, [&](int& field) { return parseInt(text, pos, field); })) {
    return fail(VocabularyErrorKind::parseError, where(1) + "bad header (expected: k L scoring weighting)");
  }
  const auto [branching, levels, scoring, weighting] = header;

  Arrays arrays;
  arrays.parents.push_back(0);  // the root
  arrays.isLeaf.push_back(0);
  arrays.descriptors.assign(kDescriptorBytes, 0);
  arrays.weights.push_back(0.0);

  std::size_t line = 1;
  for (;;) {
    // Skip the rest of the previous line and any blank line; stop at the end of the file.
    skipBlankLines(text, pos, line);
    if (pos >= text.size()) {
      break;
    }

    NodeId parent = 0;
    int isLeaf = 0;
    if (!parseInt(text, pos, parent) || !parseInt(text, pos, isLeaf) || (isLeaf != 0 && isLeaf != 1)) {
      return fail(VocabularyErrorKind::parseError, where(line) + "bad parent / leaf flag");
    }
    arrays.parents.push_back(parent);
    arrays.isLeaf.push_back(static_cast<std::uint8_t>(isLeaf));
    if (const int badByte = parseDescriptor(text, pos, arrays.descriptors); badByte >= 0) {
      return fail(VocabularyErrorKind::parseError, where(line) + "bad descriptor byte " + std::to_string(badByte));
    }
    while (pos < text.size() && (text.at(pos) == ' ' || text.at(pos) == '\t')) {
      ++pos;
    }
    if (pos >= text.size() || text.at(pos) == '\n' || text.at(pos) == '\r') {
      return fail(VocabularyErrorKind::parseError, where(line) + "missing weight");
    }
    // strtod needs a terminated string: `content` is a std::string, so it ends in '\0'. It stops at the newline.
    const char* begin =
        content.c_str() + pos;  // NOLINT(cppcoreguidelines-pro-bounds-pointer-arithmetic): strtod needs a C string
    char* end = nullptr;
    const double weight = std::strtod(begin, &end);
    if (end == begin) {
      return fail(VocabularyErrorKind::parseError, where(line) + "bad weight");
    }
    pos += static_cast<std::size_t>(end - begin);
    arrays.weights.push_back(weight);
  }
  return build(branching, levels, scoring, weighting, std::move(arrays));
}

std::expected<Vocabulary, VocabularyError> Vocabulary::load(const std::filesystem::path& path) {
  std::ifstream file(path, std::ios::binary);
  if (!file) {
    return fail(VocabularyErrorKind::fileNotOpen, "cannot read vocabulary: " + path.string());
  }
  std::array<char, kBinaryMagic.size()> magic{};
  file.read(magic.data(), static_cast<std::streamsize>(magic.size()));
  file.close();
  return magic == kBinaryMagic ? loadBinary(path) : loadText(path);
}

std::expected<Vocabulary, VocabularyError> Vocabulary::loadBinary(const std::filesystem::path& path) {
  static_assert(std::endian::native == std::endian::little, "the binary vocabulary format is little-endian");
  std::string content;
  if (!readFile(path, content)) {
    return fail(VocabularyErrorKind::fileNotOpen, "cannot read vocabulary: " + path.string());
  }
  BinaryHeader header{};
  if (content.size() < sizeof(header)) {
    return fail(VocabularyErrorKind::parseError, path.string() + ": truncated");
  }
  std::memcpy(&header, content.data(), sizeof(header));
  if (header.magic != kBinaryMagic) {
    return fail(VocabularyErrorKind::parseError, path.string() + ": not a binary vocabulary (bad magic)");
  }
  const std::uint64_t nodeTotal = header.nodes;
  constexpr std::uint64_t kPerNode = sizeof(NodeId) + 1 + kDescriptorBytes + sizeof(double);
  if (nodeTotal > (std::numeric_limits<std::uint32_t>::max() - 1U) ||
      content.size() != sizeof(header) + (nodeTotal * kPerNode)) {
    return fail(VocabularyErrorKind::parseError, path.string() + ": size does not match the node count");
  }

  const auto count = static_cast<std::size_t>(nodeTotal) + 1;
  Arrays arrays;
  arrays.parents.assign(count, 0);
  arrays.isLeaf.assign(count, 0);
  arrays.descriptors.assign(count * kDescriptorBytes, 0);
  arrays.weights.assign(count, 0.0);
  std::size_t cursor = sizeof(header);
  const auto take = [&](auto& destination, std::size_t firstIndex) {
    using Element = std::remove_reference_t<decltype(destination)>::value_type;
    const std::size_t bytes = (destination.size() - firstIndex) * sizeof(Element);
    std::memcpy(std::next(destination.data(), static_cast<std::ptrdiff_t>(firstIndex)),
                std::next(content.data(), static_cast<std::ptrdiff_t>(cursor)), bytes);
    cursor += bytes;
  };
  take(arrays.parents, 1);
  take(arrays.isLeaf, 1);
  take(arrays.descriptors, kDescriptorBytes);
  take(arrays.weights, 1);
  return build(header.branching, header.levels, header.scoring, header.weighting, std::move(arrays));
}

std::expected<void, VocabularyError> Vocabulary::saveBinary(const std::filesystem::path& path) const {
  static_assert(std::endian::native == std::endian::little, "the binary vocabulary format is little-endian");
  std::ofstream out(path, std::ios::binary | std::ios::trunc);
  if (!out) {
    return fail(VocabularyErrorKind::fileNotOpen, "cannot write vocabulary: " + path.string());
  }

  const std::size_t count = nodeParents.size();
  BinaryHeader header{};
  header.magic = kBinaryMagic;
  header.branching = branchingFactor;
  header.levels = numLevels;
  header.scoring = scoringType;
  header.weighting = weightingType;
  header.nodes = count - 1;
  // Raw arrays go to the file as bytes (little-endian hosts only, see the static_assert).
  const auto writeBytes = [&out](const void* data, std::size_t bytes) {
    out.write(static_cast<const char*>(data), static_cast<std::streamsize>(bytes));
  };
  writeBytes(&header, sizeof(header));
  writeBytes(std::next(nodeParents.data()), (count - 1) * sizeof(NodeId));
  std::vector<std::uint8_t> isLeaf(count - 1);
  for (std::size_t id = 1; id < count; ++id) {
    isLeaf.at(id - 1) = nodeWordIds.at(id) != kNotAWord ? 1 : 0;
  }
  writeBytes(isLeaf.data(), isLeaf.size());
  writeBytes(std::next(nodeDescriptors.data(), kDescriptorBytes), (count - 1) * kDescriptorBytes);
  writeBytes(std::next(nodeWeights.data()), (count - 1) * sizeof(double));
  out.flush();
  if (!out) {
    return fail(VocabularyErrorKind::fileNotOpen, "write failed: " + path.string());
  }
  return {};
}

// Hot path of the BoW transform: the tree arrays are indexed by node ids that `build` validated, so the checked
// accessors are skipped here.
// NOLINTBEGIN(cppcoreguidelines-pro-bounds-avoid-unchecked-container-access,cppcoreguidelines-pro-bounds-pointer-arithmetic,cppcoreguidelines-pro-bounds-constant-array-index)
Vocabulary::WordHit Vocabulary::lookup(const std::uint8_t* descriptor, int levelsUp) const {
  std::array<NodeId, kMaxDepth + 1> path{};
  std::size_t depth = 0;
  NodeId node = 0;
  path[0] = 0;
  while (nodeWordIds[node] == kNotAWord) {
    NodeId best = childIds[childStarts[node]];
    int bestDistance = std::numeric_limits<int>::max();
    for (NodeId i = childStarts[node]; i < childStarts[node + 1]; ++i) {
      const NodeId child = childIds[i];
      const int distance =
          descriptorDistance(descriptor, nodeDescriptors.data() + (static_cast<std::size_t>(child) * kDescriptorBytes));
      if (distance < bestDistance) {
        bestDistance = distance;
        best = child;
      }
    }
    node = best;
    path[++depth] = node;
  }
  const auto ancestorSteps = static_cast<std::size_t>(std::max(levelsUp, 0));
  return {.word = nodeWordIds[node],
          .leaf = node,
          .ancestor = path[depth > ancestorSteps ? depth - ancestorSteps : 0],
          .weight = nodeWeights[node]};
}

Vocabulary::Transformed Vocabulary::transform(std::span<const std::uint8_t> descriptors, int levelsUp) const {
  Transformed result;
  const std::size_t count = descriptors.size() / kDescriptorBytes;
  double sum = 0.0;
  for (std::size_t i = 0; i < count; ++i) {
    const WordHit hit = lookup(descriptors.data() + (i * kDescriptorBytes), levelsUp);
    if (hit.weight <= 0.0) {
      continue;  // a word without weight (e.g. TF-IDF of a word in every image) is left out, as DBoW2
    }
    result.bow[hit.word] += hit.weight;
    sum += hit.weight;
    result.features[hit.ancestor].push_back(static_cast<std::uint32_t>(i));
  }
  if (sum > 0.0) {
    for (auto& entry : result.bow) {
      entry.second /= sum;
    }
  }
  return result;
}
// NOLINTEND(cppcoreguidelines-pro-bounds-avoid-unchecked-container-access,cppcoreguidelines-pro-bounds-pointer-arithmetic,cppcoreguidelines-pro-bounds-constant-array-index)

double Vocabulary::score(const BowVector& lhs, const BowVector& rhs) {
  // For L1-normalized vectors: 1 - 0.5 * sum |lhs - rhs| = 0.5 * sum over the common words of
  // (|lhs| + |rhs| - |lhs - rhs|), because the words that are in only one vector contribute |lhs| (or |rhs|) to both.
  double score = 0.0;
  auto itLhs = lhs.begin();
  auto itRhs = rhs.begin();
  while (itLhs != lhs.end() && itRhs != rhs.end()) {
    if (itLhs->first == itRhs->first) {
      score += std::abs(itLhs->second) + std::abs(itRhs->second) - std::abs(itLhs->second - itRhs->second);
      ++itLhs;
      ++itRhs;
    } else if (itLhs->first < itRhs->first) {
      ++itLhs;
    } else {
      ++itRhs;
    }
  }
  return kHalf * score;
}

}  // namespace orb

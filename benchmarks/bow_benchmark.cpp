// BoW transform benchmark: 1000 descriptors (what the extractor makes per frame) through the vocabulary tree. Uses the
// real vocabulary when ORB_VOCAB_PATH names an ORBvoc.txt (or a .bin written by vocab_convert), otherwise a synthetic
// k = 10, L = 4 tree with random descriptors (10^4 words), so that the benchmark also runs in CI.
#include "bow/vocabulary.hpp"
#include "features/bow_matching.hpp"

#include <benchmark/benchmark.h>

#include <cstdint>
#include <cstdlib>
#include <filesystem>
#include <memory>
#include <optional>
#include <random>
#include <string>
#include <vector>

namespace {

constexpr int kDescriptors = 1000;

orb::Vocabulary syntheticVocabulary(int branching, int levels) {
  std::mt19937 rng(42);
  std::vector<orb::Vocabulary::NodeData> nodes;
  std::vector<orb::NodeId> previous = {0};  // nodes of the previous level
  for (int level = 1; level <= levels; ++level) {
    std::vector<orb::NodeId> current;
    for (const orb::NodeId parent : previous) {
      for (int c = 0; c < branching; ++c) {
        orb::Vocabulary::NodeData node;
        node.parent = parent;
        node.isLeaf = level == levels;
        for (auto& byte : node.descriptor) byte = static_cast<std::uint8_t>(rng() & 0xFFU);
        node.weight = node.isLeaf ? 1.0 + static_cast<double>(rng() % 100) / 50.0 : 0.0;
        nodes.push_back(node);
        current.push_back(static_cast<orb::NodeId>(nodes.size()));
      }
    }
    previous = std::move(current);
  }
  return std::move(*orb::Vocabulary::fromNodes(branching, levels, 0, 0, nodes));
}

// std::getenv is deprecated (C4996, an error here) on MSVC, so read the variable through _dupenv_s there.
std::optional<std::string> envVar(const char* name) {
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

const orb::Vocabulary& vocabulary() {
  static const orb::Vocabulary voc = [] {
    if (const auto path = envVar("ORB_VOCAB_PATH")) {
      const bool binary = std::filesystem::path(*path).extension() == ".bin";
      auto loaded = binary ? orb::Vocabulary::loadBinary(*path) : orb::Vocabulary::loadText(*path);
      if (loaded) return std::move(*loaded);
    }
    return syntheticVocabulary(10, 4);
  }();
  return voc;
}

std::vector<std::uint8_t> randomDescriptors(int count, unsigned seed) {
  std::mt19937 rng(seed);
  std::vector<std::uint8_t> out(static_cast<std::size_t>(count) * orb::kDescriptorBytes);
  for (auto& byte : out) byte = static_cast<std::uint8_t>(rng() & 0xFFU);
  return out;
}

void bmBowTransform(benchmark::State& state) {
  const auto& voc = vocabulary();
  const auto descriptors = randomDescriptors(kDescriptors, 1);
  for (auto _ : state) {
    auto result = voc.transform(descriptors, 4);
    benchmark::DoNotOptimize(result);
  }
  state.SetItemsProcessed(state.iterations() * kDescriptors);
}
BENCHMARK(bmBowTransform)->Unit(benchmark::kMillisecond);

void bmBowScore(benchmark::State& state) {
  const auto& voc = vocabulary();
  const auto a = voc.transform(randomDescriptors(kDescriptors, 1), 4).bow;
  const auto b = voc.transform(randomDescriptors(kDescriptors, 2), 4).bow;
  for (auto _ : state) benchmark::DoNotOptimize(orb::Vocabulary::score(a, b));
}
BENCHMARK(bmBowScore);

void bmSearchByBoW(benchmark::State& state) {
  const auto& voc = vocabulary();
  const int levelsUp = voc.levels() - 2;  // nodes at depth 2 (4 for the real tree)
  const auto descriptorsA = randomDescriptors(kDescriptors, 1);
  const auto descriptorsB = randomDescriptors(kDescriptors, 2);
  const auto featuresA = voc.transform(descriptorsA, levelsUp).features;
  const auto featuresB = voc.transform(descriptorsB, levelsUp).features;
  const std::vector<cv::KeyPoint> keypoints(kDescriptors);
  const orb::BowMatchSide a{.keypoints = keypoints, .descriptors = descriptorsA, .features = featuresA, .valid = {}};
  const orb::BowMatchSide b{.keypoints = keypoints, .descriptors = descriptorsB, .features = featuresB, .valid = {}};
  for (auto _ : state) {
    auto matches = orb::searchByBoW(a, b);
    benchmark::DoNotOptimize(matches);
  }
}
BENCHMARK(bmSearchByBoW)->Unit(benchmark::kMicrosecond);

}  // namespace

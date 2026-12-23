#include "bow/vocabulary.hpp"
#include "bow_test_util.hpp"

#include <gtest/gtest.h>

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <random>
#include <string>

namespace {

using namespace bowtest;

std::filesystem::path tempFile(const std::string& name) {
  return std::filesystem::temp_directory_path() / ("orb_slam2_bow_test_" + name);
}

/// Writes `nodes` in the ORBvoc.txt format (weights with 17 digits: exact round trip).
void writeText(const std::filesystem::path& path, const std::vector<orb::Vocabulary::NodeData>& nodes) {
  std::ofstream out(path);
  out << kBranching << ' ' << kLevels << " 0 0\n";
  for (const auto& n : nodes) {
    out << n.parent << ' ' << (n.isLeaf ? 1 : 0);
    for (const auto byte : n.descriptor) out << ' ' << static_cast<int>(byte);
    char weight[40];
    std::snprintf(weight, sizeof(weight), " %.17g\n", n.weight);
    out << weight;
  }
}

TEST(Vocabulary, TinyTreeShape) {
  const auto voc = tinyVocabulary();
  EXPECT_EQ(voc.branching(), 3);
  EXPECT_EQ(voc.levels(), 3);
  EXPECT_EQ(voc.nodeCount(), 40U);  // root + 3 + 9 + 27
  EXPECT_EQ(voc.wordCount(), 27U);
}

TEST(Vocabulary, EveryLeafDescriptorFindsItsOwnWord) {
  const auto voc = tinyVocabulary();
  std::mt19937 rng(1);
  for (int word = 0; word < kWords; ++word) {
    const Descriptor d = leafDescriptor(word, rng);
    const auto hit = voc.lookup(d.data(), 1);
    EXPECT_EQ(hit.word, static_cast<orb::WordId>(word));
    EXPECT_EQ(hit.leaf, static_cast<orb::NodeId>(13 + word));
    EXPECT_EQ(hit.ancestor, static_cast<orb::NodeId>(4 + word / 3));  // one level above the leaf: depth 2
    EXPECT_DOUBLE_EQ(hit.weight, wordWeight(word));
  }
}

TEST(Vocabulary, TransformBuildsNormalizedBowAndDirectIndex) {
  const auto voc = tinyVocabulary();
  std::mt19937 rng(2);
  const std::vector<int> words = {4, 4, 13, 26, 5};  // 4, 4, 5 share depth-2 node 5 (word / 3 == 1)
  const auto buffer = descriptorsOf(words, rng);
  const auto result = voc.transform(buffer, 1);

  double sum = 0.0;
  for (const auto& [word, value] : result.bow) sum += value;
  EXPECT_NEAR(sum, 1.0, 1e-12);
  ASSERT_EQ(result.bow.size(), 4U);
  const double total = 2 * wordWeight(4) + wordWeight(13) + wordWeight(26) + wordWeight(5);
  EXPECT_NEAR(result.bow.at(4), 2 * wordWeight(4) / total, 1e-12);
  EXPECT_NEAR(result.bow.at(26), wordWeight(26) / total, 1e-12);

  // levelsUp = 1: depth-2 nodes (ids 4..12, word / 3).
  ASSERT_EQ(result.features.size(), 3U);
  EXPECT_EQ(result.features.at(5), (std::vector<std::uint32_t>{0, 1, 4}));
  EXPECT_EQ(result.features.at(8), (std::vector<std::uint32_t>{2}));
  EXPECT_EQ(result.features.at(12), (std::vector<std::uint32_t>{3}));

  // levelsUp = 2: depth-1 nodes (ids 1..3, word / 9).
  const auto coarse = voc.transform(buffer, 2);
  ASSERT_EQ(coarse.features.size(), 3U);
  EXPECT_EQ(coarse.features.at(1), (std::vector<std::uint32_t>{0, 1, 4}));
  EXPECT_EQ(coarse.features.at(2), (std::vector<std::uint32_t>{2}));
  EXPECT_EQ(coarse.features.at(3), (std::vector<std::uint32_t>{3}));
  // More levels than the tree has: the root.
  EXPECT_EQ(voc.transform(buffer, 7).features.size(), 1U);
  EXPECT_EQ(voc.transform(buffer, 0).features.size(), 4U);  // the leaves themselves
}

// DBoW2 leaves a word with weight <= 0 out of the BoW vector and of the direct index.
TEST(Vocabulary, WordsWithoutWeightAreSkipped) {
  auto nodes = tinyNodes();
  nodes.at(12 + 4).weight = 0.0;  // word 4 (leaf nodes start at index 12 in file order)
  const auto voc = orb::Vocabulary::fromNodes(kBranching, kLevels, 0, 0, nodes);
  ASSERT_TRUE(voc.has_value());
  std::mt19937 rng(5);
  const std::vector<int> words = {4, 13, 4, 26};
  const auto result = voc->transform(descriptorsOf(words, rng), 1);
  EXPECT_EQ(result.bow.count(4), 0U);
  ASSERT_EQ(result.bow.size(), 2U);
  EXPECT_NEAR(result.bow.at(13) + result.bow.at(26), 1.0, 1e-12);
  EXPECT_NEAR(result.bow.at(13), wordWeight(13) / (wordWeight(13) + wordWeight(26)), 1e-12);
  // Word 4 sits under depth-2 node 5: nothing is indexed there. Features 1 and 3 are the others.
  EXPECT_EQ(result.features.count(5), 0U);
  ASSERT_EQ(result.features.size(), 2U);
  EXPECT_EQ(result.features.at(8), (std::vector<std::uint32_t>{1}));
  EXPECT_EQ(result.features.at(12), (std::vector<std::uint32_t>{3}));
}

TEST(Vocabulary, TransformOfNothingIsEmpty) {
  const auto result = tinyVocabulary().transform({}, 1);
  EXPECT_TRUE(result.bow.empty());
  EXPECT_TRUE(result.features.empty());
}

TEST(Vocabulary, SelfScoreIsOne) {
  const auto voc = tinyVocabulary();
  std::mt19937 rng(3);
  std::vector<int> words;
  for (int i = 0; i < 100; ++i) words.push_back(static_cast<int>(rng() % kWords));
  const auto bow = voc.transform(descriptorsOf(words, rng), 1).bow;
  EXPECT_NEAR(orb::Vocabulary::score(bow, bow), 1.0, 1e-12);
}

TEST(Vocabulary, ScoreOfKnownVectors) {
  const orb::BowVector a = {{0, 0.5}, {1, 0.5}};
  const orb::BowVector b = {{0, 0.5}, {2, 0.5}};
  const orb::BowVector c = {{7, 1.0}};
  EXPECT_NEAR(orb::Vocabulary::score(a, b), 0.5, 1e-12);
  EXPECT_NEAR(orb::Vocabulary::score(a, c), 0.0, 1e-12);
  EXPECT_NEAR(orb::Vocabulary::score(a, b), orb::Vocabulary::score(b, a), 1e-15);
  // The shortcut agrees with the definition 1 - 0.5 * |a - b|_1.
  const orb::BowVector d = {{0, 0.7}, {1, 0.1}, {3, 0.2}};
  EXPECT_NEAR(orb::Vocabulary::score(a, d), 1.0 - 0.5 * (0.2 + 0.4 + 0.2), 1e-12);
}

TEST(Vocabulary, TextAndBinaryRoundTrip) {
  const auto nodes = tinyNodes();
  const auto textPath = tempFile("tiny.txt");
  const auto binPath = tempFile("tiny.bin");
  writeText(textPath, nodes);

  const auto fromText = orb::Vocabulary::loadText(textPath);
  ASSERT_TRUE(fromText.has_value()) << fromText.error().message;
  ASSERT_TRUE(fromText->saveBinary(binPath).has_value());
  const auto fromBinary = orb::Vocabulary::loadBinary(binPath);
  ASSERT_TRUE(fromBinary.has_value()) << fromBinary.error().message;
  const auto direct = tinyVocabulary();

  for (const orb::Vocabulary* voc : {&*fromText, &*fromBinary}) {
    EXPECT_EQ(voc->branching(), 3);
    EXPECT_EQ(voc->levels(), 3);
    EXPECT_EQ(voc->nodeCount(), direct.nodeCount());
    EXPECT_EQ(voc->wordCount(), direct.wordCount());
  }
  std::mt19937 rng(4);
  std::vector<int> words;
  for (int i = 0; i < 200; ++i) words.push_back(static_cast<int>(rng() % kWords));
  const auto buffer = descriptorsOf(words, rng);
  const auto expected = direct.transform(buffer, 1);
  for (const orb::Vocabulary* voc : {&*fromText, &*fromBinary}) {
    const auto got = voc->transform(buffer, 1);
    EXPECT_EQ(got.bow, expected.bow);
    EXPECT_EQ(got.features, expected.features);
  }
  // `load` picks the format from the file content, not from the extension.
  for (const auto& path : {textPath, binPath}) {
    const auto loaded = orb::Vocabulary::load(path);
    ASSERT_TRUE(loaded.has_value()) << loaded.error().message;
    EXPECT_EQ(loaded->nodeCount(), direct.nodeCount());
  }
  EXPECT_EQ(orb::Vocabulary::load(tempFile("missing.bin")).error().kind, orb::VocabularyErrorKind::fileNotOpen);
  std::filesystem::remove(textPath);
  std::filesystem::remove(binPath);
}

TEST(Vocabulary, LoadErrors) {
  const auto missing = orb::Vocabulary::loadText(tempFile("does_not_exist.txt"));
  ASSERT_FALSE(missing.has_value());
  EXPECT_EQ(missing.error().kind, orb::VocabularyErrorKind::fileNotOpen);

  const auto badText = tempFile("bad.txt");
  {
    std::ofstream(badText) << "3 3 0 0\n0 1 1 2 3\n";  // too few descriptor bytes
  }
  const auto parsed = orb::Vocabulary::loadText(badText);
  ASSERT_FALSE(parsed.has_value());
  EXPECT_EQ(parsed.error().kind, orb::VocabularyErrorKind::parseError);
  std::filesystem::remove(badText);

  const auto garbage = tempFile("garbage.bin");
  {
    std::ofstream(garbage, std::ios::binary) << "this is not a vocabulary, but it is longer than the header is";
  }
  EXPECT_FALSE(orb::Vocabulary::loadBinary(garbage).has_value());
  std::filesystem::remove(garbage);
}

TEST(Vocabulary, RejectsBrokenTrees) {
  auto nodes = tinyNodes();
  nodes[0].parent = 5;  // parent after child
  EXPECT_FALSE(orb::Vocabulary::fromNodes(3, 3, 0, 0, nodes).has_value());

  nodes = tinyNodes();
  nodes[3].isLeaf = true;  // node 4 becomes a leaf, but it has children
  EXPECT_FALSE(orb::Vocabulary::fromNodes(3, 3, 0, 0, nodes).has_value());

  nodes = tinyNodes();
  nodes.resize(12);  // depth-2 nodes without any leaf below
  EXPECT_FALSE(orb::Vocabulary::fromNodes(3, 3, 0, 0, nodes).has_value());

  EXPECT_FALSE(orb::Vocabulary::fromNodes(3, 3, 0, 0, {}).has_value());
}

// Needs the real ORBvoc.txt: ORB_VOCAB_PATH=/path/to/ORBvoc.txt ctest -R RealVocabulary
TEST(Vocabulary, RealVocabularyLoadsAndSelfScoreIsOne) {
  const char* path = std::getenv("ORB_VOCAB_PATH");
  if (path == nullptr) GTEST_SKIP() << "ORB_VOCAB_PATH is not set";
  const auto voc = orb::Vocabulary::loadText(path);
  ASSERT_TRUE(voc.has_value()) << voc.error().message;
  EXPECT_EQ(voc->branching(), 10);
  EXPECT_EQ(voc->levels(), 6);
  EXPECT_GT(voc->wordCount(), 900000U);

  std::mt19937 rng(5);
  std::vector<std::uint8_t> descriptors(500 * orb::kDescriptorBytes);
  for (auto& byte : descriptors) byte = static_cast<std::uint8_t>(rng() & 0xFFU);
  const auto result = voc->transform(descriptors, 4);
  EXPECT_NEAR(orb::Vocabulary::score(result.bow, result.bow), 1.0, 1e-9);
  std::size_t indexed = 0;
  for (const auto& [node, indices] : result.features) indexed += indices.size();
  EXPECT_EQ(indexed, 500U);
}

}  // namespace

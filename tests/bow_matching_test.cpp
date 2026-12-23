#include "features/bow_matching.hpp"

#include "bow/vocabulary.hpp"
#include "bow_test_util.hpp"

#include <gtest/gtest.h>
#include <opencv2/core.hpp>

#include <algorithm>
#include <map>
#include <numeric>
#include <random>
#include <vector>

namespace {

using namespace bowtest;

/// A set of keypoints with descriptors and the direct index, built through the tiny vocabulary.
struct Side {
  std::vector<cv::KeyPoint> keypoints;
  std::vector<std::uint8_t> descriptors;
  orb::FeatureVector features;

  [[nodiscard]] orb::BowMatchSide view(std::span<const std::uint8_t> valid = {}) const {
    return {.keypoints = keypoints, .descriptors = descriptors, .features = features, .valid = valid};
  }
};

Side makeSide(const orb::Vocabulary& voc, const std::vector<Descriptor>& descriptors) {
  Side side;
  for (const auto& d : descriptors) side.descriptors.insert(side.descriptors.end(), d.begin(), d.end());
  side.keypoints.resize(descriptors.size());
  side.features = voc.transform(side.descriptors, 1).features;
  return side;
}

Descriptor flipTailBits(Descriptor d, int nBits) {
  for (int bit = 0; bit < nBits; ++bit)
    d[static_cast<std::size_t>(24 + bit / 8)] ^= static_cast<std::uint8_t>(1U << (bit % 8));
  return d;
}

/// Side A: 30 keypoints in random leaves. Side B: A's descriptors in a random order with 3 flipped bits, plus 5
/// unrelated ones. `truth[i]` = index in B of A's keypoint i.
struct Scene {
  orb::Vocabulary voc = tinyVocabulary();
  Side a;
  Side b;
  std::vector<std::uint32_t> truth;

  Scene() {
    std::mt19937 rng(7);
    std::vector<Descriptor> da;
    for (int i = 0; i < 30; ++i) da.push_back(leafDescriptor(static_cast<int>(rng() % kWords), rng));
    std::vector<std::uint32_t> order(da.size());
    std::iota(order.begin(), order.end(), 0U);
    std::shuffle(order.begin(), order.end(), rng);
    std::vector<Descriptor> db;
    truth.assign(da.size(), 0);
    for (std::size_t k = 0; k < order.size(); ++k) {
      db.push_back(flipTailBits(da[order[k]], 3));
      truth[order[k]] = static_cast<std::uint32_t>(k);
    }
    for (int i = 0; i < 5; ++i) db.push_back(leafDescriptor(static_cast<int>(rng() % kWords), rng));
    a = makeSide(voc, da);
    b = makeSide(voc, db);
  }
};

TEST(SearchByBoW, FindsTheKnownMatchSet) {
  Scene s;
  const auto matches = orb::searchByBoW(s.a.view(), s.b.view());
  ASSERT_EQ(matches.size(), 30U);
  for (const auto& m : matches) {
    EXPECT_EQ(m.second, s.truth[m.first]);
    EXPECT_EQ(m.distance, 3);
  }
  EXPECT_TRUE(std::is_sorted(matches.begin(), matches.end(), [](auto& x, auto& y) { return x.first < y.first; }));
}

TEST(SearchByBoW, OnlyComparesDescriptorsUnderTheSameNode) {
  Scene s;
  // Move B's direct index so that no node is shared with A: nothing can match even though the descriptors are equal.
  orb::FeatureVector shifted;
  for (const auto& [node, indices] : s.b.features) shifted[node + 100] = indices;
  const orb::BowMatchSide bSide{
      .keypoints = s.b.keypoints, .descriptors = s.b.descriptors, .features = shifted, .valid = {}};
  EXPECT_TRUE(orb::searchByBoW(s.a.view(), bSide).empty());
}

TEST(SearchByBoW, ValidFlagsRestrictBothSides) {
  Scene s;
  std::vector<std::uint8_t> validA(s.a.keypoints.size(), 1);
  std::vector<std::uint8_t> validB(s.b.keypoints.size(), 1);
  validA[0] = 0;
  validB[s.truth[1]] = 0;
  const auto matches = orb::searchByBoW(s.a.view(validA), s.b.view(validB));
  EXPECT_EQ(matches.size(), 28U);
  for (const auto& m : matches) {
    EXPECT_NE(m.first, 0U);
    EXPECT_NE(m.first, 1U);
  }
}

TEST(SearchByBoW, RatioAndDistanceLimits) {
  std::mt19937 rng(8);
  const auto voc = tinyVocabulary();
  const Descriptor base = leafDescriptor(3, rng);
  // B holds two near-identical candidates: the best is not clearly better than the second -> ratio test rejects.
  const Side a = makeSide(voc, {base});
  const Side ambiguous = makeSide(voc, {flipTailBits(base, 4), flipTailBits(base, 6)});
  EXPECT_TRUE(orb::searchByBoW(a.view(), ambiguous.view()).empty());
  EXPECT_EQ(orb::searchByBoW(a.view(), ambiguous.view(), {.nnRatio = 0.9F}).size(), 1U);

  // A single candidate passes the ratio test but not the distance limit.
  const Side far = makeSide(voc, {flipTailBits(base, 60)});
  EXPECT_TRUE(orb::searchByBoW(a.view(), far.view()).empty());
  EXPECT_EQ(orb::searchByBoW(a.view(), far.view(), {.maxDescriptorDistance = 60}).size(), 1U);
}

TEST(SearchByBoW, ResultIsOneToOne) {
  std::mt19937 rng(9);
  const auto voc = tinyVocabulary();
  const Descriptor base = leafDescriptor(10, rng);
  const Side a = makeSide(voc, {flipTailBits(base, 2), base});  // both want the single keypoint of B
  const Side b = makeSide(voc, {flipTailBits(base, 4)});
  const auto matches = orb::searchByBoW(a.view(), b.view());
  ASSERT_EQ(matches.size(), 1U);
  EXPECT_EQ(matches[0].first, 0U);  // distance 2 beats distance 4
  EXPECT_EQ(matches[0].distance, 2);
  EXPECT_EQ(matches[0].second, 0U);
}

TEST(SearchByBoW, OrientationHistogramDropsTheOutlier) {
  Scene s;
  for (std::size_t i = 0; i < s.a.keypoints.size(); ++i) {
    s.a.keypoints[i].angle = 40.0F;
    s.b.keypoints[s.truth[i]].angle = 10.0F;  // all rotated by 30 degrees ...
  }
  s.b.keypoints[s.truth[5]].angle = 220.0F;  // ... except one
  const auto filtered = orb::searchByBoW(s.a.view(), s.b.view());
  EXPECT_EQ(filtered.size(), 29U);
  EXPECT_TRUE(std::none_of(filtered.begin(), filtered.end(), [](const auto& m) { return m.first == 5U; }));
  EXPECT_EQ(orb::searchByBoW(s.a.view(), s.b.view(), {.checkOrientation = false}).size(), 30U);
}

}  // namespace

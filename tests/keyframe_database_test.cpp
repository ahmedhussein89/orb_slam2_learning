#include "map/keyframe_database.hpp"

#include "bow/vocabulary.hpp"
#include "map/map.hpp"

#include <gtest/gtest.h>
#include <opencv2/core.hpp>

#include <Eigen/Core>
#include <cstdint>
#include <set>
#include <vector>

namespace {

constexpr int kKeypoints = 20;

/// L1-normalized bag of words with equal weights.
orb::BowVector bowOf(const std::vector<orb::WordId>& words) {
  orb::BowVector bow;
  for (const orb::WordId word : words) bow[word] = 1.0 / static_cast<double>(words.size());
  return bow;
}

/// A keyframe with `kKeypoints` keypoints (enough to share points with another one), the bag of words `words`.
orb::KeyFrameId addKeyFrame(orb::Map& map, const std::vector<orb::WordId>& words) {
  orb::KeyFrame keyFrame;
  keyFrame.descriptors = cv::Mat(kKeypoints, orb::kDescriptorBytes, CV_8UC1, cv::Scalar(0));
  keyFrame.keypoints.resize(kKeypoints);
  keyFrame.uRight.assign(kKeypoints, -1.0F);
  keyFrame.depth.assign(kKeypoints, -1.0F);
  const orb::KeyFrameId id = map.addKeyFrame(std::move(keyFrame));
  EXPECT_TRUE(map.setKeyFrameBow(id, bowOf(words), {}));
  return id;
}

/// Makes `a` and `b` covisible: 20 points seen by both (the weight reaches `Map::kMinCovisibilityWeight`).
void link(orb::Map& map, orb::KeyFrameId a, orb::KeyFrameId b) {
  for (std::uint32_t keypoint = 0; keypoint < kKeypoints; ++keypoint) {
    const orb::MapPointId point = map.addMapPoint(Eigen::Vector3d(0, 0, 2), a, keypoint);
    ASSERT_TRUE(point.valid());
    ASSERT_TRUE(map.addObservation(point, b, keypoint));
  }
  map.updateCovisibility(a);
  map.updateCovisibility(b);
}

std::vector<orb::WordId> range(orb::WordId first, orb::WordId last) {
  std::vector<orb::WordId> words;
  for (orb::WordId word = first; word <= last; ++word) words.push_back(word);
  return words;
}

/// Query words 0..9. A has all of them, B and E nine (score 0.9), D only eight (not more than 0.8 * 10).
struct Scene {
  orb::Map map;
  orb::KeyFrameId a = addKeyFrame(map, range(0, 9));
  orb::KeyFrameId b = addKeyFrame(map, {0, 1, 2, 3, 4, 5, 6, 7, 8, 10});
  orb::KeyFrameId d = addKeyFrame(map, {0, 1, 2, 3, 4, 5, 6, 7, 20, 21});
  orb::KeyFrameId e = addKeyFrame(map, {0, 1, 2, 3, 4, 5, 6, 7, 8, 30});
  orb::BowVector query = bowOf(range(0, 9));
};

}  // namespace

TEST(KeyFrameDatabase, InvertedIndexListsTheKeyFramesOfEachWord) {
  Scene scene;
  const orb::KeyFrameDatabase& database = scene.map.keyFrameDatabase();
  EXPECT_EQ(database.size(), 4U);
  const std::vector<orb::KeyFrameId> withWord8 = {scene.a, scene.b, scene.e};
  EXPECT_EQ(std::vector<orb::KeyFrameId>(database.keyFramesWithWord(8).begin(), database.keyFramesWithWord(8).end()),
            withWord8);
  EXPECT_EQ(database.keyFramesWithWord(30).size(), 1U);
  EXPECT_TRUE(database.keyFramesWithWord(999).empty());
  EXPECT_TRUE(scene.map.invariantViolations().empty());
}

TEST(KeyFrameDatabase, ErasingOrReplacingAKeyFrameUpdatesTheIndex) {
  Scene scene;
  EXPECT_TRUE(scene.map.eraseKeyFrame(scene.e));  // the map erases it from the database too
  const orb::KeyFrameDatabase& database = scene.map.keyFrameDatabase();
  EXPECT_FALSE(database.contains(scene.e));
  EXPECT_TRUE(database.keyFramesWithWord(30).empty());
  EXPECT_EQ(database.keyFramesWithWord(8).size(), 2U);

  // A new bag of words replaces the old entry.
  EXPECT_TRUE(scene.map.setKeyFrameBow(scene.b, bowOf({40, 41}), {}));
  EXPECT_TRUE(database.keyFramesWithWord(10).empty());
  EXPECT_EQ(database.keyFramesWithWord(40).size(), 1U);
  EXPECT_EQ(database.size(), 3U);

  // A stale ID cannot be indexed.
  EXPECT_FALSE(scene.map.setKeyFrameBow(scene.e, bowOf({1}), {}));
  EXPECT_FALSE(database.contains(scene.e));
  EXPECT_TRUE(scene.map.invariantViolations().empty());

  scene.map.clear();
  EXPECT_EQ(database.size(), 0U);
}

TEST(KeyFrameDatabase, RelocalizationNeedsMoreThanEightyPercentOfTheBestSharedWords) {
  Scene scene;
  const auto candidates = scene.map.keyFrameDatabase().detectRelocalizationCandidates(scene.map, scene.query);
  ASSERT_FALSE(candidates.empty());
  EXPECT_EQ(candidates.front(), scene.a);                              // best score first
  for (const orb::KeyFrameId id : candidates) EXPECT_NE(id, scene.d);  // 8 of 10 shared words: not more than 8
}

TEST(KeyFrameDatabase, SeparateKeyFramesAreAllCandidatesAndTheBestScoreComesFirst) {
  Scene scene;
  const auto candidates = scene.map.keyFrameDatabase().detectRelocalizationCandidates(scene.map, scene.query);
  EXPECT_EQ(candidates, (std::vector<orb::KeyFrameId>{scene.a, scene.b, scene.e}));  // scores 1.0, 0.9, 0.9
}

TEST(KeyFrameDatabase, CovisibleKeyFramesFormOneGroupThatBeatsALoneKeyFrame) {
  Scene scene;
  link(scene.map, scene.a, scene.b);
  // Group A+B scores 1.0 + 0.9 = 1.9, E alone 0.9 < 0.75 * 1.9: only the group's best member is returned.
  const auto candidates = scene.map.keyFrameDatabase().detectRelocalizationCandidates(scene.map, scene.query);
  EXPECT_EQ(candidates, (std::vector<orb::KeyFrameId>{scene.a}));
}

TEST(KeyFrameDatabase, GroupRepresentativeIsTheBestScoringMember) {
  Scene scene;
  link(scene.map, scene.a, scene.b);
  // A query that matches B better than A: the group is still one candidate, B.
  const auto candidates =
      scene.map.keyFrameDatabase().detectRelocalizationCandidates(scene.map, bowOf({0, 1, 2, 3, 4, 5, 6, 7, 8, 10}));
  ASSERT_FALSE(candidates.empty());
  EXPECT_EQ(candidates.front(), scene.b);
}

TEST(KeyFrameDatabase, ErasedKeyFramesAreNeverCandidates) {
  Scene scene;
  scene.map.eraseKeyFrame(scene.a);
  const auto candidates = scene.map.keyFrameDatabase().detectRelocalizationCandidates(scene.map, scene.query);
  // Without A the best keyframe shares 9 words, so D (8 words, score 0.8) now passes the 80 % rule.
  EXPECT_EQ(candidates, (std::vector<orb::KeyFrameId>{scene.b, scene.e, scene.d}));
}

TEST(KeyFrameDatabase, NoSharedWordMeansNoCandidate) {
  Scene scene;
  EXPECT_TRUE(scene.map.keyFrameDatabase().detectRelocalizationCandidates(scene.map, bowOf({500, 501})).empty());
  EXPECT_TRUE(scene.map.keyFrameDatabase().detectRelocalizationCandidates(scene.map, {}).empty());
}

TEST(KeyFrameDatabase, LoopCandidatesSkipTheQueryAndItsConnectedKeyFramesAndNeedTheMinimumScore) {
  Scene scene;
  const orb::KeyFrameDatabase& database = scene.map.keyFrameDatabase();
  // The query is A (words 0..9); its neighbor B is excluded; E (0.9) remains.
  EXPECT_EQ(database.detectLoopCandidates(scene.map, scene.a, 0.8, {scene.b}), (std::vector<orb::KeyFrameId>{scene.e}));
  // Nothing scores 0.95 or more apart from the query itself.
  EXPECT_TRUE(database.detectLoopCandidates(scene.map, scene.a, 0.95, {scene.b}).empty());
  // Without the exclusion B is a candidate too.
  EXPECT_EQ(database.detectLoopCandidates(scene.map, scene.a, 0.8, {}),
            (std::vector<orb::KeyFrameId>{scene.b, scene.e}));
  // A stale query gives nothing.
  scene.map.eraseKeyFrame(scene.d);
  EXPECT_TRUE(database.detectLoopCandidates(scene.map, scene.d, 0.0, {}).empty());
}

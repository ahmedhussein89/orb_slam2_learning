// LoopConsistency: the 3-keyframe consistency check on plain integer ids and on map KeyFrameIds.
#include "loop/loop_consistency.hpp"

#include "map/keyframe.hpp"

#include <gtest/gtest.h>

#include <vector>

namespace orb::loop {
namespace {

using Cand = LoopCandidate<int>;

std::vector<int> run(LoopConsistency<int>& lc, const std::vector<Cand>& candidates) { return lc.update(candidates); }

TEST(LoopConsistency, AcceptsAfterThresholdSuccessiveOverlaps) {
  LoopConsistency<int> lc;                                         // threshold 3: counts 0, 1, 2, 3
  EXPECT_TRUE(run(lc, {{.id = 10, .group = {11, 12}}}).empty());   // new group, count 0
  EXPECT_TRUE(run(lc, {{.id = 11, .group = {12, 13}}}).empty());   // 1
  EXPECT_TRUE(run(lc, {{.id = 12, .group = {13, 14}}}).empty());   // 2
  const auto accepted = run(lc, {{.id = 13, .group = {14, 15}}});  // 3
  ASSERT_EQ(accepted.size(), 1U);
  EXPECT_EQ(accepted.front(), 13);
}

TEST(LoopConsistency, BreakingTheChainResetsTheCount) {
  LoopConsistency<int> lc;
  run(lc, {{.id = 1, .group = {2}}});
  run(lc, {{.id = 2, .group = {3}}});
  run(lc, {{.id = 3, .group = {4}}});
  // Disjoint group: starts over at 0 instead of being accepted.
  EXPECT_TRUE(run(lc, {{.id = 100, .group = {101}}}).empty());
  EXPECT_TRUE(run(lc, {{.id = 101, .group = {102}}}).empty());
  EXPECT_TRUE(run(lc, {{.id = 102, .group = {103}}}).empty());
  EXPECT_EQ(run(lc, {{.id = 103, .group = {104}}}), std::vector<int>{103});
}

TEST(LoopConsistency, EmptyQueryClearsHistory) {
  LoopConsistency<int> lc;
  run(lc, {{.id = 1, .group = {2}}});
  run(lc, {{.id = 2, .group = {3}}});
  EXPECT_TRUE(run(lc, {}).empty());
  EXPECT_EQ(lc.numGroups(), 0U);
  run(lc, {{.id = 3, .group = {4}}});  // restarts at 0
  run(lc, {{.id = 4, .group = {5}}});
  EXPECT_TRUE(run(lc, {{.id = 5, .group = {6}}}).empty());
}

TEST(LoopConsistency, OnlyConsistentCandidateIsAccepted) {
  LoopConsistency<int> lc;
  const std::vector<Cand> both{{.id = 1, .group = {2}}, {.id = 50, .group = {51}}};
  run(lc, both);
  run(lc, both);
  run(lc, both);
  // Candidate 1 continues; candidate 60 is unrelated to anything seen.
  const auto accepted = run(lc, {{.id = 1, .group = {2}}, {.id = 60, .group = {61}}});
  EXPECT_EQ(accepted, std::vector<int>{1});
}

TEST(LoopConsistency, CandidateIsAcceptedOnce) {
  LoopConsistency<int> lc;
  // Two previous groups that the candidate overlaps; both would reach the threshold.
  const std::vector<Cand> two{{.id = 1, .group = {}}, {.id = 2, .group = {}}};
  run(lc, two);
  run(lc, two);
  run(lc, two);
  const auto accepted = run(lc, {{.id = 7, .group = {1, 2}}});
  EXPECT_EQ(accepted, std::vector<int>{7});
}

TEST(LoopConsistency, CustomThresholdAndKeyFrameIds) {
  LoopConsistency<KeyFrameId> lc(1);
  const KeyFrameId a{.index = 1, .generation = 1};
  const KeyFrameId b{.index = 2, .generation = 1};
  using KfCand = LoopCandidate<KeyFrameId>;
  EXPECT_TRUE(lc.update(std::vector<KfCand>{{.id = a, .group = {b}}}).empty());
  const auto accepted = lc.update(std::vector<KfCand>{{.id = b, .group = {a}}});
  ASSERT_EQ(accepted.size(), 1U);
  EXPECT_EQ(accepted.front(), b);
}

}  // namespace
}  // namespace orb::loop

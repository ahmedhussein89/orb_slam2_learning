#include "viewer/replay_source.hpp"

#include <gtest/gtest.h>

#include <cstddef>
#include <vector>

namespace {

orb::viewer::ReplaySource makeSource(std::size_t n) {
  std::vector<orb::viewer::ReplayFrame> frames(n);
  for (std::size_t i = 0; i < n; ++i) {
    frames[i].stats.frameIndex = i;
    frames[i].stats.keypoints = static_cast<int>(100 + i);
  }
  return orb::viewer::ReplaySource(std::move(frames));
}

}  // namespace

TEST(ReplaySource, SeekGivesTheRecordAndClampsAtTheEnds) {
  auto source = makeSource(10);
  EXPECT_EQ(source.seek(4), 4U);
  EXPECT_EQ(source.current().stats.frameIndex, 4U);
  EXPECT_EQ(source.current().stats.keypoints, 104);
  EXPECT_EQ(source.seek(999), 9U);
  EXPECT_EQ(source.current().stats.frameIndex, 9U);
  EXPECT_EQ(source.seek(0), 0U);
}

TEST(ReplaySource, StepGoesBackwardsAndClamps) {
  auto source = makeSource(10);
  source.seek(5);
  EXPECT_EQ(source.step(-2), 3U);
  EXPECT_EQ(source.step(1), 4U);
  EXPECT_EQ(source.step(-100), 0U);
  EXPECT_EQ(source.step(100), 9U);
  EXPECT_EQ(source.step(std::ptrdiff_t{-1} * static_cast<std::ptrdiff_t>(1) << 40), 0U);
}

TEST(ReplaySource, PlayAdvancesByTimeAndStopsAtTheLastFrame) {
  auto source = makeSource(5);
  source.setFps(10.0);
  EXPECT_FALSE(source.advance(1.0));  // not playing
  source.setPlaying(true);
  EXPECT_TRUE(source.advance(0.25));  // 2.5 frames -> 2, carry 0.5
  EXPECT_EQ(source.index(), 2U);
  EXPECT_TRUE(source.advance(0.1));  // 0.5 + 1.0 -> 1 frame
  EXPECT_EQ(source.index(), 3U);
  EXPECT_TRUE(source.advance(10.0));
  EXPECT_EQ(source.index(), 4U);
  EXPECT_FALSE(source.playing());
  source.togglePlaying();  // at the end: restarts
  EXPECT_EQ(source.index(), 0U);
  EXPECT_TRUE(source.playing());
}

TEST(ReplaySource, EmptySourceIsSafe) {
  auto source = makeSource(0);
  EXPECT_TRUE(source.empty());
  EXPECT_EQ(source.seek(3), 0U);
  EXPECT_EQ(source.step(-1), 0U);
  source.setPlaying(true);
  EXPECT_FALSE(source.playing());
}

#include "viewer/stats_history.hpp"

#include <gtest/gtest.h>

#include <cstddef>

namespace {

using orb::viewer::FrameStats;
using orb::viewer::RingBuffer;
using orb::viewer::StatsHistory;

TEST(RingBuffer, EmptyHasNoValues) {
  const RingBuffer ring(4);
  EXPECT_TRUE(ring.empty());
  EXPECT_EQ(ring.size(), 0U);
  EXPECT_EQ(ring.latest(), 0.0F);
  EXPECT_EQ(ring.maxValue(), 0.0F);
  EXPECT_EQ(ring.offset(), 0U);
}

TEST(RingBuffer, FillsInOrderBeforeWrapping) {
  RingBuffer ring(4);
  ring.push(1.0F);
  ring.push(2.0F);
  ring.push(3.0F);
  EXPECT_EQ(ring.size(), 3U);
  EXPECT_EQ(ring.offset(), 0U);
  EXPECT_EQ(ring.at(0), 1.0F);
  EXPECT_EQ(ring.at(2), 3.0F);
  EXPECT_EQ(ring.latest(), 3.0F);
  EXPECT_EQ(ring.maxValue(), 3.0F);
}

TEST(RingBuffer, OverwritesOldestWhenFull) {
  RingBuffer ring(3);
  for (int i = 1; i <= 5; ++i) ring.push(static_cast<float>(i));  // keeps 3, 4, 5
  EXPECT_EQ(ring.size(), 3U);
  EXPECT_EQ(ring.capacity(), 3U);
  EXPECT_EQ(ring.at(0), 3.0F);
  EXPECT_EQ(ring.at(1), 4.0F);
  EXPECT_EQ(ring.at(2), 5.0F);
  EXPECT_EQ(ring.latest(), 5.0F);
  // PlotLines reads raw()[(offset + i) % size]: the same order as at().
  for (std::size_t i = 0; i < ring.size(); ++i) {
    EXPECT_EQ(ring.raw()[(ring.offset() + i) % ring.size()], ring.at(i));
  }
}

TEST(RingBuffer, MaxIgnoresOverwrittenValues) {
  RingBuffer ring(2);
  ring.push(100.0F);
  ring.push(1.0F);
  ring.push(2.0F);  // 100 is gone
  EXPECT_EQ(ring.maxValue(), 2.0F);
}

TEST(RingBuffer, ZeroCapacityIsOne) {
  RingBuffer ring(0);
  ring.push(7.0F);
  ring.push(8.0F);
  EXPECT_EQ(ring.size(), 1U);
  EXPECT_EQ(ring.latest(), 8.0F);
}

TEST(StatsHistory, AddFillsEverySeries) {
  StatsHistory history(8);
  history.add(
      {.keypoints = 900, .stereoMatches = 400, .mapMatches = 300, .inliers = 250, .buildMs = 30.0, .trackMs = 12.5});
  EXPECT_EQ(history.keypoints.latest(), 900.0F);
  EXPECT_EQ(history.stereoMatches.latest(), 400.0F);
  EXPECT_EQ(history.mapMatches.latest(), 300.0F);
  EXPECT_EQ(history.inliers.latest(), 250.0F);
  EXPECT_EQ(history.buildMs.latest(), 30.0F);
  EXPECT_EQ(history.trackMs.latest(), 12.5F);
  EXPECT_EQ(history.frameMs.latest(), 42.5F);
}

}  // namespace

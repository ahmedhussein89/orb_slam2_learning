#include "viewer/plot_stats.hpp"
#include "viewer/stats_history.hpp"

#include <gtest/gtest.h>

#include <cstddef>

namespace {

using orb::viewer::FrameStats;
using orb::viewer::RingBuffer;
using orb::viewer::StatsHistory;
using orb::viewer::TrackStatus;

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

TEST(RingBuffer, MinAndAverageOfTheKeptValues) {
  RingBuffer ring(3);
  EXPECT_EQ(ring.minValue(), 0.0F);
  EXPECT_EQ(ring.averageValue(), 0.0F);
  for (const float v : {100.0F, 4.0F, 8.0F, 12.0F}) ring.push(v);  // keeps 4, 8, 12
  EXPECT_EQ(ring.minValue(), 4.0F);
  EXPECT_FLOAT_EQ(ring.averageValue(), 8.0F);
  EXPECT_EQ(ring.maxValue(), 12.0F);
}

TEST(StatsHistory, KeepsTheTrackerStatusPerFrame) {
  StatsHistory history(3);
  history.add({.status = TrackStatus::notInitialized});
  history.add({.status = TrackStatus::ok});
  history.add({.status = TrackStatus::lost});
  EXPECT_EQ(history.statusAt(0), TrackStatus::notInitialized);
  EXPECT_EQ(history.statusAt(1), TrackStatus::ok);
  EXPECT_EQ(history.statusAt(2), TrackStatus::lost);
  history.add({.status = TrackStatus::ok});  // the oldest one is overwritten
  EXPECT_EQ(history.statusAt(0), TrackStatus::ok);
  EXPECT_EQ(history.statusAt(1), TrackStatus::lost);
  EXPECT_EQ(history.statusAt(2), TrackStatus::ok);
  EXPECT_EQ(history.status.size(), history.frameMs.size());  // same indexing as the plotted series
}

TEST(PlotStats, NiceCeilSteps) {
  using orb::viewer::niceCeil;
  EXPECT_DOUBLE_EQ(niceCeil(0.0), 1.0);
  EXPECT_DOUBLE_EQ(niceCeil(-3.0), 1.0);
  EXPECT_DOUBLE_EQ(niceCeil(1.0), 1.0);
  EXPECT_DOUBLE_EQ(niceCeil(1.2), 2.0);
  EXPECT_DOUBLE_EQ(niceCeil(2.0), 2.0);
  EXPECT_DOUBLE_EQ(niceCeil(3.0), 5.0);
  EXPECT_DOUBLE_EQ(niceCeil(5.1), 10.0);
  EXPECT_DOUBLE_EQ(niceCeil(77.0), 100.0);
  EXPECT_DOUBLE_EQ(niceCeil(0.03), 0.05);
}

TEST(PlotStats, YMaxShowsDataAndThresholdWithRoom) {
  using orb::viewer::plotYMax;
  EXPECT_FLOAT_EQ(plotYMax(0.0F, 100.0F), 200.0F);  // 110 -> 200: the 100 line is not at the very top
  EXPECT_FLOAT_EQ(plotYMax(480.0F, 100.0F), 1000.0F);
  EXPECT_FLOAT_EQ(plotYMax(30.0F, 50.0F), 100.0F);
  EXPECT_FLOAT_EQ(plotYMax(30.0F, 0.0F), 50.0F);
  EXPECT_GE(plotYMax(123.0F, 50.0F), 123.0F);  // never clips the data
}

}  // namespace

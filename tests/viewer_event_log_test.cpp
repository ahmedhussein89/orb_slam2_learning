#include "viewer/event_log.hpp"
#include "viewer/status_model.hpp"

#include <gtest/gtest.h>

#include <cstddef>
#include <cstdint>

namespace {

using orb::viewer::EventKind;
using orb::viewer::EventLog;
using orb::viewer::FrameStats;
using orb::viewer::FrameStatsCache;
using orb::viewer::RateMeter;
using orb::viewer::StatusModel;
using orb::viewer::TrackStatus;

constexpr std::int64_t kStartNs = 1'403'636'579'763'555'584;
constexpr std::int64_t kPeriodNs = 50'000'000;

FrameStats frame(std::size_t index, TrackStatus status) {
  return {
      .frameIndex = index, .timestampNs = kStartNs + static_cast<std::int64_t>(index) * kPeriodNs, .status = status};
}

TEST(EventLog, StartsEmpty) {
  const EventLog log;
  EXPECT_TRUE(log.events().empty());
  EXPECT_TRUE(log.lostSpans().empty());
  EXPECT_FALSE(log.statsSeen());
  EXPECT_EQ(log.secondsAt(kStartNs), 0.0);
}

TEST(EventLog, InitializedOnceOnTheFirstOk) {
  EventLog log;
  log.feed(frame(0, TrackStatus::notInitialized));
  log.feed(frame(1, TrackStatus::notInitialized));
  EXPECT_TRUE(log.events().empty());
  log.feed(frame(2, TrackStatus::ok));
  log.feed(frame(3, TrackStatus::ok));
  ASSERT_EQ(log.events().size(), 1U);
  EXPECT_EQ(log.events()[0].kind, EventKind::initialized);
  EXPECT_EQ(log.events()[0].frameIndex, 2U);
  EXPECT_DOUBLE_EQ(log.events()[0].seconds, 0.1);
  EXPECT_TRUE(log.statsSeen());
}

TEST(EventLog, LostThenRecoveredMakesOneSpan) {
  EventLog log;
  log.feed(frame(0, TrackStatus::ok));
  log.feed(frame(1, TrackStatus::lost));
  log.feed(frame(2, TrackStatus::lost));
  log.feed(frame(3, TrackStatus::lost));
  ASSERT_EQ(log.lostSpans().size(), 1U);
  EXPECT_TRUE(log.lostSpans()[0].open);
  EXPECT_EQ(log.lostSpans()[0].first, 1U);
  EXPECT_EQ(log.lostSpans()[0].last, 3U);

  log.feed(frame(4, TrackStatus::ok));
  EXPECT_FALSE(log.lostSpans()[0].open);
  ASSERT_EQ(log.events().size(), 3U);
  EXPECT_EQ(log.events()[1].kind, EventKind::lost);
  EXPECT_EQ(log.events()[1].frameIndex, 1U);
  EXPECT_EQ(log.events()[2].kind, EventKind::recovered);
  EXPECT_EQ(log.events()[2].frameIndex, 4U);
  EXPECT_EQ(log.events()[2].lostFrames, 3U);
}

TEST(EventLog, TwoLossesMakeTwoSpans) {
  EventLog log;
  log.feed(frame(0, TrackStatus::ok));
  log.feed(frame(1, TrackStatus::lost));
  log.feed(frame(2, TrackStatus::ok));
  log.feed(frame(3, TrackStatus::lost));
  log.feed(frame(4, TrackStatus::lost));
  ASSERT_EQ(log.lostSpans().size(), 2U);
  EXPECT_EQ(log.lostSpans()[1].first, 3U);
  EXPECT_EQ(log.lostSpans()[1].last, 4U);
}

TEST(EventLog, SpanAtFindsTheLostRun) {
  EventLog log;
  log.feed(frame(0, TrackStatus::ok));
  log.feed(frame(1, TrackStatus::lost));
  log.feed(frame(2, TrackStatus::lost));
  EXPECT_FALSE(log.spanAt(0).has_value());
  const auto span = log.spanAt(2);
  ASSERT_TRUE(span.has_value());
  EXPECT_EQ(span.value().first, 1U);
  EXPECT_FALSE(log.spanAt(3).has_value());
}

TEST(EventLog, ResetToNotInitializedClosesTheSpanWithoutAnEvent) {
  EventLog log;
  log.feed(frame(0, TrackStatus::ok));
  log.feed(frame(1, TrackStatus::lost));
  log.feed(frame(2, TrackStatus::notInitialized));
  EXPECT_EQ(log.events().size(), 2U);
  EXPECT_FALSE(log.lostSpans()[0].open);
  log.feed(frame(3, TrackStatus::ok));
  EXPECT_EQ(log.events().back().kind, EventKind::initialized);
}

TEST(EventLog, NewestFirstAndFilter) {
  EventLog log;
  log.feed(frame(0, TrackStatus::ok));
  log.feed(frame(1, TrackStatus::lost));
  log.feed(frame(2, TrackStatus::ok));
  const auto all = log.newestFirst();
  ASSERT_EQ(all.size(), 3U);
  EXPECT_EQ(all[0].kind, EventKind::recovered);
  EXPECT_EQ(all[2].kind, EventKind::initialized);

  const auto lostOnly = log.newestFirst(orb::viewer::eventBit(EventKind::lost));
  ASSERT_EQ(lostOnly.size(), 1U);
  EXPECT_EQ(lostOnly[0].frameIndex, 1U);
  EXPECT_TRUE(log.newestFirst(0U).empty());
}

TEST(EventLog, SecondsStartAtFrameZeroEvenWhenFirstSeenLater) {
  EventLog log;
  log.noteFrame(40, kStartNs + 40 * kPeriodNs);  // viewer skipped to frame 40
  EXPECT_NEAR(log.secondsAt(kStartNs), 0.0, 1e-9);
  EXPECT_NEAR(log.secondsAt(kStartNs + 40 * kPeriodNs), 2.0, 1e-9);
  log.noteFrame(0, kStartNs + 12345);  // the origin never moves afterwards
  EXPECT_NEAR(log.secondsAt(kStartNs), 0.0, 1e-9);
}

TEST(RateMeter, SmoothsAndConvertsToRealTime) {
  RateMeter rate(0.5);
  EXPECT_FALSE(rate.valid());
  EXPECT_EQ(rate.fps(), 0.0);
  rate.add(50.0);
  EXPECT_TRUE(rate.valid());
  EXPECT_DOUBLE_EQ(rate.fps(), 20.0);
  EXPECT_DOUBLE_EQ(rate.realTimeFactor(), 1.0);
  rate.add(150.0);  // halfway: 100 ms
  EXPECT_DOUBLE_EQ(rate.smoothMs(), 100.0);
  EXPECT_DOUBLE_EQ(rate.realTimeFactor(), 0.5);
  rate.add(0.0);  // ignored
  EXPECT_DOUBLE_EQ(rate.smoothMs(), 100.0);
}

TEST(FrameStatsCache, FindsByFrameIndexAndForgetsOverwritten) {
  FrameStatsCache cache(4);
  EXPECT_EQ(cache.latest(), nullptr);
  EXPECT_EQ(cache.find(0), nullptr);
  for (std::size_t i = 0; i < 6; ++i) {
    FrameStats s = frame(i, TrackStatus::ok);
    s.inliers = static_cast<int>(i) * 10;
    cache.add(s);
  }
  EXPECT_EQ(cache.find(1), nullptr);  // overwritten by frame 5
  const FrameStats* const found5 = cache.find(5);
  ASSERT_NE(found5, nullptr);
  EXPECT_EQ(found5->inliers, 50);
  const FrameStats* const found2 = cache.find(2);
  ASSERT_NE(found2, nullptr);
  EXPECT_EQ(found2->inliers, 20);
  const FrameStats* const latest = cache.latest();
  ASSERT_NE(latest, nullptr);
  EXPECT_EQ(latest->frameIndex, 5U);
}

TEST(StatusModel, FeedUpdatesAllParts) {
  StatusModel model;
  FrameStats s = frame(0, TrackStatus::ok);
  s.buildMs = 20.0;
  s.trackMs = 30.0;
  model.feed(s);
  EXPECT_EQ(model.log.events().size(), 1U);
  EXPECT_DOUBLE_EQ(model.rate.fps(), 20.0);
  EXPECT_NE(model.cache.find(0), nullptr);
}

TEST(StatusFormat, SecondsAndProgress) {
  EXPECT_EQ(orb::viewer::formatSeconds(127.94), "127.9 s");
  EXPECT_EQ(orb::viewer::progressFraction(0, 0), 0.0F);
  EXPECT_FLOAT_EQ(orb::viewer::progressFraction(49, 100), 0.5F);
  RateMeter rate;
  rate.add(1000.0 / 14.5);
  EXPECT_EQ(orb::viewer::formatRate(rate), "14.5 fps (0.72x real time)");
}

}  // namespace

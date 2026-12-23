// The local mapping worker (`LocalMapper`): queue order, the accept flag, BA abort and cancellation. The step that runs
// per keyframe is a fake that records what it sees and can be held, so every case is deterministic. The real step on
// real tracking is in tracker_test.cpp (`Threaded.*`).
#include "mapping/local_mapper.hpp"

#include "map/keyframe.hpp"
#include "map/map.hpp"
#include "mapping/local_mapping.hpp"
#include "wait_util.hpp"

#include <gtest/gtest.h>

#include <atomic>
#include <chrono>
#include <cstdint>
#include <memory>
#include <mutex>
#include <numeric>
#include <stop_token>
#include <thread>
#include <vector>

namespace orb {
namespace {

using test::settle;
using test::waitUntil;

constexpr std::uint32_t kSecondProducerBase = 1000;
constexpr std::uint32_t kFirstHeld = 10;
constexpr std::uint32_t kSecondHeld = 11;
constexpr std::uint32_t kStaleIndex = 7;
constexpr std::uint32_t kQueuedBehind = 3;

KeyFrameId idOf(std::uint32_t index) { return {.index = index, .generation = 0}; }

/// A fake step: records the keyframes in the order they ran, and for each whether its BA token was already stopped when
/// the step began. While `hold` is set it blocks until released, or (with `obeyToken`) until its token fires, as local
/// BA does.
struct FakeStep final {
  LocalMappingStats operator()(SharedMap& /*map*/, KeyFrameId keyFrame, const LocalMappingParams& /*params*/,
                               const std::stop_token& token) {
    {
      const std::scoped_lock lock(mutex);
      order.push_back(keyFrame.index);
      stoppedAtStart.push_back(token.stop_requested());
    }
    started.fetch_add(1);
    bool stopped = obeyToken && token.stop_requested();
    while (hold.load() && !stopped) {
      std::this_thread::sleep_for(std::chrono::milliseconds(1));
      stopped = obeyToken && token.stop_requested();
    }
    if (stopped && hold.load()) {
      abortedWhileHeld.fetch_add(1);
    }
    return {};
  }

  [[nodiscard]] std::vector<std::uint32_t> ran() const {
    const std::scoped_lock lock(mutex);
    return order;
  }
  [[nodiscard]] std::vector<bool> startedStopped() const {
    const std::scoped_lock lock(mutex);
    return stoppedAtStart;
  }

  std::atomic<bool> hold{false};
  bool obeyToken = false;  ///< Set before the mapper is created.
  std::atomic<int> started{0};
  std::atomic<int> abortedWhileHeld{0};

  mutable std::mutex mutex;
  std::vector<std::uint32_t> order;
  std::vector<bool> stoppedAtStart;
};

/// The mapper calls the fake through a copy of the function object, so share one fake through a reference wrapper.
LocalMappingStep stepOf(FakeStep& fake) {
  return [&fake](SharedMap& map, KeyFrameId keyFrame, const LocalMappingParams& params, const std::stop_token& token) {
    return fake(map, keyFrame, params, token);
  };
}

std::vector<std::uint32_t> sequence(std::uint32_t first, std::uint32_t count) {
  std::vector<std::uint32_t> values(count);
  std::ranges::iota(values, first);
  return values;
}

TEST(LocalMapper, ProcessesKeyFramesInInsertionOrder) {
  SharedMap map;
  FakeStep fake;
  constexpr std::uint32_t kCount = 200;
  {
    LocalMapper mapper(map, {}, stepOf(fake));
    for (std::uint32_t i = 0; i < kCount; ++i) {
      mapper.insertKeyFrame(idOf(i));
    }
    ASSERT_TRUE(mapper.waitIdle());
    EXPECT_EQ(mapper.processed(), kCount);
    EXPECT_EQ(mapper.queueSize(), 0U);
  }
  const std::vector<std::uint32_t> order = fake.ran();
  ASSERT_EQ(order.size(), kCount);
  for (std::uint32_t i = 0; i < kCount; ++i) {
    EXPECT_EQ(order.at(i), i);
  }
}

TEST(LocalMapper, InsertionFromAnotherThreadKeepsEachProducersOrder) {
  SharedMap map;
  FakeStep fake;
  constexpr std::uint32_t kPerProducer = 100;
  {
    LocalMapper mapper(map, {}, stepOf(fake));
    const auto produce = [&mapper](std::uint32_t base) {
      for (std::uint32_t i = 0; i < kPerProducer; ++i) {
        mapper.insertKeyFrame(idOf(base + i));
      }
    };
    std::jthread first(produce, 0U);
    std::jthread second(produce, kSecondProducerBase);
    first.join();
    second.join();
    ASSERT_TRUE(mapper.waitIdle());
  }
  const std::vector<std::uint32_t> order = fake.ran();
  ASSERT_EQ(order.size(), 2 * kPerProducer);
  std::vector<std::uint32_t> fromFirst;
  std::vector<std::uint32_t> fromSecond;
  for (const std::uint32_t index : order) {
    (index < kSecondProducerBase ? fromFirst : fromSecond).push_back(index);
  }
  EXPECT_EQ(fromFirst, sequence(0, kPerProducer));
  EXPECT_EQ(fromSecond, sequence(kSecondProducerBase, kPerProducer));
}

TEST(LocalMapper, AcceptFlagIsFalseFromTheInsertUntilTheQueueIsDrained) {
  SharedMap map;
  FakeStep fake;
  fake.hold = true;
  LocalMapper mapper(map, {}, stepOf(fake));
  EXPECT_TRUE(mapper.acceptKeyFrames());  // idle

  mapper.insertKeyFrame(idOf(1));
  EXPECT_FALSE(mapper.acceptKeyFrames());  // queued, maybe not started yet
  ASSERT_TRUE(waitUntil([&] { return fake.started.load() == 1; }));
  EXPECT_FALSE(mapper.acceptKeyFrames());  // being processed
  EXPECT_EQ(mapper.queueSize(), 0U);

  mapper.insertKeyFrame(idOf(2));
  EXPECT_EQ(mapper.queueSize(), 1U);  // waiting behind the held one
  EXPECT_FALSE(mapper.acceptKeyFrames());

  fake.hold = false;
  ASSERT_TRUE(mapper.waitIdle());
  EXPECT_TRUE(mapper.acceptKeyFrames());
  EXPECT_EQ(mapper.queueSize(), 0U);
}

TEST(LocalMapper, QueueSizeCountsWaitingKeyFramesNotTheRunningOne) {
  SharedMap map;
  FakeStep fake;
  fake.hold = true;
  LocalMapper mapper(map, {}, stepOf(fake));
  mapper.insertKeyFrame(idOf(0));
  ASSERT_TRUE(waitUntil([&] { return fake.started.load() == 1; }));
  for (std::uint32_t i = 1; i <= 4; ++i) {
    mapper.insertKeyFrame(idOf(i));
    EXPECT_EQ(mapper.queueSize(), i);
  }
  fake.hold = false;
  ASSERT_TRUE(mapper.waitIdle());
  EXPECT_EQ(mapper.processed(), 5U);
}

TEST(LocalMapper, NewKeyFrameAbortsTheRunningBa) {
  SharedMap map;
  FakeStep fake;
  fake.hold = true;
  fake.obeyToken = true;
  LocalMapper mapper(map, {}, stepOf(fake));

  mapper.insertKeyFrame(idOf(kFirstHeld));
  ASSERT_TRUE(waitUntil([&] { return fake.started.load() == 1; }));
  settle();
  EXPECT_EQ(fake.abortedWhileHeld.load(), 0) << "an idle queue must not abort the BA";

  mapper.insertKeyFrame(idOf(kSecondHeld));  // fires the token of keyframe 10
  ASSERT_TRUE(waitUntil([&] { return fake.abortedWhileHeld.load() >= 1; }));
  EXPECT_FALSE(fake.startedStopped().front());  // 10 started from an empty queue
  fake.hold = false;
  ASSERT_TRUE(mapper.waitIdle());
  EXPECT_EQ(fake.ran(), (std::vector<std::uint32_t>{kFirstHeld, kSecondHeld}));
}

TEST(LocalMapper, KeyFrameTakenWhileAnotherWaitsBehindItStartsWithAStoppedBaToken) {
  SharedMap map;
  FakeStep fake;
  fake.hold = true;
  LocalMapper mapper(map, {}, stepOf(fake));
  mapper.insertKeyFrame(idOf(1));
  ASSERT_TRUE(waitUntil([&] { return fake.started.load() == 1; }));
  mapper.insertKeyFrame(idOf(2));
  mapper.insertKeyFrame(idOf(3));  // 2 is taken while 3 waits (1 ignores its token and holds until released)
  fake.hold = false;
  ASSERT_TRUE(mapper.waitIdle());
  const std::vector<bool> stoppedAtStart = fake.startedStopped();
  ASSERT_EQ(stoppedAtStart.size(), 3U);
  EXPECT_FALSE(stoppedAtStart.at(0));
  EXPECT_TRUE(stoppedAtStart.at(1));   // 3 waited behind 2
  EXPECT_FALSE(stoppedAtStart.at(2));  // 3 was alone
}

TEST(LocalMapper, InterruptBaFiresTheRunningTokenOnly) {
  SharedMap map;
  FakeStep fake;
  fake.hold = true;
  fake.obeyToken = true;
  LocalMapper mapper(map, {}, stepOf(fake));
  mapper.interruptBa();  // idle: nothing to abort, and the next keyframe is not affected
  mapper.insertKeyFrame(idOf(1));
  ASSERT_TRUE(waitUntil([&] { return fake.started.load() == 1; }));
  EXPECT_FALSE(fake.startedStopped().front());
  mapper.interruptBa();
  ASSERT_TRUE(waitUntil([&] { return fake.abortedWhileHeld.load() == 1; }));
  fake.hold = false;
  ASSERT_TRUE(mapper.waitIdle());
}

TEST(LocalMapper, DestructorCancelsARunningStep) {
  SharedMap map;
  FakeStep fake;
  fake.hold = true;
  fake.obeyToken = true;
  {
    LocalMapper mapper(map, {}, stepOf(fake));
    mapper.insertKeyFrame(idOf(1));
    ASSERT_TRUE(waitUntil([&] { return fake.started.load() == 1; }));
    // `hold` is never released here and nothing else is inserted: only the destructor's stop can end the step.
  }  // request_stop reaches the step's token through the worker; join returns
  EXPECT_GE(fake.abortedWhileHeld.load(), 1);
}

// Shutdown drops the queue: only the keyframe that is already running finishes.
TEST(LocalMapper, DestructorDropsTheKeyFramesQueuedBehindTheRunningStep) {
  SharedMap map;
  FakeStep fake;
  fake.hold = true;  // the running step ignores its token, so the destructor has to wait for it
  auto mapper = std::make_unique<LocalMapper>(map, LocalMappingParams{}, stepOf(fake));
  mapper->insertKeyFrame(idOf(1));
  ASSERT_TRUE(waitUntil([&] { return fake.started.load() == 1; }));
  for (std::uint32_t i = 2; i <= kQueuedBehind + 1; ++i) {
    mapper->insertKeyFrame(idOf(i));
  }
  ASSERT_EQ(mapper->queueSize(), kQueuedBehind);

  std::jthread destroyer([&mapper] { mapper.reset(); });
  settle();  // the destructor has requested the stop and waits for the held step
  fake.hold = false;
  destroyer.join();
  EXPECT_EQ(fake.ran(), (std::vector<std::uint32_t>{1}));
}

TEST(LocalMapper, DestructorOfAnIdleMapperReturnsAndNothingRuns) {
  SharedMap map;
  FakeStep fake;
  {
    const LocalMapper mapper(map, {}, stepOf(fake));
    settle();
  }
  EXPECT_TRUE(fake.ran().empty());
}

TEST(LocalMapper, WaitIdleReturnsFalseWhenItsOwnTokenFiresFirst) {
  SharedMap map;
  FakeStep fake;
  fake.hold = true;
  LocalMapper mapper(map, {}, stepOf(fake));
  mapper.insertKeyFrame(idOf(1));
  ASSERT_TRUE(waitUntil([&] { return fake.started.load() == 1; }));
  const std::stop_token fired = [] {
    // NOLINTNEXTLINE(misc-const-correctness): request_stop() is non-const in the standard (libstdc++ adds const).
    std::stop_source source;
    source.request_stop();
    return source.get_token();
  }();
  EXPECT_FALSE(mapper.waitIdle(fired));
  // The fake saw no abort (stop is the waiter's, not the step's): release it.
  fake.hold = false;
  EXPECT_TRUE(mapper.waitIdle());
}

TEST(LocalMapper, DefaultStepIgnoresAStaleKeyFrameAndTheMapStaysUsable) {
  SharedMap map;
  {
    LocalMapper mapper(map);  // real `processKeyFrame`
    mapper.insertKeyFrame(idOf(kStaleIndex));
    ASSERT_TRUE(mapper.waitIdle());
    EXPECT_EQ(mapper.processed(), 1U);
  }
  map.read([](const Map& view) { EXPECT_TRUE(view.invariantViolations().empty()); });
}

}  // namespace
}  // namespace orb

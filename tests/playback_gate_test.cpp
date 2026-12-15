#include "core/playback_gate.hpp"

#include "wait_util.hpp"

#include <gtest/gtest.h>

#include <atomic>
#include <chrono>
#include <cstddef>
#include <stop_token>
#include <thread>

namespace orb {
namespace {

using test::settle;
using test::waitUntil;

/// A worker that loops on the gate and counts the frames it was let through.
class CountingWorker {
 public:
  explicit CountingWorker(PlaybackGate& gate)
      : thread_([this, &gate](const std::stop_token& stop) {
          // A real worker does milliseconds of work per frame. Without some work the loop would hold the gate's mutex
          // almost all the time and the UI thread's pause() could starve (std::mutex is not fair).
          while (gate.waitForNext(stop)) {
            ++frames_;
            std::this_thread::sleep_for(std::chrono::microseconds(200));
          }
          done_ = true;
        }) {}

  [[nodiscard]] std::size_t frames() const { return frames_; }
  [[nodiscard]] bool done() const { return done_; }
  void stop() {
    thread_.request_stop();
    thread_.join();
  }

 private:
  std::atomic<std::size_t> frames_{0};
  std::atomic<bool> done_{false};
  std::jthread thread_;  // last: started after the members above exist
};

TEST(PlaybackGateTest, StateStartsPausedAndFollowsTheCalls) {
  PlaybackGate gate;
  EXPECT_FALSE(gate.state().playing);
  EXPECT_FALSE(gate.state().finished);
  EXPECT_EQ(gate.state().speed, 0.0);

  gate.play();
  EXPECT_TRUE(gate.state().playing);
  gate.toggle();
  EXPECT_FALSE(gate.state().playing);
  gate.toggle();
  EXPECT_TRUE(gate.state().playing);
  gate.pause();
  EXPECT_FALSE(gate.state().playing);

  gate.setSpeed(12.5);
  EXPECT_EQ(gate.state().speed, 12.5);
  gate.setSpeed(-3.0);
  EXPECT_EQ(gate.state().speed, 0.0);

  gate.finish();
  EXPECT_TRUE(gate.state().finished);
  EXPECT_TRUE(PlaybackGate(true).state().playing);
}

TEST(PlaybackGateTest, PausedWaiterBlocksUntilStep) {
  PlaybackGate gate;
  std::atomic<bool> returned{false};
  std::atomic<bool> result{false};
  std::jthread waiter([&](const std::stop_token& stop) {
    result = gate.waitForNext(stop);
    returned = true;
  });
  settle();
  EXPECT_FALSE(returned) << "a paused gate must block";
  gate.step();
  ASSERT_TRUE(waitUntil([&] { return returned.load(); }));
  EXPECT_TRUE(result);
}

TEST(PlaybackGateTest, EachStepAdvancesExactlyOneFrame) {
  PlaybackGate gate;
  CountingWorker worker(gate);
  settle();
  EXPECT_EQ(worker.frames(), 0U);
  for (std::size_t n = 1; n <= 4; ++n) {
    gate.step();
    ASSERT_TRUE(waitUntil([&] { return worker.frames() == n; })) << "step " << n;
    settle();
    EXPECT_EQ(worker.frames(), n) << "one step must not release more than one frame";
  }
  worker.stop();
}

TEST(PlaybackGateTest, StepsQueuedWhilePausedAreEachConsumedOnce) {
  PlaybackGate gate;
  gate.step();
  gate.step();
  gate.step();
  CountingWorker worker(gate);
  ASSERT_TRUE(waitUntil([&] { return worker.frames() == 3; }));
  settle();
  EXPECT_EQ(worker.frames(), 3U);
  worker.stop();
}

TEST(PlaybackGateTest, StepWhilePlayingIsIgnored) {
  PlaybackGate gate;
  gate.play();
  gate.step();
  gate.pause();
  std::atomic<bool> returned{false};
  std::jthread waiter([&](const std::stop_token& stop) { returned = gate.waitForNext(stop); });
  settle();
  EXPECT_FALSE(returned) << "a step during play must not leave a credit behind";
}

TEST(PlaybackGateTest, PlayRunsAndPauseStops) {
  PlaybackGate gate;
  CountingWorker worker(gate);
  gate.play();
  ASSERT_TRUE(waitUntil([&] { return worker.frames() >= 100; }));
  gate.pause();
  settle();  // a frame that was already released may still be counted
  const std::size_t atPause = worker.frames();
  settle();
  EXPECT_EQ(worker.frames(), atPause);
  gate.play();
  ASSERT_TRUE(waitUntil([&] { return worker.frames() > atPause + 10; }));
  worker.stop();
}

TEST(PlaybackGateTest, StopWakesAPausedWaiter) {
  PlaybackGate gate;
  CountingWorker worker(gate);
  settle();
  EXPECT_FALSE(worker.done());
  worker.stop();  // request_stop + join: hangs if the stop does not wake the wait
  EXPECT_TRUE(worker.done());
  EXPECT_EQ(worker.frames(), 0U);
}

TEST(PlaybackGateTest, StopWakesAWaiterInTheSpeedWait) {
  PlaybackGate gate;
  gate.setSpeed(0.2);  // one frame per 5 s
  gate.play();
  CountingWorker worker(gate);
  ASSERT_TRUE(waitUntil([&] { return worker.frames() == 1; }));  // the first frame is not delayed
  settle();                                                      // now the worker sleeps for the next slot
  const auto start = std::chrono::steady_clock::now();
  worker.stop();
  EXPECT_LT(std::chrono::steady_clock::now() - start, std::chrono::seconds(2));
  EXPECT_EQ(worker.frames(), 1U);
}

TEST(PlaybackGateTest, PauseWakesTheSpeedWaitAndBlocks) {
  PlaybackGate gate;
  gate.setSpeed(0.2);
  gate.play();
  CountingWorker worker(gate);
  ASSERT_TRUE(waitUntil([&] { return worker.frames() == 1; }));
  settle();
  gate.pause();
  gate.setSpeed(0.0);
  settle();
  EXPECT_EQ(worker.frames(), 1U);
  gate.step();  // paused: a step is not subject to the speed cap
  ASSERT_TRUE(waitUntil([&] { return worker.frames() == 2; }));
  worker.stop();
}

TEST(PlaybackGateTest, SpeedCapsTheFrameRate) {
  PlaybackGate gate;
  gate.setSpeed(100.0);  // 10 ms per frame
  gate.play();
  std::atomic<std::size_t> frames{0};
  std::chrono::steady_clock::duration elapsed{};
  std::jthread worker([&](const std::stop_token& stop) {
    const auto start = std::chrono::steady_clock::now();
    while (frames < 11 && gate.waitForNext(stop)) ++frames;
    elapsed = std::chrono::steady_clock::now() - start;
  });
  worker.join();
  EXPECT_EQ(frames, 11U);
  // The first frame is free, the next 10 take at least 10 ms each. Only the lower bound is checked (load can add).
  EXPECT_GE(elapsed, std::chrono::milliseconds(95));
}

TEST(PlaybackGateTest, AlreadyStoppedReturnsFalseEvenWhenPlaying) {
  PlaybackGate gate(true);
  std::stop_source source;
  source.request_stop();
  EXPECT_FALSE(gate.waitForNext(source.get_token()));
}

TEST(PlaybackGateTest, ControlCallsFromAnotherThreadNeverDeadlock) {
  PlaybackGate gate;
  CountingWorker worker(gate);
  std::atomic<bool> uiDone{false};
  std::thread ui([&] {
    for (int i = 0; i < 2000; ++i) {
      switch (i % 5) {
        case 0:
          gate.toggle();
          break;
        case 1:
          gate.step();
          break;
        case 2:
          gate.setSpeed(i % 2 == 0 ? 0.0 : 500.0);
          break;
        case 3:
          (void)gate.state();
          break;
        default:
          gate.pause();
          break;
      }
    }
    uiDone = true;
  });
  ASSERT_TRUE(waitUntil([&] { return uiDone.load(); }));
  ui.join();
  worker.stop();
  EXPECT_TRUE(worker.done());
}

}  // namespace
}  // namespace orb

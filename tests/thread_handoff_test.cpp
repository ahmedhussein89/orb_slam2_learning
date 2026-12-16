// The --show hand-off without GL: a worker thread publishes frames and poses and waits on a PlaybackGate between
// frames, the "window" thread consumes them. Same pieces and same loop shape as runShown() in src/app/main.cpp.
#include "core/event_queue.hpp"
#include "core/playback_gate.hpp"
#include "core/snapshot.hpp"
#include "core/snapshot_buffer.hpp"
#include "wait_util.hpp"

#include <gtest/gtest.h>

#include <algorithm>
#include <atomic>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <stop_token>
#include <thread>
#include <vector>

namespace orb {
namespace {

using test::settle;
using test::waitUntil;

struct Pose final {
  std::int64_t timestampNs = 0;
  double x = 0.0;
};

/// A frame whose every byte and keypoint equals its index: a torn or shared-and-modified copy shows as a mismatch.
FrameSnapshot makeFrame(std::size_t index) {
  FrameSnapshot frame;
  frame.timestampNs = static_cast<std::int64_t>(index);
  frame.width = 64;
  frame.height = 48;
  frame.stride = 64;
  frame.image.assign(std::size_t{64} * 48, static_cast<std::uint8_t>(index));
  frame.keypoints.assign(200, static_cast<float>(index));
  return frame;
}

bool isConsistent(const FrameSnapshot& frame) {
  const auto value = static_cast<std::uint8_t>(frame.timestampNs);
  return std::ranges::all_of(frame.image, [&](std::uint8_t b) { return b == value; }) &&
         std::ranges::all_of(frame.keypoints, [&](float k) { return k == static_cast<float>(frame.timestampNs); });
}

/// The worker side of the app: process a frame, publish it, wait for the gate.
class Worker {
 public:
  Worker(PlaybackGate& gate, std::size_t nFrames)
      : thread_([this, &gate, nFrames](const std::stop_token& stop) {
          for (std::size_t i = 0; i < nFrames && !stop.stop_requested(); ++i) {
            poses_.push({.timestampNs = static_cast<std::int64_t>(i), .x = static_cast<double>(i)});
            frames_.publish(makeFrame(i));
            if (i + 1 < nFrames && !gate.waitForNext(stop)) break;
          }
          gate.finish();
        }) {}

  void stop() {
    thread_.request_stop();
    thread_.join();
  }

  SnapshotBuffer<FrameSnapshot>& frames() { return frames_; }
  EventQueue<Pose>& poses() { return poses_; }

 private:
  SnapshotBuffer<FrameSnapshot> frames_;
  EventQueue<Pose> poses_;
  std::jthread thread_;  // last
};

TEST(ThreadHandoffTest, PlayingDeliversEveryPoseOnceInOrderAndOnlyConsistentFrames) {
  constexpr std::size_t kFrames = 3000;
  PlaybackGate gate(true);
  Worker worker(gate, kFrames);

  std::vector<Pose> received;
  std::uint64_t lastVersion = 0;
  bool monotonic = true;
  bool consistent = true;
  const bool finished = waitUntil([&] {
    for (const Pose& p : worker.poses().drain()) received.push_back(p);
    if (const auto frame = worker.frames().latest()) {
      monotonic = monotonic && frame->version >= lastVersion;
      consistent = consistent && isConsistent(*frame);
      lastVersion = frame->version;
    }
    return gate.state().finished;
  });
  ASSERT_TRUE(finished);
  for (const Pose& p : worker.poses().drain()) received.push_back(p);
  worker.stop();

  EXPECT_TRUE(monotonic);
  EXPECT_TRUE(consistent);
  ASSERT_EQ(received.size(), kFrames) << "the queue must not lose events when the consumer skips frames";
  for (std::size_t i = 0; i < kFrames; ++i) EXPECT_EQ(received[i].timestampNs, static_cast<std::int64_t>(i));
  EXPECT_EQ(worker.frames().version(), kFrames);
}

TEST(ThreadHandoffTest, PausedWorkerPublishesOneFramePerStep) {
  PlaybackGate gate;  // paused
  Worker worker(gate, 100);
  ASSERT_TRUE(waitUntil([&] { return worker.frames().version() == 1; }));  // frame 0 is shown without a step
  settle();
  EXPECT_EQ(worker.frames().version(), 1U);
  for (std::uint64_t n = 2; n <= 5; ++n) {
    gate.step();
    ASSERT_TRUE(waitUntil([&] { return worker.frames().version() == n; }));
    settle();
    EXPECT_EQ(worker.frames().version(), n);
    EXPECT_EQ(worker.frames().latest()->timestampNs, static_cast<std::int64_t>(n - 1));
  }
  worker.stop();
}

TEST(ThreadHandoffTest, ClosingTheWindowWhilePausedJoinsCleanly) {
  PlaybackGate gate;
  Worker worker(gate, 100);
  ASSERT_TRUE(waitUntil([&] { return worker.frames().version() == 1; }));
  settle();
  worker.stop();  // the "window closed" path: request_stop wakes the gate wait, join returns
  EXPECT_TRUE(gate.state().finished);
  EXPECT_EQ(worker.frames().version(), 1U);
}

TEST(ThreadHandoffTest, ClosingTheWindowWhilePlayingJoinsCleanly) {
  PlaybackGate gate(true);
  Worker worker(gate, 1'000'000);
  ASSERT_TRUE(waitUntil([&] { return worker.frames().version() > 50; }));
  worker.stop();
  EXPECT_TRUE(gate.state().finished);
  const std::uint64_t atStop = worker.frames().version();
  settle();
  EXPECT_EQ(worker.frames().version(), atStop) << "nothing is published after the join";
}

TEST(ThreadHandoffTest, AFrameHeldByTheWindowStaysUntouchedWhileTheWorkerPublishesMore) {
  PlaybackGate gate;  // paused: frame 0 is published, then the worker waits
  Worker worker(gate, 10);
  ASSERT_TRUE(waitUntil([&] { return worker.frames().version() == 1; }));
  const std::shared_ptr<const FrameSnapshot> held = worker.frames().latest();
  ASSERT_NE(held, nullptr);
  gate.play();
  ASSERT_TRUE(waitUntil([&] { return gate.state().finished; }));
  worker.stop();
  EXPECT_EQ(worker.frames().version(), 10U);
  EXPECT_EQ(held->timestampNs, 0);
  EXPECT_TRUE(isConsistent(*held));
}

}  // namespace
}  // namespace orb

#include "core/snapshot_buffer.hpp"

#include "core/snapshot.hpp"

#include <gtest/gtest.h>

#include <atomic>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <thread>
#include <utility>

namespace orb {
namespace {

TEST(SnapshotBufferTest, EmptyThenPublish) {
  SnapshotBuffer<MapSnapshot> buffer;
  EXPECT_EQ(buffer.latest(), nullptr);
  EXPECT_EQ(buffer.version(), 0U);

  MapSnapshot first;
  first.points = {1.F, 2.F, 3.F};
  EXPECT_EQ(buffer.publish(std::move(first)), 1U);
  auto held = buffer.latest();
  ASSERT_NE(held, nullptr);
  EXPECT_EQ(held->version, 1U);
  EXPECT_EQ(held->points.size(), 3U);

  EXPECT_EQ(buffer.publish(MapSnapshot{}), 2U);
  EXPECT_EQ(buffer.version(), 2U);
  EXPECT_EQ(buffer.latest()->version, 2U);
  // The earlier reader's snapshot stays valid and unchanged.
  EXPECT_EQ(held->version, 1U);
  EXPECT_EQ(held->points.size(), 3U);
}

TEST(SnapshotBufferTest, WorksForTypesWithoutVersionMember) {
  SnapshotBuffer<int> buffer;
  buffer.publish(7);
  EXPECT_EQ(*buffer.latest(), 7);
}

TEST(SnapshotBufferTest, ProducerConsumerSeesMonotonicConsistentSnapshots) {
  constexpr std::uint32_t kCount = 2000;
  constexpr auto kTimeout = std::chrono::seconds(10);
  SnapshotBuffer<FrameSnapshot> buffer;
  std::atomic<bool> consistent{true};
  std::atomic<bool> monotonic{true};
  std::atomic<bool> versionMatches{true};
  std::atomic<bool> reachedFinal{false};
  std::atomic<std::size_t> seenCount{0};

  std::thread consumer([&] {
    const auto deadline = std::chrono::steady_clock::now() + kTimeout;
    std::uint64_t last = 0;
    // Runs until it has seen the final version, so it cannot pass without observing snapshots.
    while (last < kCount && std::chrono::steady_clock::now() < deadline) {
      auto snap = buffer.latest();
      if (!snap || snap->version == last) {
        std::this_thread::yield();
        continue;
      }
      if (snap->version < last) monotonic = false;
      last = snap->version;
      ++seenCount;
      // The producer sets timestampNs to n and publishes in order, so the version must equal n.
      if (snap->version != static_cast<std::uint64_t>(snap->timestampNs)) versionMatches = false;
      // Producer fills every field from the same counter n; check they agree.
      const auto n = static_cast<std::uint32_t>(snap->timestampNs);
      if (snap->width != n || snap->image.size() != n % 16 + 1 || snap->keypoints.size() != 2 * (n % 8)) {
        consistent = false;
      }
      for (auto b : snap->image) {
        if (b != static_cast<std::uint8_t>(n)) consistent = false;
      }
    }
    reachedFinal = last == kCount;
  });

  for (std::uint32_t n = 1; n <= kCount; ++n) {
    FrameSnapshot snap;
    snap.timestampNs = n;
    snap.width = n;
    snap.image.assign(n % 16 + 1, static_cast<std::uint8_t>(n));
    snap.keypoints.assign(2 * (n % 8), 1.F);
    buffer.publish(std::move(snap));
  }
  consumer.join();

  EXPECT_TRUE(reachedFinal);
  EXPECT_GT(seenCount.load(), 0U);
  EXPECT_TRUE(monotonic);
  EXPECT_TRUE(versionMatches);
  EXPECT_TRUE(consistent);
  EXPECT_EQ(buffer.version(), kCount);
  EXPECT_EQ(buffer.latest()->timestampNs, kCount);
}

}  // namespace
}  // namespace orb

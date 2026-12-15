// The ViewerFrame hand-off without GL: the overlay a frame carries is a deep copy of the TrackingOverlay it was built
// from and survives SnapshotBuffer publication unchanged (same shape as ViewerSink::publish in src/app/main.cpp).
#include "viewer/viewer_frame.hpp"

#include "core/snapshot_buffer.hpp"

#include <gtest/gtest.h>

#include <cstddef>
#include <optional>
#include <thread>

namespace orb::viewer {
namespace {

TrackingOverlay makeOverlay(float seed) {
  TrackingOverlay o;
  for (int i = 0; i < 50; ++i) {
    const auto f = static_cast<float>(i);
    o.keypoints.push_back({.u = seed + f,
                           .v = seed - f,
                           .uRight = i % 2 == 0 ? seed + f - 3.0F : -1.0F,
                           .depth = i % 2 == 0 ? 1.0F + f : -1.0F});
    o.mapPoints.push_back({.u = seed * 2.0F + f, .v = f});
    o.map.push_back({.x = seed, .y = f, .z = -f, .inView = i % 3 == 0});
    o.trajectory.push_back({.x = static_cast<double>(seed + f), .z = static_cast<double>(i) * 0.5});
  }
  o.mapVersion = 7;
  o.inViewVersion = 3;
  o.stats = {.state = "OK",
             .keypointsLeft = 50,
             .keypointsRight = 48,
             .stereoMatches = 25,
             .numMatches = 40,
             .numInliers = 33,
             .buildMs = 1.5,
             .trackMs = 2.5,
             .lostCount = 2};
  o.thDepth = 35.0F;
  return o;
}

void expectEqual(const TrackingOverlay& a, const TrackingOverlay& b) {
  ASSERT_EQ(a.keypoints.size(), b.keypoints.size());
  for (std::size_t i = 0; i < a.keypoints.size(); ++i) {
    EXPECT_EQ(a.keypoints[i].u, b.keypoints[i].u);
    EXPECT_EQ(a.keypoints[i].v, b.keypoints[i].v);
    EXPECT_EQ(a.keypoints[i].uRight, b.keypoints[i].uRight);
    EXPECT_EQ(a.keypoints[i].depth, b.keypoints[i].depth);
  }
  ASSERT_EQ(a.mapPoints.size(), b.mapPoints.size());
  for (std::size_t i = 0; i < a.mapPoints.size(); ++i) {
    EXPECT_EQ(a.mapPoints[i].u, b.mapPoints[i].u);
    EXPECT_EQ(a.mapPoints[i].v, b.mapPoints[i].v);
  }
  ASSERT_EQ(a.map.size(), b.map.size());
  for (std::size_t i = 0; i < a.map.size(); ++i) {
    EXPECT_EQ(a.map[i].x, b.map[i].x);
    EXPECT_EQ(a.map[i].y, b.map[i].y);
    EXPECT_EQ(a.map[i].z, b.map[i].z);
    EXPECT_EQ(a.map[i].inView, b.map[i].inView);
  }
  ASSERT_EQ(a.trajectory.size(), b.trajectory.size());
  for (std::size_t i = 0; i < a.trajectory.size(); ++i) {
    EXPECT_EQ(a.trajectory[i].x, b.trajectory[i].x);
    EXPECT_EQ(a.trajectory[i].z, b.trajectory[i].z);
  }
  EXPECT_EQ(a.mapVersion, b.mapVersion);
  EXPECT_EQ(a.inViewVersion, b.inViewVersion);
  EXPECT_EQ(a.thDepth, b.thDepth);
  EXPECT_EQ(a.stats.state, b.stats.state);
  EXPECT_EQ(a.stats.keypointsLeft, b.stats.keypointsLeft);
  EXPECT_EQ(a.stats.keypointsRight, b.stats.keypointsRight);
  EXPECT_EQ(a.stats.stereoMatches, b.stats.stereoMatches);
  EXPECT_EQ(a.stats.numMatches, b.stats.numMatches);
  EXPECT_EQ(a.stats.numInliers, b.stats.numInliers);
  EXPECT_EQ(a.stats.buildMs, b.stats.buildMs);
  EXPECT_EQ(a.stats.trackMs, b.stats.trackMs);
  EXPECT_EQ(a.stats.lostCount, b.stats.lostCount);
}

/// Mirrors the app: the frame takes a copy of the worker's overlay, which the worker then keeps mutating.
ViewerFrame buildFrame(const std::optional<TrackingOverlay>& overlay) {
  ViewerFrame frame;
  frame.index = 1;
  frame.count = 2;
  frame.timestampNs = 42;
  frame.overlay = overlay;
  return frame;
}

TEST(ViewerFrameTest, OverlayIsADeepCopyOfItsSource) {
  std::optional<TrackingOverlay> source = makeOverlay(10.0F);
  const TrackingOverlay expected = *source;
  const ViewerFrame frame = buildFrame(source);

  ASSERT_TRUE(frame.overlay.has_value());
  expectEqual(*frame.overlay, expected);

  // The worker reuses its overlay for the next frame: nothing in the published copy may change.
  source->keypoints.front().u = -99.0F;
  source->keypoints.pop_back();
  source->mapPoints.clear();
  source->map.front().inView = !source->map.front().inView;
  source->trajectory.push_back({.x = 1.0, .z = 1.0});
  source->stats.state = "LOST";
  source->mapVersion = 8;
  expectEqual(*frame.overlay, expected);
}

TEST(ViewerFrameTest, OverlayIsPreservedThroughTheSnapshotBuffer) {
  std::optional<TrackingOverlay> source = makeOverlay(5.0F);
  const TrackingOverlay expected = *source;
  SnapshotBuffer<ViewerFrame> frames;

  std::thread worker([&] {
    frames.publish(buildFrame(source));
    source = makeOverlay(6.0F);  // the worker moves on
    source->keypoints.clear();
  });
  worker.join();

  const auto got = frames.latest();
  ASSERT_NE(got, nullptr);
  EXPECT_EQ(got->version, 1U);
  ASSERT_TRUE(got->overlay.has_value());
  expectEqual(*got->overlay, expected);
}

TEST(ViewerFrameTest, FrameWithoutTrackingHasNoOverlay) {
  SnapshotBuffer<ViewerFrame> frames;
  frames.publish(buildFrame(std::nullopt));
  EXPECT_FALSE(frames.latest()->overlay.has_value());
}

}  // namespace
}  // namespace orb::viewer

#include "viewer/orbit_camera.hpp"

#include <gtest/gtest.h>

#include <array>
#include <cmath>
#include <numbers>

namespace {

using orb::viewer::OrbitCamera;
using Vec3 = OrbitCamera::Vec3;

constexpr float kTol = 1e-4F;

float dot(const Vec3& a, const Vec3& b) { return a[0] * b[0] + a[1] * b[1] + a[2] * b[2]; }

float length(const Vec3& a) { return std::sqrt(dot(a, a)); }

Vec3 sub(const Vec3& a, const Vec3& b) { return {a[0] - b[0], a[1] - b[1], a[2] - b[2]}; }

/// view * (x, y, z, 1).
std::array<float, 4> transform(const glviz::Mat4& mat, const Vec3& p) {
  std::array<float, 4> out{};
  for (std::size_t row = 0; row < 4; ++row) {
    out[row] = mat.m[row] * p[0] + mat.m[4 + row] * p[1] + mat.m[8 + row] * p[2] + mat.m[12 + row];
  }
  return out;
}

TEST(ViewerOrbitCamera, OrbitKeepsDistanceAndLooksAtTarget) {
  OrbitCamera camera;
  camera.follow({1.0F, 2.0F, 3.0F});
  camera.zoom(3.0F);
  const float distance = camera.distance();
  camera.orbit(120.0F, -40.0F);
  camera.orbit(-300.0F, 90.0F);

  EXPECT_NEAR(length(sub(camera.eye(), camera.target())), distance, kTol);
  const auto viewSpace = transform(camera.view(), camera.target());
  EXPECT_NEAR(viewSpace[0], 0.0F, kTol);
  EXPECT_NEAR(viewSpace[1], 0.0F, kTol);
  EXPECT_NEAR(viewSpace[2], -distance, kTol);  // straight ahead (camera looks down -z)
}

TEST(ViewerOrbitCamera, PitchIsClamped) {
  OrbitCamera camera;
  camera.orbit(0.0F, 1e6F);
  EXPECT_NEAR(camera.pitch(), std::numbers::pi_v<float> / 2.0F, kTol);
  camera.orbit(0.0F, -1e7F);
  EXPECT_NEAR(camera.pitch(), -std::numbers::pi_v<float> / 2.0F, kTol);
}

TEST(ViewerOrbitCamera, PanMovesTargetPerpendicularToView) {
  OrbitCamera camera;
  camera.orbit(50.0F, 30.0F);
  const Vec3 forward = camera.forward();
  const Vec3 before = camera.target();
  const float distance = camera.distance();
  camera.pan(40.0F, -25.0F, 600.0F);
  const Vec3 moved = sub(camera.target(), before);

  EXPECT_NEAR(dot(moved, forward), 0.0F, kTol);
  EXPECT_NEAR(camera.distance(), distance, kTol);
  // Dragging right moves the target to the left (the scene follows the mouse); 40 px at this scale:
  const float perPixel = 2.0F * distance * std::tan(OrbitCamera::kDefaultFovY / 2.0F) / 600.0F;
  EXPECT_NEAR(dot(moved, camera.right()), -40.0F * perPixel, kTol);
  EXPECT_NEAR(dot(moved, camera.up()), -25.0F * perPixel, kTol);
}

TEST(ViewerOrbitCamera, ZoomScalesAndClamps) {
  OrbitCamera camera;
  const float start = camera.distance();
  camera.zoom(1.0F);
  EXPECT_NEAR(camera.distance(), start * 0.9F, kTol);
  camera.zoom(-1.0F);
  EXPECT_NEAR(camera.distance(), start, kTol);
  camera.zoom(1e4F);
  EXPECT_FLOAT_EQ(camera.distance(), OrbitCamera::kMinDistance);
  camera.zoom(-1e4F);
  EXPECT_FLOAT_EQ(camera.distance(), OrbitCamera::kMaxDistance);
}

TEST(ViewerOrbitCamera, ProjectionMapsAKnownPointToNdc) {
  const float fovY = 1.0F;
  const float aspect = 2.0F;
  const glviz::Mat4 proj = OrbitCamera::projection(aspect, fovY, 1.0F, 100.0F);
  const float t = std::tan(fovY / 2.0F);
  const auto project = [&](const Vec3& p) {
    const auto c = transform(proj, p);
    return std::array<float, 3>{c[0] / c[3], c[1] / c[3], c[2] / c[3]};
  };
  // On the top-right edge of the frustum at depth 10.
  const auto edge = project({10.0F * t * aspect, 10.0F * t, -10.0F});
  EXPECT_NEAR(edge[0], 1.0F, kTol);
  EXPECT_NEAR(edge[1], 1.0F, kTol);
  EXPECT_NEAR(project({0.0F, 0.0F, -1.0F})[2], -1.0F, kTol);   // near plane
  EXPECT_NEAR(project({0.0F, 0.0F, -100.0F})[2], 1.0F, kTol);  // far plane
}

TEST(ViewerOrbitCamera, TopViewLooksDownWithZUpAndXRight) {
  OrbitCamera camera;
  camera.orbit(77.0F, 5.0F);
  camera.topView();
  EXPECT_NEAR(camera.forward()[1], 1.0F, kTol);  // +y is down in the SLAM world
  EXPECT_NEAR(camera.right()[0], 1.0F, kTol);
  EXPECT_NEAR(camera.up()[2], 1.0F, kTol);
  // A point ahead (+z) and to the right (+x) of the target appears up and right on screen, as in the 2D window.
  const Vec3 p{2.0F, 0.0F, 3.0F};
  const auto v = transform(camera.view(), p);
  EXPECT_NEAR(v[0], 2.0F, kTol);
  EXPECT_NEAR(v[1], 3.0F, kTol);
  EXPECT_LT(camera.eye()[1], 0.0F);  // above the x/z plane
}

TEST(ViewerOrbitCamera, FollowTracksAndResetRestores) {
  OrbitCamera camera;
  camera.orbit(10.0F, 10.0F);
  camera.zoom(2.0F);
  camera.follow({4.0F, 0.0F, 9.0F});
  EXPECT_EQ(camera.target(), (Vec3{4.0F, 0.0F, 9.0F}));
  const auto v = transform(camera.view(), {4.0F, 0.0F, 9.0F});
  EXPECT_NEAR(v[0], 0.0F, kTol);
  EXPECT_NEAR(v[1], 0.0F, kTol);

  camera.reset();
  const OrbitCamera fresh;
  EXPECT_EQ(camera.target(), fresh.target());
  EXPECT_FLOAT_EQ(camera.distance(), fresh.distance());
  EXPECT_FLOAT_EQ(camera.yaw(), fresh.yaw());
  EXPECT_FLOAT_EQ(camera.pitch(), fresh.pitch());
}

}  // namespace

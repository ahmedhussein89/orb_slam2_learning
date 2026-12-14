#include "core/stereo_camera.hpp"

#include <gtest/gtest.h>

#include <cmath>
#include <optional>

namespace {

// Intrinsics of the original EuRoC.yaml (rectified).
orb::StereoCamera euroc() { return {.fx = 435.2047, .fy = 435.2047, .cx = 367.4517, .cy = 252.2009, .bf = 47.9064}; }

}  // namespace

TEST(StereoCamera, BaselineFromBf) { EXPECT_NEAR(euroc().baseline(), 0.110, 1e-3); }

TEST(StereoCamera, ProjectsPrincipalPointOnAxis) {
  const Eigen::Vector2d uv = euroc().project({0.0, 0.0, 2.0});
  EXPECT_NEAR(uv.x(), 367.4517, 1e-9);
  EXPECT_NEAR(uv.y(), 252.2009, 1e-9);
}

TEST(StereoCamera, ProjectsWithPerspectiveDivide) {
  // x / z = 0.05 and y / z = 0.1 at z = 2.
  const Eigen::Vector2d uv = euroc().project({0.1, 0.2, 2.0});
  EXPECT_NEAR(uv.x(), 367.4517 + 435.2047 * 0.05, 1e-9);
  EXPECT_NEAR(uv.y(), 252.2009 + 435.2047 * 0.1, 1e-9);
}

TEST(StereoCamera, StereoProjectionDisparityIsBfOverDepth) {
  const orb::StereoCamera cam = euroc();
  const Eigen::Vector3d obs = cam.projectStereo({0.1, -0.05, 3.0});
  const double disparity = obs.x() - obs.z();
  EXPECT_NEAR(disparity, cam.bf / 3.0, 1e-9);
  EXPECT_NEAR(obs.y(), 252.2009 + 435.2047 * (-0.05 / 3.0), 1e-9);
}

TEST(StereoCamera, UnprojectInvertsProject) {
  const orb::StereoCamera cam = euroc();
  const Eigen::Vector3d pCam{0.4, -0.3, 5.0};
  const Eigen::Vector2d uv = cam.project(pCam);
  const Eigen::Vector3d back = cam.unproject(uv.x(), uv.y(), pCam.z());
  EXPECT_TRUE(back.isApprox(pCam, 1e-9));
}

TEST(StereoCamera, DepthIsBfOverDisparity) {
  const orb::StereoCamera cam = euroc();
  const std::optional<double> z = cam.depth(8.0);
  if (!z.has_value()) {
    FAIL() << "depth() returned no value";
  }
  EXPECT_NEAR(z.value(), cam.bf / 8.0, 1e-12);
}

TEST(StereoCamera, DepthRoundTripsThroughStereoProjection) {
  const orb::StereoCamera cam = euroc();
  const Eigen::Vector3d obs = cam.projectStereo({-0.2, 0.1, 4.0});
  const std::optional<double> z = cam.depth(obs.x() - obs.z());
  if (!z.has_value()) {
    FAIL() << "depth() returned no value";
  }
  EXPECT_NEAR(z.value(), 4.0, 1e-9);
}

TEST(StereoCamera, DepthRejectsNonPositiveDisparity) {
  const orb::StereoCamera cam = euroc();
  EXPECT_FALSE(cam.depth(0.0).has_value());
  EXPECT_FALSE(cam.depth(-1.5).has_value());
  EXPECT_FALSE(cam.depth(std::nan("")).has_value());
}

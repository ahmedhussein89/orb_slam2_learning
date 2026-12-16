#include "viewer/trajectory.hpp"

#include <gtest/gtest.h>

#include <cmath>
#include <cstdint>
#include <vector>

namespace {

using orb::GroundTruthSample;
using orb::viewer::TrajectoryOptions;
using orb::viewer::TrajectoryView;

constexpr std::int64_t kStepNs = 50'000'000;  // 20 Hz

Sophus::SE3d bodyInCam() {
  // Non-trivial T_BS: sensor 10 cm forward of the body, rotated 90 degrees about z.
  return {Sophus::SO3d::rotZ(M_PI / 2), Eigen::Vector3d(0.1, 0.0, 0.0)};
}

// A curved path (a circle arc with a changing z) so that the alignment is well posed.
Sophus::SE3d bodyPose(int i) {
  const double t = 0.1 * i;
  return {Sophus::SO3d::rotZ(0.2 * t), Eigen::Vector3d(2.0 * std::cos(t), 2.0 * std::sin(t), 0.05 * t)};
}

std::vector<GroundTruthSample> makeGroundTruth(int n) {
  std::vector<GroundTruthSample> gt;
  for (int i = 0; i < n; ++i) gt.push_back({.timestampNs = 1'000'000'000 + i * kStepNs, .T_W_B = bodyPose(i)});
  return gt;
}

// Estimate = ground truth moved by a rigid offset (the estimate world differs from the ground-truth world).
Sophus::SE3d camPose(int i, const Sophus::SE3d& offset) { return offset * bodyPose(i) * bodyInCam(); }

TEST(TrajectoryView, NoGroundTruthIsNotAvailable) {
  TrajectoryView view;
  EXPECT_EQ(view.ateText(), "n/a");
  for (int i = 0; i < 30; ++i) view.addEstimatedPose(1'000'000'000 + i * kStepNs, camPose(i, {}));
  EXPECT_FALSE(view.ate().has_value());
  EXPECT_EQ(view.ateText(), "n/a");
  EXPECT_EQ(view.ateRuns(), 0U);
  EXPECT_EQ(view.estimatedLines().size(), 2U * 29U);
  EXPECT_TRUE(view.groundTruthLines().empty());
}

TEST(TrajectoryView, ShortInputIsNotAvailable) {
  TrajectoryView view({.ateMinInterval = 1});
  view.setGroundTruth(makeGroundTruth(50), bodyInCam());
  view.addEstimatedPose(1'000'000'000, camPose(0, {}));
  view.addEstimatedPose(1'000'000'000 + kStepNs, camPose(1, {}));
  EXPECT_FALSE(view.ate().has_value());
  EXPECT_EQ(view.ateText(), "n/a");
}

TEST(TrajectoryView, RigidOffsetGivesZeroAte) {
  const Sophus::SE3d offset(Sophus::SO3d::rotZ(0.7), Eigen::Vector3d(5.0, -3.0, 1.0));
  TrajectoryView view({.ateMinInterval = 1});
  view.setGroundTruth(makeGroundTruth(60), bodyInCam());
  for (int i = 0; i < 60; ++i) view.addEstimatedPose(1'000'000'000 + i * kStepNs, camPose(i, offset));
  ASSERT_TRUE(view.ate().has_value());
  EXPECT_EQ(view.ate()->matched, 60U);
  EXPECT_NEAR(view.ate()->rmse, 0.0, 1e-9);
  EXPECT_NE(view.ateText(), "n/a");
}

TEST(TrajectoryView, KnownNoiseGivesKnownAte) {
  // Alternating +-0.05 m error along the path's z axis (the path is nearly planar, so the alignment cannot absorb a
  // zero-mean alternating error): RMSE is close to 0.05.
  TrajectoryView view({.ateMinInterval = 1});
  view.setGroundTruth(makeGroundTruth(80), bodyInCam());
  for (int i = 0; i < 80; ++i) {
    Sophus::SE3d pose = camPose(i, {});
    const double sign = i % 2 == 0 ? 1.0 : -1.0;
    pose.translation() += Eigen::Vector3d(0.0, 0.0, 0.05 * sign);
    view.addEstimatedPose(1'000'000'000 + i * kStepNs, pose);
  }
  ASSERT_TRUE(view.ate().has_value());
  EXPECT_NEAR(view.ate()->rmse, 0.05, 0.005);
}

TEST(TrajectoryView, UnmatchedTimestampsAreSkipped) {
  TrajectoryView view({.ateMinInterval = 1});
  view.setGroundTruth(makeGroundTruth(20), bodyInCam());
  for (int i = 0; i < 20; ++i) view.addEstimatedPose(5'000'000'000 + i * kStepNs, camPose(i, {}));  // no overlap
  EXPECT_FALSE(view.ate().has_value());
  EXPECT_TRUE(view.groundTruthLines().empty());
}

TEST(TrajectoryView, PolylinesCoincideWhenEstimateIsExact) {
  const Sophus::SE3d offset(Sophus::SO3d::rotZ(-0.4), Eigen::Vector3d(1.0, 2.0, 3.0));
  TrajectoryView view({.groundTruthSpacing = 0.0});
  view.setGroundTruth(makeGroundTruth(40), bodyInCam());
  for (int i = 0; i < 40; ++i) view.addEstimatedPose(1'000'000'000 + i * kStepNs, camPose(i, offset));
  const auto est = view.estimatedLines();
  const auto gt = view.groundTruthLines();
  ASSERT_EQ(est.size(), gt.size());
  ASSERT_FALSE(est.empty());
  for (std::size_t i = 0; i < est.size(); ++i) {
    EXPECT_NEAR(est[i].x, gt[i].x, 1e-4F);
    EXPECT_NEAR(est[i].y, gt[i].y, 1e-4F);
    EXPECT_NEAR(est[i].z, gt[i].z, 1e-4F);
  }
}

TEST(TrajectoryView, GroundTruthStopsAtNewestEstimate) {
  TrajectoryView view({.groundTruthSpacing = 0.0});
  view.setGroundTruth(makeGroundTruth(100), bodyInCam());
  for (int i = 0; i < 10; ++i) view.addEstimatedPose(1'000'000'000 + i * kStepNs, camPose(i, {}));
  EXPECT_EQ(view.groundTruthLines().size(), 2U * 9U);
}

TEST(TrajectoryView, AteRecomputeIsRateLimitedAndVersionAdvances) {
  TrajectoryView view;  // default: every max(10, n / 64) poses
  view.setGroundTruth(makeGroundTruth(400), bodyInCam());
  std::uint64_t lastVersion = view.version();
  for (int i = 0; i < 400; ++i) {
    view.addEstimatedPose(1'000'000'000 + i * kStepNs, camPose(i, {}));
    EXPECT_GT(view.version(), lastVersion);
    lastVersion = view.version();
  }
  EXPECT_LE(view.ateRuns(), 400U / 10U);
  EXPECT_GE(view.ateRuns(), 5U);
  ASSERT_TRUE(view.ate().has_value());
}

TEST(TrajectoryView, TopDownPathsMatchTheThreeDimensionalOnes) {
  const Sophus::SE3d offset(Sophus::SO3d::rotZ(0.3), Eigen::Vector3d(1.0, 2.0, 3.0));
  TrajectoryView view({.groundTruthSpacing = 0.0});
  EXPECT_FALSE(view.latestPose().has_value());
  EXPECT_FALSE(view.bounds().valid);
  view.setGroundTruth(makeGroundTruth(40), bodyInCam());
  for (int i = 0; i < 40; ++i) view.addEstimatedPose(1'000'000'000 + i * kStepNs, camPose(i, offset));

  ASSERT_EQ(view.estimatedTopDown().size(), 40U);
  ASSERT_EQ(view.groundTruthTopDown().size(), 40U);
  for (std::size_t i = 0; i < 40; ++i) {  // exact estimate: both paths coincide (the same alignment as the 3D view)
    EXPECT_NEAR(view.estimatedTopDown()[i].x, view.groundTruthTopDown()[i].x, 1e-6);
    EXPECT_NEAR(view.estimatedTopDown()[i].z, view.groundTruthTopDown()[i].z, 1e-6);
  }
  const Eigen::Vector3d last = camPose(39, offset).translation();
  EXPECT_NEAR(view.estimatedTopDown().back().x, last.x(), 1e-9);
  EXPECT_NEAR(view.estimatedTopDown().back().z, last.z(), 1e-9);
  ASSERT_TRUE(view.latestPose().has_value());
  EXPECT_TRUE(view.latestPose()->translation().isApprox(last));
  ASSERT_TRUE(view.bounds().valid);
  EXPECT_LE(view.bounds().min[0], static_cast<float>(last.x()));
  EXPECT_GE(view.bounds().max[0], static_cast<float>(last.x()));
}

TEST(TrajectoryView, SettingGroundTruthLaterRebuildsTheBounds) {
  TrajectoryView view;
  for (int i = 0; i < 5; ++i) view.addEstimatedPose(1'000'000'000 + i * kStepNs, camPose(i, {}));
  ASSERT_TRUE(view.bounds().valid);
  view.setGroundTruth(makeGroundTruth(5), bodyInCam());
  EXPECT_EQ(view.estimatedTopDown().size(), 5U);
  EXPECT_TRUE(view.bounds().valid);
}

}  // namespace

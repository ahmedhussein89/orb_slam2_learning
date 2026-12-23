// Fixed-scale Sim3 (= SE3) refinement of two keyframes from matched map points, the original's `OptimizeSim3` with the
// scale held at 1 (stereo: `bFixScale = true`). Each match is a point seen in camera 1 (3D `p1`, pixel `uv1`) and in
// camera 2 (`p2`, `uv2`); the variable is `t12` with `p1 = t12 * p2`. The residuals are the two reprojection errors:
// `t12 * p2` projected into image 1 against `uv1`, and `t12^-1 * p1` projected into image 2 against `uv2`.
//
// Pure function over plain structs (no map IDs): `optim` does not depend on `map`.
#pragma once

#include "optim/pose_optimizer.hpp"

#include <sophus/se3.hpp>

#include <Eigen/Core>
#include <span>
#include <vector>

namespace orb::optim {

struct RelativePoseMatch final {
  Eigen::Vector3d p1 = Eigen::Vector3d::Zero();  ///< Point in the frame of camera 1 [m].
  Eigen::Vector3d p2 = Eigen::Vector3d::Zero();  ///< The same point in the frame of camera 2 [m].
  Eigen::Vector2d uv1 = Eigen::Vector2d::Zero();
  Eigen::Vector2d uv2 = Eigen::Vector2d::Zero();
  double invSigma2One = 1.0;  ///< 1 / sigma^2 of the keypoint in image 1 (pyramid level).
  double invSigma2Two = 1.0;  ///< The same for image 2.
};

inline constexpr int kRelativePoseIterations = 5;
inline constexpr double kRelativePoseChi2 = 10.0;
inline constexpr int kRelativePoseMinInliers = 10;

struct RelativePoseParams final {
  int iterations = kRelativePoseIterations;  ///< Ceres iterations of round 1; round 2 gets twice that after a rejection
                                             ///< (the original: 5, then 10).
  double chi2 =
      kRelativePoseChi2;  ///< Gate (`th2` of the original): a match with a larger weighted squared error is dropped.
  int minInliers =
      kRelativePoseMinInliers;  ///< Fewer inliers after the first round: the optimization failed (0 inliers returned).
  int numThreads = 1;
};

struct RelativePoseResult final {
  Sophus::SE3d t12;           ///< Refined `p1 = t12 * p2` (the input when it failed).
  std::vector<bool> inliers;  ///< One flag per match.
  int numInliers = 0;         ///< 0 if fewer than `minInliers` matches survived the first round.
};

/// Round 1: all matches, Huber loss (delta = sqrt(chi2)). Matches whose error in either image exceeds `chi2` (or whose
/// point is behind a camera) are dropped; round 2 re-optimizes the rest with the same loss, and the matches are
/// classified once more with the final pose, except that a match dropped in round 1 stays dropped: `inliers` /
/// `numInliers` are that result. Deterministic.
[[nodiscard]] RelativePoseResult optimizeRelativePose(std::span<const RelativePoseMatch> matches,
                                                      const PinholeStereo& cam, const Sophus::SE3d& initial,
                                                      const RelativePoseParams& params = {});

}  // namespace orb::optim

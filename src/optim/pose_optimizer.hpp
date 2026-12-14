// Motion-only bundle adjustment ("pose optimization"): map points are fixed, only the camera pose is refined.
//
// Pure function over plain structs: no map, no locks, no globals, deterministic (docs/architecture.md, section 4).
#pragma once

#include <sophus/se3.hpp>

#include <Eigen/Core>
#include <cmath>
#include <span>
#include <vector>

namespace orb::optim {

/// Rectified pinhole stereo intrinsics. bf = baseline * fx (the disparity of a point at depth z is bf / z pixels).
struct PinholeStereo final {
  double fx = 0.0;
  double fy = 0.0;
  double cx = 0.0;
  double cy = 0.0;
  double bf = 0.0;
};

/// One map point seen in the frame whose pose is optimized.
struct PoseObservation final {
  Eigen::Vector3d pointW = Eigen::Vector3d::Zero();  ///< Map point, world frame.
  Eigen::Vector2d uv = Eigen::Vector2d::Zero();      ///< Left-image pixel (undistorted).
  double uRight = -1.0;                              ///< Right-image u; < 0 => monocular (2 DOF), else stereo (3 DOF).
  double invSigma2 = 1.0;                            ///< 1 / sigma^2 of the keypoint's pyramid level.
};

/// Settings of `optimizePose`. Defaults follow the original ORB-SLAM2 `PoseOptimization` (4 rounds of 10 iterations,
/// Huber in the first three rounds only, chi-square 95 % gates).
struct PoseOptimizerParams final {
  int rounds = 4;               ///< Outer rounds; each ends with an outlier classification.
  int iterationsPerRound = 10;  ///< Gauss-Newton iterations per round.
  /// Outlier thresholds on the weighted squared reprojection error (chi-square, 95 %): 3 DOF stereo, 2 DOF mono.
  double chi2Stereo = 7.815;
  double chi2Mono = 5.991;
  /// Huber kernel half-width (in sigmas) = sqrt(chi2 threshold).
  double huberDeltaStereo = std::sqrt(7.815);
  double huberDeltaMono = std::sqrt(5.991);
  /// The Huber kernel is used in the first `huberRounds` rounds only (rounds 0-2 with the default 3); later rounds run
  /// plain least squares on the (by then clean) inliers. Use `rounds` or more to keep Huber in every round.
  int huberRounds = 3;
};

struct PoseResult final {
  Sophus::SE3d tcw;            ///< Refined world -> camera pose (the initial pose if nothing could be optimized).
  std::vector<bool> isInlier;  ///< One flag per observation.
  int numInliers = 0;
};

/// Refines Tcw (world -> camera) by Gauss-Newton on SE3 with left perturbation, Huber IRLS weights, and `rounds` rounds
/// of chi-square outlier rejection. Observations flagged as outliers are skipped in the next round's optimization but
/// are re-evaluated (and may come back) at the end of every round. Points with z <= 0 are always outliers. Each round
/// continues from the pose the previous round refined.
/// With fewer than 3 observations the initial pose is returned with numInliers = 0. If the normal equations become
/// singular (degenerate geometry, e.g. all points on one line) the optimization stops there and keeps the pose reached.
PoseResult optimizePose(const Sophus::SE3d& initialTcw, std::span<const PoseObservation> obs, const PinholeStereo& cam,
                        const PoseOptimizerParams& params = {});

}  // namespace orb::optim

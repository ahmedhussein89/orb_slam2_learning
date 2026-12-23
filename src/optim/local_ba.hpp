// Stereo local bundle adjustment: refines keyframe poses and map points together, with the reprojection error of
// every stereo (or mono) observation. Solved with Ceres (DENSE_SCHUR: the points are eliminated, the poses form the
// reduced system).
//
// Pure function over plain structs, indices only (no map IDs): `optim` does not depend on `map` (docs/architecture.md,
// section 5). The caller (mapping) builds the problem from the map under a shared lock, calls `localBundleAdjustment`
// with no lock held, then applies the result under an exclusive lock.
#pragma once

#include "optim/pose_optimizer.hpp"

#include <sophus/se3.hpp>

#include <Eigen/Core>
#include <cmath>
#include <cstdint>
#include <functional>
#include <stop_token>
#include <vector>

namespace orb::optim {

inline constexpr int kDefaultIterationsRobust = 5;
inline constexpr int kDefaultIterationsFinal = 10;
inline constexpr double kChi2Stereo = 7.815;  // 95 % quantile, 3 DOF
inline constexpr double kChi2Mono = 5.991;    // 95 % quantile, 2 DOF

/// One keyframe of the problem.
struct BaKeyFrame final {
  Sophus::SE3d tcw;    ///< World -> camera pose.
  bool fixed = false;  ///< Fixed keyframes keep their pose but their observations still constrain the points.
};

/// One keypoint of a keyframe that observes a point.
struct BaObservation final {
  std::uint32_t keyFrame = 0;                    ///< Index into `LocalBaProblem::keyFrames`.
  std::uint32_t point = 0;                       ///< Index into `LocalBaProblem::points`.
  Eigen::Vector2d uv = Eigen::Vector2d::Zero();  ///< Left-image pixel (undistorted).
  double uRight = -1.0;                          ///< Right-image u; < 0 => monocular (2 residuals), else stereo (3).
  double invSigma2 = 1.0;                        ///< 1 / sigma^2 of the keypoint's pyramid level.
};

struct LocalBaProblem final {
  std::vector<BaKeyFrame> keyFrames;
  std::vector<Eigen::Vector3d> points;  ///< World frame.
  std::vector<BaObservation> observations;
};

/// Defaults follow the original ORB-SLAM2 local BA: 5 robust iterations, outlier rejection, then 10 plain iterations on
/// the inliers; chi-square (95 %) gates and Huber widths as in `PoseOptimizerParams`.
struct LocalBaParams final {
  int iterationsRobust =
      kDefaultIterationsRobust;  ///< Max Levenberg-Marquardt iterations of round 1 (Huber loss, all observations).
  int iterationsFinal = kDefaultIterationsFinal;  ///< Max iterations of round 2 (plain least squares, inliers only).
  double chi2Stereo = kChi2Stereo;
  double chi2Mono = kChi2Mono;
  double huberDeltaStereo = std::sqrt(kChi2Stereo);
  double huberDeltaMono = std::sqrt(kChi2Mono);
  int numThreads = 1;  ///< Ceres threads. 1 keeps the result deterministic.
  /// SPARSE_SCHUR instead of DENSE_SCHUR for the reduced camera system (global BA: hundreds of keyframes make the dense
  /// reduced system too big). Falls back to DENSE_SCHUR if Ceres has no sparse library.
  bool sparseSchur = false;
  /// Huber loss in round 1 (default). Off: plain least squares on all observations (the original's global BA after a
  /// loop, `bRobust = false`).
  bool robustFirstRound = true;
  /// Called with the iteration number after every Ceres iteration, before the stop token is polled (progress hook;
  /// tests use it to stop the solve at a known iteration). Empty = none.
  std::function<void(int)> onIteration;
};

struct LocalBaResult final {
  std::vector<Sophus::SE3d> poses;      ///< Refined poses, same order as the problem (fixed ones unchanged).
  std::vector<Eigen::Vector3d> points;  ///< Refined points, same order as the problem.
  std::vector<std::uint32_t> outliers;  ///< Indices of observations to remove (ascending), see below.
  int numInliers = 0;                   ///< Observations that are not outliers.
  /// True if the stop token fired. Then the rest of the solve was skipped (including round 2), `poses` and `points`
  /// hold the last iterate Ceres reached and `outliers` are classified from it, as in the original, which writes the
  /// partial result back: local mapping applies it. If the token was already set at the start the result is the
  /// input with no outliers. Global BA still discards a stopped result.
  bool stopped = false;
};

/// Local BA of `problem`.
///
/// Round 1 optimizes all observations with a Huber loss. Then every observation whose weighted squared reprojection
/// error exceeds the chi-square gate (mono 2 DOF, stereo 3 DOF), or whose point is behind the camera, is dropped, and
/// round 2 re-optimizes the inliers without a robust loss. Finally all observations (also the dropped ones) are
/// classified once more with the refined state: those over the gate or with non-positive depth are `outliers`.
/// Observations with an out-of-range index are always outliers. Keyframes or points without any usable observation
/// keep their input value. Nothing is optimized if every keyframe that has observations is fixed.
/// `stopToken` is polled once per Ceres iteration; when it fires the solver stops with the iterate it has (see
/// `LocalBaResult::stopped`).
LocalBaResult localBundleAdjustment(const LocalBaProblem& problem, const PinholeStereo& cam,
                                    const LocalBaParams& params = {}, std::stop_token stopToken = {});

}  // namespace orb::optim

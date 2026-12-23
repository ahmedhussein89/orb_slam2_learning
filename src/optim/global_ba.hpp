// Global bundle adjustment: all keyframes and map points of a problem are refined together, only the first keyframe
// is held fixed (gauge). It is `localBundleAdjustment` with that fixed set and a sparse Schur solver, so the stereo
// reprojection residual is the same. Pure function over plain structs (no map IDs): the loop closing thread builds the
// problem from the map under a shared lock, calls this with no lock held, and merges the result under an exclusive
// lock (keyframes and points added meanwhile are propagated by the caller).
#pragma once

#include "optim/local_ba.hpp"
#include "optim/pose_optimizer.hpp"

#include <stop_token>

namespace orb::optim {

inline constexpr int kDefaultIterationsGlobal = 10;

struct GlobalBaParams final {
  /// Max Levenberg-Marquardt iterations on all observations (the original runs 10 for a loop).
  int iterations = kDefaultIterationsGlobal;
  /// Huber loss. The original's global BA after a loop is not robust (`bRobust = false`): plain least squares.
  bool robust = false;
  /// Also run a second round of `iterations` plain least-squares steps on the inliers, as local BA does.
  bool refineInliers = false;
  double chi2Stereo = kChi2Stereo;
  double chi2Mono = kChi2Mono;
  int numThreads = 1;  ///< Ceres threads. 1 keeps the result deterministic.
};

/// Optimizes every keyframe pose (except `keyFrames[0]`, which is held) and every point of `problem`. The `fixed`
/// flags of the input are ignored. The result has the layout of `LocalBaResult` (`outliers` are classified at the end
/// with the chi-square gates; they are reported, not removed from the optimization unless `refineInliers`).
/// `stopToken` is polled once per Ceres iteration (the stop flag of the loop closing thread); on a stop the result has
/// `stopped = true` and should be discarded.
LocalBaResult globalBundleAdjustment(const LocalBaProblem& problem, const PinholeStereo& cam,
                                     const GlobalBaParams& params = {}, std::stop_token stopToken = {});

}  // namespace orb::optim

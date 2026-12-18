#include "optim/pose_optimizer.hpp"

#include "optim/pose_residual.hpp"
#include "optim/spd_solve.hpp"

#include <cmath>
#include <cstddef>
#include <limits>
#include <optional>
#include <span>
#include <utility>

namespace orb::optim {
namespace {

constexpr std::size_t kMinObservations = 3;
constexpr double kStepConvergence = 1e-10;  // stop Gauss-Newton when the step is this small

// Huber IRLS weight for a weighted squared error `chi2` (so sqrt(chi2) is the error in sigmas):
// quadratic cost inside delta, linear outside. The weight w turns the quadratic cost into the Huber one.
double huberWeight(double chi2, double delta) {
  const double e = std::sqrt(chi2);
  return e <= delta ? 1.0 : delta / e;
}

// Weighted squared error of one observation at pose `tcw`; infinity for points behind the camera.
double chi2Of(const detail::Linearization& lin, double invSigma2) {
  if (!lin.valid) return std::numeric_limits<double>::infinity();
  return invSigma2 * lin.residual.squaredNorm();
}

// One round: Gauss-Newton on the observations flagged in `active`, starting at `tcw`.
Sophus::SE3d gaussNewton(Sophus::SE3d tcw, std::span<const PoseObservation> obs, const PinholeStereo& cam,
                         const std::vector<bool>& active, bool useHuber, const PoseOptimizerParams& params) {
  for (int it = 0; it < params.iterationsPerRound; ++it) {
    detail::Matrix6d hessian = detail::Matrix6d::Zero();
    detail::Vector6d gradient = detail::Vector6d::Zero();
    for (std::size_t i = 0; i < obs.size(); ++i) {
      if (!active[i]) continue;
      const detail::Linearization lin = detail::linearize(tcw, obs[i], cam);
      if (!lin.valid) continue;  // crossed behind the camera mid-iteration: drop it for this iteration
      double w = obs[i].invSigma2;
      if (useHuber) {
        const double delta = lin.dof == 3 ? params.huberDeltaStereo : params.huberDeltaMono;
        w *= huberWeight(chi2Of(lin, obs[i].invSigma2), delta);
      }
      // Rows beyond `dof` are zero, so using the full 3x6 block is exact for mono too.
      hessian.noalias() += w * lin.jacobian.transpose() * lin.jacobian;
      gradient.noalias() += w * lin.jacobian.transpose() * lin.residual;
    }
    // Normal equations H * delta = -J^T W r. Stop when they are singular (e.g. too few or degenerate observations).
    const std::optional<detail::Vector6d> step = detail::solveSpd6(hessian, -gradient);
    if (!step) break;
    const detail::Vector6d& delta = *step;
    tcw = Sophus::SE3d::exp(delta) * tcw;  // left perturbation
    if (delta.norm() < kStepConvergence) break;
  }
  return tcw;
}

}  // namespace

PoseResult optimizePose(const Sophus::SE3d& initialTcw, std::span<const PoseObservation> obs, const PinholeStereo& cam,
                        const PoseOptimizerParams& params) {
  PoseResult result;
  result.tcw = initialTcw;
  result.isInlier = std::vector<bool>(obs.size(), false);
  if (obs.size() < kMinObservations) return result;

  // Every observation takes part in the first round; later rounds skip the ones classified as outliers.
  std::vector<bool> active(obs.size(), true);
  Sophus::SE3d tcw = initialTcw;

  for (int round = 0; round < params.rounds; ++round) {
    tcw = gaussNewton(tcw, obs, cam, active, round < params.huberRounds, params);

    // Re-evaluate ALL observations (also the ones skipped in this round): an outlier may become an inlier again once
    // the pose has improved.
    int numInliers = 0;
    for (std::size_t i = 0; i < obs.size(); ++i) {
      const detail::Linearization lin = detail::linearize(tcw, obs[i], cam);
      const double limit = obs[i].uRight >= 0.0 ? params.chi2Stereo : params.chi2Mono;
      const bool inlier = lin.valid && chi2Of(lin, obs[i].invSigma2) <= limit;
      active[i] = inlier;
      numInliers += inlier ? 1 : 0;
    }
    result.isInlier = active;
    result.numInliers = numInliers;
    if (std::cmp_less(numInliers, kMinObservations)) break;  // too little left to constrain a pose
  }
  result.tcw = tcw;
  return result;
}

}  // namespace orb::optim

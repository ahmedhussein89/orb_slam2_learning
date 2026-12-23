#include "optim/relative_pose.hpp"

#include "optim/pose_block.hpp"

#include <ceres/ceres.h>
#include <ceres/manifold.h>
#include <ceres/product_manifold.h>
#include <sophus/se3.hpp>

#include <Eigen/Core>
#include <Eigen/Geometry>
#include <cmath>
#include <cstddef>
#include <iterator>
#include <limits>
#include <span>
#include <vector>

namespace orb::optim {
namespace {

using detail::fromBlock;
using detail::kPoseSize;
using detail::kQuatSize;
using detail::PoseBlock;
using detail::toBlock;

constexpr int kResidualSize = 2;

// Pixel error of `point` (in the frame the pose maps INTO) against `uv`, weighted by sqrt(1 / sigma^2). `forward`:
// `t12 * p2` in image 1; otherwise `t12^-1 * p1` in image 2. A point behind the camera gives a zero residual here and
// is classified as an outlier afterwards.
struct ReprojectionCost final {
  Eigen::Vector3d point;
  Eigen::Vector2d uv;
  PinholeStereo cam;
  double weight = 1.0;  // sqrt(invSigma2)
  bool forward = true;

  template <class T>
  bool operator()(const T* pose, T* residuals) const {
    const Sophus::SE3<T> t12(Eigen::Map<const Eigen::Quaternion<T>>(pose).normalized(),
                             Eigen::Map<const Eigen::Matrix<T, 3, 1>>(std::next(pose, kQuatSize)));
    Eigen::Matrix<T, 3, 1> pc;
    if (forward) {
      pc = t12 * point.template cast<T>();
    } else {
      pc = t12.inverse() * point.template cast<T>();
    }
    Eigen::Map<Eigen::Matrix<T, kResidualSize, 1>> out(residuals);
    if (pc.z() <= T(0.0)) {
      out.setZero();
      return true;
    }
    const T u = T(cam.fx) * pc.x() / pc.z() + T(cam.cx);
    const T v = T(cam.fy) * pc.y() / pc.z() + T(cam.cy);
    out[0] = T(weight) * (u - T(uv.x()));
    out[1] = T(weight) * (v - T(uv.y()));
    return true;
  }
};

// Ceres takes ownership of the returned cost function (AddResidualBlock), so the owning `new` is unavoidable.
// NOLINTBEGIN(cppcoreguidelines-owning-memory)
ceres::CostFunction* makeCost(const ReprojectionCost& cost) {
  return new ceres::AutoDiffCostFunction<ReprojectionCost, kResidualSize, kPoseSize>(new ReprojectionCost(cost));
}
// NOLINTEND(cppcoreguidelines-owning-memory)

ReprojectionCost costOf(const RelativePoseMatch& match, const PinholeStereo& cam, bool forward) {
  return {.point = forward ? match.p2 : match.p1,
          .uv = forward ? match.uv1 : match.uv2,
          .cam = cam,
          .weight = std::sqrt(forward ? match.invSigma2One : match.invSigma2Two),
          .forward = forward};
}

// Weighted squared pixel error; infinity if the point is behind the camera.
double chi2Of(const ReprojectionCost& cost, const Sophus::SE3d& t12) {
  const Eigen::Vector3d pc = cost.forward ? t12 * cost.point : t12.inverse() * cost.point;
  if (pc.z() <= 0.0) {
    return std::numeric_limits<double>::infinity();
  }
  const double du = (cost.cam.fx * pc.x() / pc.z()) + cost.cam.cx - cost.uv.x();
  const double dv = (cost.cam.fy * pc.y() / pc.z()) + cost.cam.cy - cost.uv.y();
  return cost.weight * cost.weight * ((du * du) + (dv * dv));
}

Sophus::SE3d solveRound(std::span<const RelativePoseMatch> matches, const std::vector<bool>& active,
                        const PinholeStereo& cam, const Sophus::SE3d& start, const RelativePoseParams& params,
                        int iterations) {
  PoseBlock block = toBlock(start);
  ceres::Problem::Options problemOptions;
  problemOptions.manifold_ownership = ceres::DO_NOT_TAKE_OWNERSHIP;
  problemOptions.loss_function_ownership = ceres::DO_NOT_TAKE_OWNERSHIP;
  ceres::Problem problem(problemOptions);
  ceres::ProductManifold<ceres::EigenQuaternionManifold, ceres::EuclideanManifold<3>> poseManifold;
  ceres::HuberLoss huber(std::sqrt(params.chi2));
  problem.AddParameterBlock(block.data(), kPoseSize, &poseManifold);
  for (std::size_t i = 0; i < matches.size(); ++i) {
    if (!active.at(i)) {
      continue;
    }
    problem.AddResidualBlock(makeCost(costOf(matches[i], cam, true)), &huber, block.data());
    problem.AddResidualBlock(makeCost(costOf(matches[i], cam, false)), &huber, block.data());
  }
  ceres::Solver::Options options;
  options.linear_solver_type = ceres::DENSE_QR;
  options.max_num_iterations = iterations;
  options.num_threads = params.numThreads;
  options.logging_type = ceres::SILENT;
  ceres::Solver::Summary summary;
  ceres::Solve(options, &problem, &summary);
  return summary.termination_type == ceres::FAILURE ? start : fromBlock(block);
}

}  // namespace

RelativePoseResult optimizeRelativePose(std::span<const RelativePoseMatch> matches, const PinholeStereo& cam,
                                        const Sophus::SE3d& initial, const RelativePoseParams& params) {
  RelativePoseResult result;
  result.t12 = initial;
  result.inliers = std::vector<bool>(matches.size(), false);
  std::vector<bool> active(matches.size(), true);

  // Round 1 on everything, then drop what the refined pose does not explain, round 2 on the rest (10 iterations after
  // a rejection, else 5, as the original); the result is classified once more with the final pose, but a match
  // rejected in round 1 stays rejected (the original never revives its edges). That count and those flags are returned.
  const auto classify = [&](const Sophus::SE3d& pose, const std::vector<bool>& allowed) {
    int kept = 0;
    for (std::size_t i = 0; i < matches.size(); ++i) {
      active[i] = allowed[i] && chi2Of(costOf(matches[i], cam, true), pose) <= params.chi2 &&
                  chi2Of(costOf(matches[i], cam, false), pose) <= params.chi2;
      kept += active[i] ? 1 : 0;
    }
    return kept;
  };
  Sophus::SE3d pose = solveRound(matches, active, cam, initial, params, params.iterations);
  const std::vector<bool> allRound(matches.size(), true);
  const int keptRound1 = classify(pose, allRound);
  if (keptRound1 < params.minInliers) {
    return result;
  }
  const std::vector<bool> round1 = active;
  const bool rejected = keptRound1 < static_cast<int>(matches.size());
  pose = solveRound(matches, active, cam, pose, params, rejected ? 2 * params.iterations : params.iterations);
  result.t12 = pose;
  result.numInliers = classify(pose, round1);
  result.inliers = active;
  return result;
}

}  // namespace orb::optim

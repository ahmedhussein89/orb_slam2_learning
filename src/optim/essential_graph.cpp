#include "optim/essential_graph.hpp"

#include "optim/pose_block.hpp"

#include <ceres/ceres.h>
#include <ceres/manifold.h>
#include <ceres/product_manifold.h>
#include <sophus/se3.hpp>

#include <Eigen/Core>
#include <Eigen/Geometry>
#include <cstddef>
#include <expected>
#include <iterator>
#include <stop_token>
#include <utility>
#include <vector>

namespace orb::optim {
namespace {

using detail::fromBlock;
using detail::kPoseSize;
using detail::kQuatSize;
using detail::PoseBlock;
using detail::toBlock;

constexpr int kResidualSize = 6;

// log(measured * Tiw * Tjw^-1): zero when the estimated relative pose equals the measured one. Sophus' log works on
// ceres::Jet, so the Jacobians come from automatic differentiation.
struct RelativePoseCost final {
  Sophus::SE3d measured;

  template <class T>
  bool operator()(const T* poseI, const T* poseJ, T* residuals) const {
    const Sophus::SE3<T> tiw(Eigen::Map<const Eigen::Quaternion<T>>(poseI).normalized(),
                             Eigen::Map<const Eigen::Matrix<T, 3, 1>>(std::next(poseI, kQuatSize)));
    const Sophus::SE3<T> tjw(Eigen::Map<const Eigen::Quaternion<T>>(poseJ).normalized(),
                             Eigen::Map<const Eigen::Matrix<T, 3, 1>>(std::next(poseJ, kQuatSize)));
    Eigen::Map<Eigen::Matrix<T, kResidualSize, 1>> residualVec(residuals);
    residualVec = (measured.template cast<T>() * tiw * tjw.inverse()).log();
    return true;
  }
};

// Ceres takes ownership of the returned cost function (AddResidualBlock), so the owning `new` is unavoidable.
// NOLINTBEGIN(cppcoreguidelines-owning-memory)
ceres::CostFunction* makeCost(const Sophus::SE3d& measured) {
  return new ceres::AutoDiffCostFunction<RelativePoseCost, kResidualSize, kPoseSize, kPoseSize>(
      new RelativePoseCost{.measured = measured});
}
// NOLINTEND(cppcoreguidelines-owning-memory)

class StopCallback final : public ceres::IterationCallback {
 public:
  explicit StopCallback(std::stop_token token) : stopToken(std::move(token)) {}
  ceres::CallbackReturnType operator()(const ceres::IterationSummary& /*summary*/) override {
    if (stopToken.stop_requested()) {
      fired = true;
      return ceres::SOLVER_ABORT;
    }
    return ceres::SOLVER_CONTINUE;
  }
  [[nodiscard]] bool wasStopped() const { return fired; }

 private:
  std::stop_token stopToken;
  bool fired = false;
};

}  // namespace

std::expected<EssentialGraphResult, EssentialGraphError> optimizeEssentialGraph(const EssentialGraphProblem& problem,
                                                                                const EssentialGraphParams& params,
                                                                                std::stop_token stopToken) {
  const std::size_t count = problem.keyFrames.size();
  for (const EgEdge& edge : problem.edges) {
    if (edge.i >= count || edge.j >= count || edge.i == edge.j) {
      return std::unexpected(EssentialGraphError::invalidEdgeIndex);
    }
  }

  EssentialGraphResult result;
  std::vector<PoseBlock> poses;
  poses.reserve(count);
  for (const EgKeyFrame& keyFrame : problem.keyFrames) {
    poses.push_back(toBlock(keyFrame.tcw));
  }

  if (!problem.edges.empty() && !stopToken.stop_requested()) {
    ceres::Problem::Options problemOptions;
    problemOptions.manifold_ownership = ceres::DO_NOT_TAKE_OWNERSHIP;
    ceres::Problem ceresProblem(problemOptions);
    ceres::ProductManifold<ceres::EigenQuaternionManifold, ceres::EuclideanManifold<3>> poseManifold;

    std::vector<bool> added(count, false);
    bool anyFixed = false;
    auto addPose = [&](std::uint32_t index) {
      if (!added.at(index)) {
        added.at(index) = true;
        ceresProblem.AddParameterBlock(poses.at(index).data(), kPoseSize, &poseManifold);
        if (problem.keyFrames.at(index).fixed) {
          ceresProblem.SetParameterBlockConstant(poses.at(index).data());
          anyFixed = true;
        }
      }
    };
    for (const EgEdge& edge : problem.edges) {
      addPose(edge.i);
      addPose(edge.j);
      ceresProblem.AddResidualBlock(makeCost(edge.measured), nullptr, poses.at(edge.i).data(), poses.at(edge.j).data());
    }
    if (!anyFixed) {
      ceresProblem.SetParameterBlockConstant(poses.at(problem.edges.front().i).data());
    }

    StopCallback callback(std::move(stopToken));
    ceres::Solver::Options options;
    if (ceres::IsSparseLinearAlgebraLibraryTypeAvailable(ceres::EIGEN_SPARSE)) {
      options.linear_solver_type = ceres::SPARSE_NORMAL_CHOLESKY;
      options.sparse_linear_algebra_library_type = ceres::EIGEN_SPARSE;
    } else {
      options.linear_solver_type = ceres::DENSE_QR;
    }
    options.max_num_iterations = params.maxIterations;
    options.num_threads = params.numThreads;
    options.logging_type = ceres::SILENT;
    options.callbacks.push_back(&callback);
    ceres::Solver::Summary summary;
    ceres::Solve(options, &ceresProblem, &summary);
    if (summary.termination_type == ceres::FAILURE) {
      return std::unexpected(EssentialGraphError::solverFailed);
    }
    result.stopped = callback.wasStopped();
    result.initialCost = summary.initial_cost;
    result.finalCost = summary.final_cost;
    result.iterations = static_cast<int>(summary.iterations.size()) - 1;
  } else {
    result.stopped = stopToken.stop_requested();
  }

  result.poses.reserve(count);
  for (const PoseBlock& block : poses) {
    result.poses.push_back(fromBlock(block));
  }
  return result;
}

}  // namespace orb::optim

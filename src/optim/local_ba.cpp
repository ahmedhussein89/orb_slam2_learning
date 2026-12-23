#include "optim/local_ba.hpp"

#include "optim/pose_block.hpp"
#include "optim/pose_optimizer.hpp"

#include <ceres/ceres.h>
#include <ceres/manifold.h>
#include <ceres/product_manifold.h>
#include <sophus/se3.hpp>

#include <Eigen/Core>
#include <Eigen/Geometry>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <iterator>
#include <limits>
#include <memory>
#include <stop_token>
#include <utility>
#include <vector>

namespace orb::optim {
namespace {

constexpr int kPointSize = 3;
constexpr double kMinDepth = 1e-9;
using detail::fromBlock;
using detail::kPoseSize;
using detail::kQuatSize;
using detail::PoseBlock;
using detail::toBlock;
using PointBlock = std::array<double, kPointSize>;

// sqrt(invSigma2) * (measurement - projection). Fails (returns false) for points at or behind the camera plane; Ceres
// treats that as an invalid step.
template <bool Stereo>
struct ReprojectionCost final {
  const BaObservation* obs;
  const PinholeStereo* cam;

  template <class T>
  bool operator()(const T* pose, const T* point, T* residuals) const {
    const Eigen::Map<const Eigen::Quaternion<T>> rotation(pose);
    const Eigen::Map<const Eigen::Matrix<T, 3, 1>> translation(std::next(pose, kQuatSize));
    const Eigen::Map<const Eigen::Matrix<T, 3, 1>> pointW(point);
    const Eigen::Matrix<T, 3, 1> pointCam = (rotation * pointW) + translation;
    if (pointCam.z() <= T(kMinDepth)) {
      return false;
    }
    const T invZ = T(1.0) / pointCam.z();
    const T pixelU = (T(cam->fx) * pointCam.x() * invZ) + T(cam->cx);
    const T pixelV = (T(cam->fy) * pointCam.y() * invZ) + T(cam->cy);
    const double weight = std::sqrt(obs->invSigma2);
    Eigen::Map<Eigen::Matrix<T, Stereo ? 3 : 2, 1>> residualVec(residuals);
    residualVec(0) = T(weight) * (T(obs->uv.x()) - pixelU);
    residualVec(1) = T(weight) * (T(obs->uv.y()) - pixelV);
    if constexpr (Stereo) {
      residualVec(2) = T(weight) * (T(obs->uRight) - (pixelU - (T(cam->bf) * invZ)));
    }
    return true;
  }
};

// Ceres takes ownership of the returned cost function (AddResidualBlock), so the owning `new` is unavoidable.
// NOLINTBEGIN(cppcoreguidelines-owning-memory)
ceres::CostFunction* makeCost(const BaObservation& obs, const PinholeStereo& cam) {
  if (obs.uRight >= 0.0) {
    return new ceres::AutoDiffCostFunction<ReprojectionCost<true>, 3, kPoseSize, kPointSize>(
        new ReprojectionCost<true>{.obs = &obs, .cam = &cam});
  }
  return new ceres::AutoDiffCostFunction<ReprojectionCost<false>, 2, kPoseSize, kPointSize>(
      new ReprojectionCost<false>{.obs = &obs, .cam = &cam});
}
// NOLINTEND(cppcoreguidelines-owning-memory)

// Ends the solver as soon as the stop token fires. Ceres keeps the current iterate on a successful termination (an
// abort would restore the starting values), so the caller gets the partial progress, as the original does.
class StopCallback final : public ceres::IterationCallback {
 public:
  StopCallback(std::stop_token token, std::function<void(int)> iterationHook)
      : stopToken(std::move(token)), hook(std::move(iterationHook)) {}
  ceres::CallbackReturnType operator()(const ceres::IterationSummary& summary) override {
    if (hook) {
      hook(summary.iteration);
    }
    if (stopToken.stop_requested()) {
      fired = true;
      return ceres::SOLVER_TERMINATE_SUCCESSFULLY;
    }
    return ceres::SOLVER_CONTINUE;
  }
  [[nodiscard]] bool wasStopped() const { return fired; }

 private:
  std::stop_token stopToken;
  std::function<void(int)> hook;
  bool fired = false;
};

// Weighted squared reprojection error; infinity for a point at or behind the camera plane.
double chi2Of(const PoseBlock& poseBlock, const PointBlock& pointBlock, const BaObservation& obs,
              const PinholeStereo& cam) {
  const Eigen::Vector3d pointCam = fromBlock(poseBlock) * Eigen::Map<const Eigen::Vector3d>(pointBlock.data());
  if (pointCam.z() <= kMinDepth) {
    return std::numeric_limits<double>::infinity();
  }
  const double invZ = 1.0 / pointCam.z();
  const double pixelU = (cam.fx * pointCam.x() * invZ) + cam.cx;
  const double pixelV = (cam.fy * pointCam.y() * invZ) + cam.cy;
  double sum = ((obs.uv.x() - pixelU) * (obs.uv.x() - pixelU)) + ((obs.uv.y() - pixelV) * (obs.uv.y() - pixelV));
  if (obs.uRight >= 0.0) {
    const double deltaU = obs.uRight - (pixelU - (cam.bf * invZ));
    sum += deltaU * deltaU;
  }
  return obs.invSigma2 * sum;
}

// The working state of one run: parameter blocks (Ceres changes them in place) and the observation flags.
class Solver final {
 public:
  Solver(const LocalBaProblem& input, const PinholeStereo& camera, const LocalBaParams& settings, std::stop_token token)
      : problem(&input), cam(camera), params(settings), callback(std::move(token), settings.onIteration) {
    poses.reserve(input.keyFrames.size());
    for (const BaKeyFrame& keyFrame : input.keyFrames) {
      poses.push_back(toBlock(keyFrame.tcw));
    }
    points.reserve(input.points.size());
    for (const Eigen::Vector3d& point : input.points) {
      points.push_back({point.x(), point.y(), point.z()});
    }
    active.assign(input.observations.size(), false);
  }

  LocalBaResult run() {
    // Round 1: everything that can be projected, Huber loss. Round 2: the inliers of round 1, plain least squares.
    classify(/*startState=*/true);
    if (optimize(params.robustFirstRound, params.iterationsRobust)) {
      classify(/*startState=*/false);
      optimize(/*robust=*/false, params.iterationsFinal);
    }
    return finish();
  }

 private:
  [[nodiscard]] bool validIndices(const BaObservation& obs) const {
    return obs.keyFrame < poses.size() && obs.point < points.size();
  }

  [[nodiscard]] double gate(const BaObservation& obs) const {
    return obs.uRight >= 0.0 ? params.chi2Stereo : params.chi2Mono;
  }

  // Sets the active flags from the current state: valid indices and positive depth; unless `startState`, also the
  // chi2 gate. Every observation is re-evaluated, so a dropped one can come back.
  void classify(bool startState) {
    for (std::size_t i = 0; i < active.size(); ++i) {
      const BaObservation& obs = problem->observations.at(i);
      if (!validIndices(obs)) {
        active.at(i) = false;
        continue;
      }
      const double chi2 = chi2Of(poses.at(obs.keyFrame), points.at(obs.point), obs, cam);
      active.at(i) = startState ? std::isfinite(chi2) : chi2 <= gate(obs);
    }
  }

  // Runs Ceres on the active observations. Returns false if the stop token fired.
  bool optimize(bool robust, int maxIterations) {
    if (maxIterations <= 0) {
      return !callback.wasStopped();
    }
    ceres::Problem::Options problemOptions;
    problemOptions.loss_function_ownership = ceres::DO_NOT_TAKE_OWNERSHIP;
    problemOptions.manifold_ownership = ceres::DO_NOT_TAKE_OWNERSHIP;
    ceres::Problem ceresProblem(problemOptions);

    ceres::HuberLoss lossStereo(params.huberDeltaStereo);
    ceres::HuberLoss lossMono(params.huberDeltaMono);
    // Quaternion (Eigen layout) and translation each get their own local parameterization.
    ceres::ProductManifold<ceres::EigenQuaternionManifold, ceres::EuclideanManifold<3>> poseManifold;

    auto ordering = std::make_shared<ceres::ParameterBlockOrdering>();
    std::vector<bool> poseAdded(poses.size(), false);
    std::vector<bool> pointAdded(points.size(), false);
    bool anyFree = false;
    for (std::size_t i = 0; i < active.size(); ++i) {
      if (!active.at(i)) {
        continue;
      }
      const BaObservation& obs = problem->observations.at(i);
      double* pose = poses.at(obs.keyFrame).data();
      double* point = points.at(obs.point).data();
      if (!poseAdded.at(obs.keyFrame)) {
        poseAdded.at(obs.keyFrame) = true;
        ceresProblem.AddParameterBlock(pose, kPoseSize, &poseManifold);
        if (problem->keyFrames.at(obs.keyFrame).fixed) {
          ceresProblem.SetParameterBlockConstant(pose);
        } else {
          anyFree = true;
        }
        ordering->AddElementToGroup(pose, 1);
      }
      if (!pointAdded.at(obs.point)) {
        pointAdded.at(obs.point) = true;
        ceresProblem.AddParameterBlock(point, kPointSize);
        ordering->AddElementToGroup(point, 0);
      }
      ceres::LossFunction* loss = nullptr;
      if (robust) {
        loss = obs.uRight >= 0.0 ? &lossStereo : &lossMono;
      }
      ceresProblem.AddResidualBlock(makeCost(obs, cam), loss, pose, point);
    }
    if (!anyFree) {
      return true;  // nothing can move (all fixed or no observation left)
    }

    ceres::Solver::Options options;
    options.linear_solver_type = ceres::DENSE_SCHUR;
    if (params.sparseSchur && ceres::IsSparseLinearAlgebraLibraryTypeAvailable(ceres::EIGEN_SPARSE)) {
      options.linear_solver_type = ceres::SPARSE_SCHUR;
      options.sparse_linear_algebra_library_type = ceres::EIGEN_SPARSE;
    }
    options.linear_solver_ordering = ordering;
    options.max_num_iterations = maxIterations;
    options.num_threads = params.numThreads;
    options.logging_type = ceres::SILENT;
    options.callbacks.push_back(&callback);
    ceres::Solver::Summary summary;
    ceres::Solve(options, &ceresProblem, &summary);
    return !callback.wasStopped();
  }

  LocalBaResult finish() {
    LocalBaResult result;
    result.stopped = callback.wasStopped();
    result.poses.reserve(poses.size());
    for (const PoseBlock& block : poses) {
      result.poses.push_back(fromBlock(block));
    }
    result.points.reserve(points.size());
    for (const PointBlock& block : points) {
      result.points.emplace_back(block.at(0), block.at(1), block.at(2));
    }
    // Final classification (also after a stop: the original erases the outliers of the partial result too). of ALL
    // observations with the refined state.
    for (std::size_t i = 0; i < active.size(); ++i) {
      const BaObservation& obs = problem->observations.at(i);
      const bool inlier =
          validIndices(obs) && chi2Of(poses.at(obs.keyFrame), points.at(obs.point), obs, cam) <= gate(obs);
      if (inlier) {
        ++result.numInliers;
      } else {
        result.outliers.push_back(static_cast<std::uint32_t>(i));
      }
    }
    return result;
  }

  const LocalBaProblem* problem;
  PinholeStereo cam;
  LocalBaParams params;
  StopCallback callback;
  std::vector<PoseBlock> poses;
  std::vector<PointBlock> points;
  std::vector<bool> active;
};

}  // namespace

LocalBaResult localBundleAdjustment(const LocalBaProblem& problem, const PinholeStereo& cam,
                                    const LocalBaParams& params, std::stop_token stopToken) {
  if (stopToken.stop_requested()) {
    LocalBaResult result;
    result.stopped = true;
    result.points = problem.points;
    for (const BaKeyFrame& keyFrame : problem.keyFrames) {
      result.poses.push_back(keyFrame.tcw);
    }
    return result;
  }
  Solver solver(problem, cam, params, std::move(stopToken));
  return solver.run();
}

}  // namespace orb::optim

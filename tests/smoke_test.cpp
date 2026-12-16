// Phase 0 smoke test: Eigen 5 + Sophus + Ceres must compile AND run together.
// It solves a tiny rigid-alignment problem: find the SE3 pose T such that T * p_i = q_i.
// If this breaks after a dependency bump, see the Eigen 3.4.x "overrides" fallback in docs/ROADMAP.md.

#include <ceres/autodiff_manifold.h>
#include <ceres/ceres.h>
#include <gtest/gtest.h>
#include <sophus/se3.hpp>

#include <vector>

namespace {

// SE3 stored as 7 doubles (quaternion x, y, z, w, then translation), updated on the manifold with a 6-vector.
// This is the layout Eigen::Map<Sophus::SE3d> expects, so Ceres can own the parameter block directly.
struct Se3Functor {
  template <typename T>
  bool Plus(const T* x, const T* delta, T* x_plus_delta) const {
    const Eigen::Map<const Sophus::SE3<T>> pose(x);
    Eigen::Map<Sophus::SE3<T>> result(x_plus_delta);
    result = Sophus::SE3<T>::exp(Eigen::Map<const Eigen::Matrix<T, 6, 1>>(delta)) * pose;
    return true;
  }

  template <typename T>
  static bool Minus(const T* y, const T* x, T* y_minus_x) {
    const Eigen::Map<const Sophus::SE3<T>> pose_y(y);
    const Eigen::Map<const Sophus::SE3<T>> pose_x(x);
    Eigen::Map<Eigen::Matrix<T, 6, 1>> result(y_minus_x);
    result = (pose_y * pose_x.inverse()).log();
    return true;
  }
};

struct AlignmentResidual {
  AlignmentResidual(Eigen::Vector3d p, Eigen::Vector3d q) : p_(std::move(p)), q_(std::move(q)) {}

  template <typename T>
  bool operator()(const T* pose_data, T* residual) const {
    const Eigen::Map<const Sophus::SE3<T>> pose(pose_data);
    Eigen::Map<Eigen::Matrix<T, 3, 1>> error(residual);
    error = pose * p_.template cast<T>() - q_.template cast<T>();
    return true;
  }

  Eigen::Vector3d p_;
  Eigen::Vector3d q_;
};

}  // namespace

TEST(Smoke, SophusExpLogRoundTrip) {
  Eigen::Matrix<double, 6, 1> xi;
  xi << 0.1, -0.2, 0.3, 0.05, -0.1, 0.15;
  const Sophus::SE3d pose = Sophus::SE3d::exp(xi);
  EXPECT_LT((pose.log() - xi).norm(), 1e-12);
}

TEST(Smoke, CeresSolvesSe3AlignmentOnSophusManifold) {
  Eigen::Matrix<double, 6, 1> xi_true;
  xi_true << 0.4, -0.3, 0.2, 0.1, -0.2, 0.3;
  const Sophus::SE3d pose_true = Sophus::SE3d::exp(xi_true);

  ceres::Problem problem;
  Sophus::SE3d pose_est;  // identity start
  problem.AddParameterBlock(pose_est.data(), Sophus::SE3d::num_parameters,
                            new ceres::AutoDiffManifold<Se3Functor, Sophus::SE3d::num_parameters, Sophus::SE3d::DoF>);

  const std::vector<Eigen::Vector3d> points = {{1.0, 0.0, 0.5},  {0.0, 2.0, 1.0}, {-1.0, 1.0, 3.0},
                                               {2.0, -1.0, 2.0}, {0.5, 0.5, 4.0}, {-2.0, -1.5, 1.5}};
  for (const Eigen::Vector3d& p : points) {
    auto* cost = new ceres::AutoDiffCostFunction<AlignmentResidual, 3, Sophus::SE3d::num_parameters>(
        new AlignmentResidual(p, pose_true * p));
    problem.AddResidualBlock(cost, nullptr, pose_est.data());
  }

  ceres::Solver::Options options;
  options.linear_solver_type = ceres::DENSE_QR;
  options.max_num_iterations = 50;
  ceres::Solver::Summary summary;
  ceres::Solve(options, &problem, &summary);

  EXPECT_TRUE(summary.IsSolutionUsable()) << summary.FullReport();
  EXPECT_LT((pose_est.inverse() * pose_true).log().norm(), 1e-8);
}

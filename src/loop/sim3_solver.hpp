#pragma once

#include <sophus/sim3.hpp>

#include <Eigen/Core>
#include <cstdint>
#include <expected>
#include <random>
#include <vector>

namespace orb::loop {

/// Left-camera pinhole intrinsics shared by both keyframes (rectified stereo).
struct Sim3Intrinsics final {
  double fx = 0.0;
  double fy = 0.0;
  double cx = 0.0;
  double cy = 0.0;
};

/// One matched map point seen from keyframe 1 and keyframe 2.
struct Sim3Correspondence final {
  Eigen::Vector3d p1;   ///< Point in the camera frame of keyframe 1 [m].
  Eigen::Vector3d p2;   ///< The same point in the camera frame of keyframe 2 [m].
  Eigen::Vector2d uv1;  ///< Keypoint pixel in keyframe 1.
  Eigen::Vector2d uv2;  ///< Keypoint pixel in keyframe 2.
  double maxError1 =
      0.0;  ///< Squared reprojection threshold in image 1 [pixel^2]: chi2 * sigma^2 of the keypoint octave.
  double maxError2 = 0.0;  ///< The same for image 2.
};

/// chi2(2 dof, 99%) of the original; multiply by the squared octave sigma to get `maxError`.
inline constexpr double kSim3Chi2 = 9.210;

inline constexpr int kSim3MinInliers = 20;
inline constexpr int kSim3MaxIterations = 300;
inline constexpr double kSim3Probability = 0.99;
inline constexpr std::uint32_t kSim3Seed = 1234;

struct Sim3SolverParams final {
  int minInliers = kSim3MinInliers;  ///< The search ends successfully with MORE inliers than this (as the original).
  int maxIterations = kSim3MaxIterations;  ///< Upper bound on RANSAC iterations over all `iterate` calls.
  double probability = kSim3Probability;   ///< RANSAC success probability used to shrink the iteration budget.
  std::uint32_t seed = kSim3Seed;          ///< Fixed seed: the same input gives the same output.
  bool fixScale = true;                    ///< Stereo: scale is observable, estimate a rigid transform (scale 1).
};

struct Sim3Result final {
  Sophus::Sim3d t12;          ///< Maps points of the camera frame 2 into the camera frame 1: p1 = t12 * p2.
  std::vector<bool> inliers;  ///< One flag per correspondence.
  int numInliers = 0;
};

enum class Sim3Failure : std::uint8_t {
  tooFewCorrespondences,  ///< Fewer than 3 correspondences: nothing to solve.
  notConverged,           ///< The requested iterations ran out; call `iterate` again.
  exhausted,              ///< The iteration budget is spent without `minInliers` inliers: give up on this candidate.
};

/// RANSAC + Horn closed-form alignment of two matched 3D point sets. Iterative like the original `Sim3Solver` so the
/// caller can interleave candidates, but single-threaded and deterministic. The reprojection test projects each point
/// into the other image and compares it with that image's keypoint, in both directions.
class Sim3Solver final {
 public:
  Sim3Solver(std::vector<Sim3Correspondence> correspondences, Sim3Intrinsics intrinsics, Sim3SolverParams params = {});

  /// Run up to `numIterations` more RANSAC iterations. Returns the transform as soon as one has more than `minInliers`
  /// inliers (refined on its inliers). Otherwise `NotConverged` while budget remains, then `Exhausted`.
  [[nodiscard]] std::expected<Sim3Result, Sim3Failure> iterate(int numIterations);

  [[nodiscard]] int iterationsDone() const noexcept { return done; }

  /// Closed-form alignment of two point sets (Horn 1987, quaternion method): the Sim3 `t` with `pointsB[i] ~ t *
  /// pointsA[i]`. With `fixScale` the scale is 1. Needs at least 3 non-collinear points; degenerate input gives a
  /// meaningless result.
  [[nodiscard]] static Sophus::Sim3d alignHorn(const std::vector<Eigen::Vector3d>& pointsA,
                                               const std::vector<Eigen::Vector3d>& pointsB, bool fixScale);

 private:
  [[nodiscard]] int countInliers(const Sophus::Sim3d& t12, std::vector<bool>& flags) const;

  std::vector<Sim3Correspondence> data;
  Sim3Intrinsics cam;
  Sim3SolverParams opts;
  std::mt19937 rng;
  int budget;  ///< Iterations allowed in total (shrunk by the RANSAC probability bound).
  int done = 0;
  int bestInliers = 0;
};

}  // namespace orb::loop

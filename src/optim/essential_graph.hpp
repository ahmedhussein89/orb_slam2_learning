// Essential-graph (pose graph) optimization for loop closing: keyframe poses are refined so that the relative poses
// of the graph edges are preserved while the loop edges pull the drifted ends together.
//
// Sim3 or SE3: the stereo scale is observable and fixed (`bFixScale = true` in the original), so the 7-DOF Sim3 of
// the paper degenerates to SE3 with scale 1 and the variable of every keyframe is an `SE3d` (6 DOF, tangent space of
// Sophus, Ceres quaternion + translation manifold as in local BA). The caller converts the Sim3 of the loop solver to
// SE3 (scale 1) before building the problem.
//
// Pure function over plain structs, indices only: `optim` does not depend on `map` (docs/architecture.md, section 5).
// The loop closing code builds the problem from the map (spanning tree edges, strong covisibility edges >= 100 shared
// points, loop edges), calls `optimizeEssentialGraph` with no lock held, and applies the result under an exclusive
// lock (the points follow their reference keyframe).
#pragma once

#include <sophus/se3.hpp>

#include <cstdint>
#include <expected>
#include <stop_token>
#include <vector>

namespace orb::optim {

inline constexpr int kDefaultIterationsEssentialGraph = 20;

/// One keyframe of the graph.
struct EgKeyFrame final {
  Sophus::SE3d tcw;    ///< Initial world -> camera pose. For the keyframes around the loop: the loop-corrected pose.
  bool fixed = false;  ///< Held at `tcw`. The loop keyframe is fixed, the original fixes it too.
};

/// Relative constraint between two keyframes: `Tjw = measured * Tiw`.
struct EgEdge final {
  std::uint32_t i = 0;    ///< Index into `EssentialGraphProblem::keyFrames`.
  std::uint32_t j = 0;    ///< Index into `EssentialGraphProblem::keyFrames`.
  Sophus::SE3d measured;  ///< Wanted `Tjw * Tiw^-1`.
};

/// `Tjw * Tiw^-1`: the edge measurement of two poses. Spanning tree and covisibility edges use the poses BEFORE the
/// loop correction (the drifted map is locally accurate), loop edges the corrected ones.
[[nodiscard]] inline Sophus::SE3d relativePose(const Sophus::SE3d& tiw, const Sophus::SE3d& tjw) {
  return tjw * tiw.inverse();
}

struct EssentialGraphProblem final {
  std::vector<EgKeyFrame> keyFrames;
  std::vector<EgEdge> edges;  ///< Identity information matrix (as the original), no robust loss.
};

struct EssentialGraphParams final {
  int maxIterations = kDefaultIterationsEssentialGraph;
  int numThreads = 1;  ///< Ceres threads. 1 keeps the result deterministic.
};

struct EssentialGraphResult final {
  std::vector<Sophus::SE3d>
      poses;                 ///< Optimized `Tcw`, same order as the problem (fixed and edge-less ones unchanged).
  double initialCost = 0.0;  ///< 0.5 * sum of squared residuals before / after (0 when stopped before solving).
  double finalCost = 0.0;
  int iterations = 0;
  /// True if the stop token fired. Then `poses` hold the last iterate Ceres reached; callers should discard them.
  bool stopped = false;
};

enum class EssentialGraphError : std::uint8_t {
  invalidEdgeIndex,  ///< An edge refers to a keyframe that does not exist, or to the same keyframe twice.
  solverFailed,      ///< Ceres reported a failure (e.g. non finite poses).
};

/// Pose graph optimization with Ceres (SPARSE_NORMAL_CHOLESKY on Eigen sparse, DENSE_QR if no sparse library is
/// built in). Residual of an edge: `log(measured * Tiw * Tjw^-1)` in the Sophus tangent space (6 values). Keyframes
/// without edges keep their pose. If no keyframe is fixed the first keyframe with an edge is held (gauge freedom).
/// `stopToken` is polled once per Ceres iteration.
[[nodiscard]] std::expected<EssentialGraphResult, EssentialGraphError> optimizeEssentialGraph(
    const EssentialGraphProblem& problem, const EssentialGraphParams& params = {}, std::stop_token stopToken = {});

}  // namespace orb::optim

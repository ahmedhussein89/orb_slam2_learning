/// @file
/// Loop closing, single-thread step: what the original's LoopClosing thread does for one new keyframe (detect a loop,
/// compute the transform, correct the loop, optimize the essential graph, global BA) as one function over a
/// `SharedMap`. Each stage follows read -> compute -> apply (docs/architecture.md, section 4), so it can move to a
/// worker thread later; the matching stage computes under the shared lock (it is cheap), the two optimizations run with
/// no lock held.
///
/// Stereo: the scale is observable, so the Sim3 of the original (`bFixScale = true`) is an SE3 here (scale 1).
/// Written by the agent as a draft of the [YOU] task; not yet reviewed by the user.
#pragma once

#include "features/bow_matching.hpp"
#include "loop/loop_consistency.hpp"
#include "loop/sim3_solver.hpp"
#include "map/map.hpp"
#include "mapping/fusion.hpp"
#include "optim/essential_graph.hpp"
#include "optim/global_ba.hpp"
#include "optim/relative_pose.hpp"

#include <sophus/se3.hpp>

#include <cstdint>
#include <map>
#include <optional>
#include <span>
#include <stop_token>
#include <utility>
#include <vector>

namespace orb {

inline constexpr int kMinKeyFramesBetweenLoops = 10;
inline constexpr float kLoopNnRatio = 0.75F;
inline constexpr int kLoopMinBowMatches = 20;
inline constexpr int kLoopRansacChunk = 5;
inline constexpr float kLoopSim3Radius = 7.5F;
inline constexpr int kLoopMaxDescriptorDistance = 100;  // the original's TH_HIGH for SearchBySim3
inline constexpr int kLoopMinRefinedInliers = 20;
inline constexpr float kLoopProjectionRadius = 10.0F;
inline constexpr int kLoopMinTotalMatches = 40;
inline constexpr float kLoopFusionRadius = 4.0F;

/// Fusion of the loop points into the corrected keyframes: radius 4 px (the original's `th`), no reprojection test,
/// the loop point survives.
inline FusionParams loopFusionParams() {
  FusionParams params;
  params.radius = kLoopFusionRadius;
  params.checkReprojection = false;
  params.keepCandidate = true;
  return params;
}

/// Settings; the defaults are the original ORB-SLAM2 values.
struct LoopClosingParams final {
  int minKeyFramesBetweenLoops =
      kMinKeyFramesBetweenLoops;  ///< No detection until this many keyframes passed since the last loop.
  int consistencyThreshold = 3;   ///< Consecutive keyframes that must agree (3-keyframe consistency).
  CandidateParams candidates{};   ///< Keyframe database query.
  BowMatchParams bow{.nnRatio = kLoopNnRatio};
  int minBowMatches = kLoopMinBowMatches;  ///< A candidate with fewer bag-of-words matches is dropped.
  loop::Sim3SolverParams solver{};         ///< RANSAC (20 inliers, 300 iterations, 99 %, fixed scale).
  int ransacChunk = kLoopRansacChunk;      ///< RANSAC iterations per candidate and round.
  float sim3Radius = kLoopSim3Radius;      ///< Guided match with the RANSAC result [px].
  int sim3MaxDescriptorDistance = kLoopMaxDescriptorDistance;  ///< Hamming limit of that guided match.
  optim::RelativePoseParams refine{};              ///< Fixed-scale refinement of the pair (5 + 5 iterations, chi2 10).
  int minRefinedInliers = kLoopMinRefinedInliers;  ///< Matches that must survive the refinement.
  float projectionRadius =
      kLoopProjectionRadius;                   ///< Projection of the loop neighborhood into the current keyframe [px].
  int minTotalMatches = kLoopMinTotalMatches;  ///< Matches after that projection needed to accept the loop.
  /// Fusion of the loop points into the corrected keyframes (search radius 4 px, the original's `th`; no reprojection
  /// test; the loop point survives).
  FusionParams fusion = loopFusionParams();
  optim::EssentialGraphParams essentialGraph{};
  bool globalBa = true;  ///< Global BA after the essential graph (synchronous in the single-thread step).
  optim::GlobalBaParams globalBaParams{};
};

/// What one `processKeyFrame` call found and changed.
struct LoopClosingStats final {
  bool detectionRan = false;      ///< Candidates were queried (enough keyframes since the last loop).
  int candidates = 0;             ///< From the keyframe database.
  int consistent = 0;             ///< Passed the 3-keyframe consistency check.
  int withMatches = 0;            ///< Of these, with enough bag-of-words matches for a Sim3 attempt.
  bool loopFound = false;         ///< A Sim3 was accepted and the loop was confirmed.
  bool closed = false;            ///< The loop was corrected (same as `loopFound` unless a stage failed).
  bool correctionFailed = false;  ///< The essential graph failed or was stopped after the neighborhood was moved.
  KeyFrameId loopKeyFrame;        ///< The keyframe the current one matched.
  int sim3Inliers = 0;            ///< Inliers of the accepted Sim3 after refinement.
  int totalMatches = 0;           ///< Matches after projecting the loop neighborhood.
  Sophus::SE3d tcw;               ///< Corrected pose of the current keyframe (valid if `closed`).
  Sophus::SE3d tcwBefore;         ///< Pose of the current keyframe before the correction.
  Sophus::SE3d tcwSim3;  ///< ... and as the loop transform places it (before the pose graph and the global BA).
  double correctionDistance =
      0.0;  ///< How far the loop moved the current keyframe's camera center [m] (before the pose graph).
  int pointsCorrected = 0;  ///< Points moved with the neighbors of the current keyframe.
  int pointsFused = 0;      ///< Duplicate points merged (loop fusion).
  double essentialGraphCost0 = 0.0;
  double essentialGraphCost1 = 0.0;
  bool globalBaRan = false;
};

class LoopClosing final {
 public:
  explicit LoopClosing(LoopClosingParams params = {})
      : settings(std::move(params)), consistency(settings.consistencyThreshold) {}

  /// Runs the loop closing step for keyframe `keyFrame` (the newest one, after local mapping): records its spanning
  /// tree parent, and, if the last loop is far enough in the past, detects and closes a loop. A stale ID does nothing.
  /// The map needs the bag of words of the keyframes (`Map::setKeyFrameBow`). Not reentrant on the same map; one
  /// instance per map (it remembers the loop edges, the consistency groups and the spanning tree parents).
  LoopClosingStats processKeyFrame(SharedMap& map, KeyFrameId keyFrame, std::stop_token stopToken = {});

  /// Number of loops closed so far.
  [[nodiscard]] int loopsClosed() const noexcept { return closed; }

 private:
  struct Detection;
  [[nodiscard]] std::optional<Detection> detect(const Map& map, KeyFrameId current, LoopClosingStats& stats);
  void correct(SharedMap& map, KeyFrameId current, const Detection& detection, LoopClosingStats& stats,
               std::stop_token stopToken);

  LoopClosingParams settings;
  loop::LoopConsistency<KeyFrameId> consistency;
  int keyFramesSeen = 0;  ///< Keyframes processed (the original's keyframe id of the current one + 1).
  int lastLoop = 0;       ///< `keyFramesSeen` when the last loop was closed.
  int closed = 0;
  std::map<KeyFrameId, KeyFrameId> parents;                  ///< Spanning tree: first connection's best neighbor.
  std::vector<std::pair<KeyFrameId, KeyFrameId>> loopEdges;  ///< Closed loops: (current, loop keyframe).
};

}  // namespace orb

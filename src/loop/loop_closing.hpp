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
#include <memory>
#include <optional>
#include <shared_mutex>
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
  bool globalBa = true;  ///< Global BA after the essential graph.
  /// Run the global BA on its own thread (`std::jthread`) and merge the result when it is done; keyframes and points
  /// created meanwhile follow through the spanning tree. Off by default: the BA runs inside `processKeyFrame` and the
  /// output is deterministic. A new loop (or the destruction of `LoopClosing`) stops a BA that is still running.
  /// Written by the agent as a draft of the [YOU] task; not yet reviewed by the user.
  bool threadedGlobalBa = false;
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
  bool globalBaRan = false;      ///< Synchronous mode: the global BA finished and was applied.
  bool globalBaStarted = false;  ///< Threaded mode: the global BA thread was started (see `lastGlobalBa`).
  bool staleDetection = false;   ///< The map changed between detection and correction: the loop was dropped (retry).
};

/// What the last threaded global BA did (read after `waitForGlobalBa`, or once `globalBaRunning` is false).
struct GlobalBaOutcome final {
  bool merged = false;   ///< The result was merged into the map.
  bool stopped = false;  ///< Stopped (new loop, shutdown) before the merge: nothing changed.
  int keyFramesUpdated = 0;
  int keyFramesPropagated = 0;  ///< Keyframes created while the BA ran, moved through the spanning tree.
  int keyFramesStale = 0;
  int pointsUpdated = 0;
  int pointsPropagated = 0;  ///< Points created while the BA ran, moved with their reference keyframe.
  int pointsStale = 0;
  std::uint64_t revisionsBehind = 0;  ///< Map revisions that passed between the read of the problem and the merge.
};

class LoopClosing final {
 public:
  explicit LoopClosing(LoopClosingParams params = {});
  ~LoopClosing();  ///< Stops and joins a running global BA thread.
  LoopClosing(const LoopClosing&) = delete;
  LoopClosing& operator=(const LoopClosing&) = delete;
  LoopClosing(LoopClosing&&) noexcept;
  LoopClosing& operator=(LoopClosing&&) noexcept;

  /// Runs the loop closing step for keyframe `keyFrame` (the newest one, after local mapping): if the last loop is far
  /// enough in the past, detects and closes a loop. A stale ID does nothing. The map needs the bag of words of the
  /// keyframes (`Map::setKeyFrameBow`). Not reentrant on the same map; one instance per map (it remembers the loop
  /// edges and the consistency groups).
  LoopClosingStats processKeyFrame(SharedMap& map, KeyFrameId keyFrame, const std::stop_token& stopToken = {});

  /// Number of loops closed so far.
  [[nodiscard]] int loopsClosed() const noexcept { return closed; }

  /// Threaded global BA: asks a running BA to stop and joins it (nothing is merged unless the merge already began).
  /// Call it before the map is cleared. No-op without a running BA.
  void stopGlobalBa();
  /// Waits until a running global BA has merged (or given up). No-op without a running BA.
  void waitForGlobalBa() const;
  [[nodiscard]] bool globalBaRunning() const noexcept;
  /// Outcome of the last global BA thread that finished; nullopt before the first one.
  [[nodiscard]] std::optional<GlobalBaOutcome> lastGlobalBa() const;
  /// Threaded global BAs that merged their result.
  [[nodiscard]] int globalBaMerges() const noexcept;
  /// Held (shared) by the caller while it computes from the map and applies the result (the single-thread local
  /// mapping step): the global BA merge waits for it, so a local BA never applies poses that the merge made stale (the
  /// original stops local mapping during the merge). An empty lock if there is no worker.
  [[nodiscard]] std::shared_lock<std::shared_mutex> holdMapping() const;

 private:
  struct Detection;
  struct GlobalBaWorker;
  [[nodiscard]] std::optional<Detection> detect(const Map& map, KeyFrameId current, LoopClosingStats& stats);
  void correct(SharedMap& map, KeyFrameId current, const Detection& detection, LoopClosingStats& stats,
               const std::stop_token& stopToken);
  void startGlobalBa(SharedMap& map);

  LoopClosingParams settings;
  loop::LoopConsistency<KeyFrameId> consistency;
  int keyFramesSeen = 0;  ///< Keyframes processed (the original's keyframe id of the current one + 1).
  int lastLoop = 0;       ///< `keyFramesSeen` when the last loop was closed.
  int closed = 0;
  std::vector<std::pair<KeyFrameId, KeyFrameId>> loopEdges;  ///< Closed loops: (current, loop keyframe).
  std::unique_ptr<GlobalBaWorker> worker;                    ///< The global BA thread and what it shares.
};

}  // namespace orb

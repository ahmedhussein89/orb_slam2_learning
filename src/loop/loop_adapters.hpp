/// @file
/// Map side of the two big loop closing optimizations: builds the plain `optim` problem from the map (read), writes the
/// result back (apply). The kernels (`optim::optimizeEssentialGraph`, `optim::globalBundleAdjustment`) run with no lock
/// held in between.
#pragma once

#include "map/map.hpp"
#include "mapping/local_ba_adapter.hpp"
#include "optim/essential_graph.hpp"
#include "optim/global_ba.hpp"

#include <sophus/se3.hpp>

#include <cstddef>
#include <map>
#include <optional>
#include <utility>
#include <vector>

namespace orb::loop {

/// Covisibility edges (weight >= this) enter the essential graph.
inline constexpr int kEssentialGraphMinWeight = 100;

/// What the essential graph needs to know about the loop that is being closed.
struct EssentialGraphContext final {
  KeyFrameId current;       ///< The keyframe that detected the loop (its pose is already corrected in the map).
  KeyFrameId loopKeyFrame;  ///< The keyframe it matched: held fixed.
  /// Pose of every keyframe BEFORE the correction: spanning tree, covisibility and earlier loop edges are measured on
  /// these (the drifted map is accurate locally).
  std::map<KeyFrameId, Sophus::SE3d> nonCorrected;
  /// Edges of earlier loops (both ends in the pair; stale ones are skipped).
  std::vector<std::pair<KeyFrameId, KeyFrameId>> loopEdges;
  /// New covisibility links that the fusion created between the two ends: keyframe -> (neighbor, weight). Measured on
  /// the map poses (corrected near the current keyframe, as in the original).
  std::map<KeyFrameId, std::vector<CovisibilityEdge>> loopConnections;
  /// Points that the loop correction already moved, with the keyframe whose correction moved them: they follow that
  /// keyframe, not their reference keyframe.
  std::map<MapPointId, KeyFrameId> correctedReference;
};

/// An essential graph problem plus the table from its indices to keyframe IDs.
struct EssentialGraphInput final {
  optim::EssentialGraphProblem problem;
  std::vector<KeyFrameId> keyFrames;  ///< Index in `problem.keyFrames` -> ID, oldest first.
  std::map<MapPointId, KeyFrameId> correctedReference;
};

/// Read side. Nodes = every keyframe (map pose as the initial value, the loop keyframe fixed). Edges: the new loop
/// connections (weight >= `kEssentialGraphMinWeight`, except current <-> loop keyframe which is always added), the
/// spanning tree, the earlier loop edges and the covisibility edges with weight >= `kEssentialGraphMinWeight`, each
/// pair once. Returns nullopt if there are fewer than 2 keyframes or no edge.
[[nodiscard]] std::optional<EssentialGraphInput> buildEssentialGraphInput(const Map& map,
                                                                          const EssentialGraphContext& context);

/// Apply side (exclusive lock). Writes the optimized keyframe poses, then moves every map point by the correction of
/// the keyframe it follows (its reference keyframe, or the one that corrected it) and refreshes its derived data.
/// Returns the number of points moved. Does nothing for a stopped result.
int applyEssentialGraph(Map& map, const EssentialGraphInput& input, const optim::EssentialGraphResult& result);

/// Read side of the global BA: every keyframe (oldest first, the oldest is the fixed gauge) and every map point with
/// all its observations. Reuses the layout of the local BA input. Nullopt for an empty map.
[[nodiscard]] std::optional<LocalBaInput> buildGlobalBaInput(const Map& map);

/// Apply side (exclusive lock): poses of all keyframes but the first, all point positions, then the derived data of
/// the points. Outlier observations are not removed (as in the original). Returns the number of points updated.
int applyGlobalBa(Map& map, const LocalBaInput& input, const optim::LocalBaResult& result);

/// What `mergeGlobalBa` did. `applied` is false for a stopped or mismatched result (nothing was changed).
struct GlobalBaMergeStats final {
  bool applied = false;
  int keyFramesUpdated = 0;     ///< Keyframes of the problem that got their optimized pose.
  int keyFramesPropagated = 0;  ///< Keyframes created after the problem was built, moved through the spanning tree.
  int keyFramesStale = 0;       ///< Keyframes of the problem that were erased meanwhile (skipped).
  int pointsUpdated = 0;        ///< Points of the problem that got their optimized position.
  int pointsPropagated = 0;     ///< Points created after the problem was built, moved with their reference keyframe.
  int pointsStale = 0;          ///< Points of the problem that were erased meanwhile (skipped).
};

/// Apply side of a global BA that ran on another thread while the map kept growing (exclusive lock). Like
/// `applyGlobalBa`, but every keyframe that is not in `input` (created while the BA ran) gets the pose
/// `Tchild,parent(old) * Tparent(corrected)` through the spanning tree (walked from the root, parents first; the
/// "old" poses are the map poses at the moment of the merge), and every point that is not in `input` moves with its
/// reference keyframe the same way. Stale IDs (erased since the read) are skipped and counted. Keyframe 0 of the
/// problem is the fixed gauge and keeps its current pose. Does nothing for a stopped result.
GlobalBaMergeStats mergeGlobalBa(Map& map, const LocalBaInput& input, const optim::LocalBaResult& result);

}  // namespace orb::loop

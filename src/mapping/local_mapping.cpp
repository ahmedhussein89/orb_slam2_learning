#include "mapping/local_mapping.hpp"

#include "core/profiling.hpp"
#include "map/keyframe.hpp"
#include "map/map.hpp"
#include "mapping/culling.hpp"
#include "mapping/fusion.hpp"
#include "mapping/local_ba_adapter.hpp"
#include "mapping/triangulation.hpp"
#include "optim/local_ba.hpp"

#include <cassert>
#include <stop_token>
#include <vector>

namespace orb {
namespace {

/// Stage 1 (apply only, there is nothing to compute): the descriptor, normal and distance range of the keyframe's
/// points follow its observations, then its covisibility edges. Returns the number of refreshed points.
int processNewKeyFrame(Map& map, KeyFrameId keyFrame) {
  const KeyFrame* created = map.keyFrame(keyFrame);
  if (created == nullptr) {
    return 0;
  }
  const std::vector<MapPointId> points = created->points;  // updateMapPoint can erase nothing, but keep a copy
  int refreshed = 0;
  for (const MapPointId point : points) {
    if (point.valid() && map.updateMapPoint(point)) {
      ++refreshed;
    }
  }
  map.updateCovisibility(keyFrame);
  return refreshed;
}

void checkInvariants([[maybe_unused]] const Map& map) { assert(map.invariantViolations().empty()); }

/// Stage 3: new points by triangulation with the covisible neighbors. Returns the number of created points.
int triangulateStage(SharedMap& map, KeyFrameId keyFrame, const LocalMappingParams& params) {
  ORB_ZONE("triangulate");
  const MapExtract detached = map.read([&](const Map& view) {
    std::vector<KeyFrameId> needed = view.bestCovisibleKeyFrames(keyFrame, params.triangulation.numNeighbors);
    needed.push_back(keyFrame);
    return view.extract(needed);
  });
  std::vector<NewPointCandidate> candidates =
      triangulateNewPoints(detached.map, detached.copyOf(keyFrame), params.triangulation);
  for (NewPointCandidate& candidate : candidates) {
    candidate.keyFrameA = detached.original(candidate.keyFrameA);
    candidate.keyFrameB = detached.original(candidate.keyFrameB);
  }
  if (candidates.empty()) {
    return 0;
  }
  return map.write([&](Map& live) {
    const TriangulationStats applied = applyNewPoints(live, keyFrame, candidates);
    checkInvariants(live);
    return applied.pointsCreated;
  });
}

/// Stage 4: fusion of duplicate points with the neighbors (SearchInNeighbors).
FusionStats fuseStage(SharedMap& map, KeyFrameId keyFrame, const LocalMappingParams& params) {
  ORB_ZONE("fuse");
  const MapExtract detached =
      map.read([&](const Map& view) { return view.extract(fusionNeighborhood(view, keyFrame, params.fusion)); });
  FusionPlan plan = searchInNeighbors(detached.map, detached.copyOf(keyFrame), params.fusion);
  for (FusionMerge& merge : plan.merges) {
    merge.first = detached.original(merge.first);
    merge.second = detached.original(merge.second);
  }
  for (FusionLink& link : plan.links) {
    link.point = detached.original(link.point);
    link.keyFrame = detached.original(link.keyFrame);
  }
  if (plan.merges.empty() && plan.links.empty()) {
    return {};
  }
  return map.write([&](Map& live) {
    const FusionStats done = applyFusion(live, keyFrame, plan);
    checkInvariants(live);
    return done;
  });
}

/// Stage 5: local bundle adjustment. A stopped solve is applied too (partial result, as in the original).
void localBaStage(SharedMap& map, KeyFrameId keyFrame, const LocalMappingParams& params,
                  const std::stop_token& stopToken, LocalMappingStats& stats) {
  ORB_ZONE("local BA");
  const auto input = map.read([&](const Map& view) { return buildLocalBaInput(view, keyFrame); });
  if (!input) {
    return;
  }
  const optim::LocalBaResult result = optim::localBundleAdjustment(input->problem, input->camera, params.ba, stopToken);
  const LocalBaApplyStats applied = map.write([&](Map& live) {
    const LocalBaApplyStats done = applyLocalBa(live, *input, result);
    checkInvariants(live);
    return done;
  });
  stats.baRan = true;
  stats.baStopped = result.stopped;
  stats.baPosesUpdated = applied.posesUpdated;
  stats.baPointsUpdated = applied.pointsUpdated;
  stats.baObservationsErased = applied.observationsErased;
}

/// Stage 6: keyframe culling. Returns the number of culled keyframes.
int cullKeyFramesStage(SharedMap& map, KeyFrameId keyFrame, const LocalMappingParams& params) {
  ORB_ZONE("cull keyframes");
  const MapExtract detached =
      map.read([&](const Map& view) { return view.extract(keyFrameCullingNeighborhood(view, keyFrame)); });
  std::vector<KeyFrameId> redundant =
      findRedundantKeyFrames(detached.map, detached.copyOf(keyFrame), params.keyFrameCulling);
  for (KeyFrameId& handle : redundant) {
    handle = detached.original(handle);
  }
  if (redundant.empty()) {
    return 0;
  }
  return map.write([&](Map& live) {
    const int culled = cullKeyFrames(live, redundant, params.keyFrameCulling);
    checkInvariants(live);
    return culled;
  });
}

}  // namespace

LocalMappingStats processKeyFrame(SharedMap& map, KeyFrameId keyFrame, const LocalMappingParams& params,
                                  const std::stop_token& stopToken) {
  ORB_ZONE("local mapping");
  LocalMappingStats stats;
  if (!map.read([&](const Map& view) { return view.keyFrame(keyFrame) != nullptr; })) {
    return stats;
  }

  // 1. Process the new keyframe.
  if (params.processNewKeyFrame) {
    stats.pointsRefreshed = map.write([&](Map& live) {
      const int refreshed = processNewKeyFrame(live, keyFrame);
      checkInvariants(live);
      return refreshed;
    });
  }

  // 2. Recent map point culling.
  if (params.cullPoints) {
    const std::vector<PointCullingCandidate> young =
        map.read([&](const Map& view) { return collectPointCullingCandidates(view, keyFrame, params.pointCulling); });
    const std::vector<MapPointId> doomed = selectCullableMapPoints(young, params.pointCulling);
    if (!doomed.empty()) {
      stats.pointsCulled = map.write([&](Map& live) {
        const int culled = cullMapPoints(live, doomed);
        checkInvariants(live);
        return culled;
      });
    }
  }

  // 3. New points by triangulation with the covisible neighbors.
  if (params.triangulate) {
    stats.pointsTriangulated = triangulateStage(map, keyFrame, params);
  }

  // 4. Fusion of duplicate points with the neighbors (SearchInNeighbors). Skipped while keyframes wait (the token also
  // fires for a backlog), as in the original.
  if (params.fuse && !stopToken.stop_requested()) {
    const FusionStats applied = fuseStage(map, keyFrame, params);
    stats.pointsMerged = applied.pointsMerged;
    stats.observationsFused = applied.observationsAdded;
  }

  // 5. Local bundle adjustment: the only long stage, so the only one that can be cancelled.
  if (params.localBa && !stopToken.stop_requested()) {
    localBaStage(map, keyFrame, params, stopToken, stats);
  }

  // 6. Keyframe culling (skipped while keyframes wait, like BA).
  if (params.cullKeyFrames && !stopToken.stop_requested()) {
    stats.keyFramesCulled = cullKeyFramesStage(map, keyFrame, params);
  }
  return stats;
}

}  // namespace orb

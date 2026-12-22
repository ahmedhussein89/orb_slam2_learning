#include "mapping/local_mapping.hpp"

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

}  // namespace

LocalMappingStats processKeyFrame(SharedMap& map, KeyFrameId keyFrame, const LocalMappingParams& params,
                                  std::stop_token stopToken) {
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
    const std::vector<MapPointId> doomed =
        map.read([&](const Map& view) { return findCullableMapPoints(view, keyFrame, params.pointCulling); });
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
    const std::vector<NewPointCandidate> candidates =
        map.read([&](const Map& view) { return triangulateNewPoints(view, keyFrame, params.triangulation); });
    if (!candidates.empty()) {
      stats.pointsTriangulated = map.write([&](Map& live) {
        const TriangulationStats applied = applyNewPoints(live, keyFrame, candidates);
        checkInvariants(live);
        return applied.pointsCreated;
      });
    }
  }

  // 4. Fusion of duplicate points with the neighbors (SearchInNeighbors).
  if (params.fuse) {
    const FusionPlan plan = map.read([&](const Map& view) { return searchInNeighbors(view, keyFrame, params.fusion); });
    if (!plan.merges.empty() || !plan.links.empty()) {
      const FusionStats applied = map.write([&](Map& live) {
        const FusionStats done = applyFusion(live, keyFrame, plan);
        checkInvariants(live);
        return done;
      });
      stats.pointsMerged = applied.pointsMerged;
      stats.observationsFused = applied.observationsAdded;
    }
  }

  // 5. Local bundle adjustment: the only long stage, so the only one that can be cancelled.
  if (params.localBa && !stopToken.stop_requested()) {
    const auto input = map.read([&](const Map& view) { return buildLocalBaInput(view, keyFrame); });
    if (input) {
      const optim::LocalBaResult result =
          optim::localBundleAdjustment(input->problem, input->camera, params.ba, stopToken);
      if (!result.stopped) {
        const LocalBaApplyStats applied = map.write([&](Map& live) {
          const LocalBaApplyStats done = applyLocalBa(live, *input, result);
          checkInvariants(live);
          return done;
        });
        stats.baRan = true;
        stats.baPosesUpdated = applied.posesUpdated;
        stats.baPointsUpdated = applied.pointsUpdated;
        stats.baObservationsErased = applied.observationsErased;
      }
    }
  }

  // 6. Keyframe culling.
  if (params.cullKeyFrames) {
    const std::vector<KeyFrameId> redundant =
        map.read([&](const Map& view) { return findRedundantKeyFrames(view, keyFrame, params.keyFrameCulling); });
    if (!redundant.empty()) {
      stats.keyFramesCulled = map.write([&](Map& live) {
        const int culled = cullKeyFrames(live, redundant, params.keyFrameCulling);
        checkInvariants(live);
        return culled;
      });
    }
  }
  return stats;
}

}  // namespace orb

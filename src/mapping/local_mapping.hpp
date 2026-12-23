/// @file
/// Local mapping, single-thread step: everything the original's LocalMapping thread does for one new keyframe, as a
/// plain function over a `SharedMap`. Each stage follows read -> compute (no lock) -> apply (docs/architecture.md,
/// section 4), so the same function can run on a worker thread later (Phase 7) without change.
#pragma once

#include "map/map.hpp"
#include "mapping/culling.hpp"
#include "mapping/fusion.hpp"
#include "mapping/triangulation.hpp"
#include "optim/local_ba.hpp"

#include <stop_token>

namespace orb {

/// Which stages run, and the settings of each. Defaults: every stage on, original ORB-SLAM2 values.
struct LocalMappingParams final {
  bool processNewKeyFrame = true;  ///< Refresh the descriptor / normal / distance range of its points, covisibility.
  bool cullPoints = true;          ///< Recent map point culling.
  bool triangulate = true;         ///< Triangulate new points with the covisible neighbors.
  bool fuse = true;                ///< `SearchInNeighbors`: merge duplicate points.
  bool localBa = true;             ///< Local bundle adjustment (also skipped when the stop token fires).
  bool cullKeyFrames = true;       ///< Remove redundant keyframes.

  MapPointCullingParams pointCulling{};
  TriangulationParams triangulation{};
  FusionParams fusion{};
  optim::LocalBaParams ba{};
  KeyFrameCullingParams keyFrameCulling{};

  /// Only local BA (what `--local-ba` runs): the other stages are off.
  [[nodiscard]] static LocalMappingParams bundleAdjustmentOnly() {
    LocalMappingParams params;
    params.processNewKeyFrame = false;
    params.cullPoints = false;
    params.triangulate = false;
    params.fuse = false;
    params.cullKeyFrames = false;
    return params;
  }
};

/// What one `processKeyFrame` call changed. All zero for a stale keyframe or when every stage is off.
struct LocalMappingStats final {
  int pointsRefreshed = 0;       ///< Points whose derived data was recomputed (stage 1).
  int pointsCulled = 0;          ///< Recent points removed (stage 2).
  int pointsTriangulated = 0;    ///< New points created (stage 3).
  int pointsMerged = 0;          ///< Duplicate points removed by fusion (stage 4).
  int observationsFused = 0;     ///< Observations added by fusion (stage 4).
  bool baRan = false;            ///< Local BA was solved and applied (stage 5), also a stopped one.
  bool baStopped = false;        ///< The stop token fired during the solve: the partial result was applied.
  int baPosesUpdated = 0;        ///< Keyframe poses written back by BA.
  int baPointsUpdated = 0;       ///< Point positions written back by BA.
  int baObservationsErased = 0;  ///< Outlier observations removed by BA.
  int keyFramesCulled = 0;       ///< Redundant keyframes removed (stage 6).
};

/// Runs local mapping for the new keyframe `keyFrame`, in this order: (1) process the keyframe, (2) cull recent points,
/// (3) triangulate new points, (4) fuse duplicates with the neighbors, (5) local BA, (6) cull keyframes. Disabled
/// stages are skipped. The map invariants hold after every stage. Not reentrant on the same map.
///
/// `stopToken` is also the backlog signal (the original's `CheckNewKeyFrames`): once it fires, stages 4, 5 and 6 are
/// skipped (BA and keyframe culling also if it fired before them), and a BA that is running stops at its next
/// iteration; the partial result is applied, like the original does. Stage 6 never culls a keyframe newer than
/// `keyFrame`.
/// Stages 3, 4 and 6 compute on a detached copy of the keyframes they visit (`Map::extract`), so the shared lock is
/// held only for the copy and the apply.
/// @param map Map shared with tracking; every read / write takes its mutex, the computations run with no lock held.
/// @param keyFrame The keyframe tracking just inserted. A stale ID does nothing.
/// @param params Stage switches and settings.
/// @param stopToken Stops the (long) bundle adjustment; a stop also means keyframes are waiting.
LocalMappingStats processKeyFrame(SharedMap& map, KeyFrameId keyFrame, const LocalMappingParams& params = {},
                                  const std::stop_token& stopToken = {});

}  // namespace orb

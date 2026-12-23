/// @file
/// Map side of local BA: selects the local keyframes and points, builds the plain `optim` problem (read), and writes
/// the result back (apply). The kernel itself is `optim::localBundleAdjustment` and runs with no lock held.
#pragma once

#include "map/map.hpp"
#include "optim/local_ba.hpp"

#include <optional>
#include <vector>

namespace orb {

/// A local BA problem plus the tables that turn its indices back into map IDs. Plain data: valid to use after the
/// lock that built it is released (IDs may be stale by then, `applyLocalBa` skips those).
struct LocalBaInput final {
  optim::LocalBaProblem problem;
  optim::PinholeStereo camera;
  std::vector<KeyFrameId> keyFrames;  ///< Index in `problem.keyFrames` -> ID. Local ones first, then the fixed ones.
  std::vector<MapPointId> points;     ///< Index in `problem.points` -> ID.
};

/// What `applyLocalBa` changed.
struct LocalBaApplyStats final {
  int posesUpdated = 0;
  int pointsUpdated = 0;
  int observationsErased = 0;
};

/// Read side. Local keyframes = `current` and its covisibility neighbors; local points = every point they observe;
/// fixed keyframes = other keyframes that observe a local point (their pose is held, their observations count). The
/// oldest keyframe of the map (lowest serial) is fixed too if it is local, which pins the gauge like the original.
/// Pyramid-level weights are 1 / scaleFactor^(2 * octave). Observations are in map order, so the result is
/// deterministic. Returns nullopt for a stale `current` or if there is nothing to optimize.
/// @param map Map to read (hold the shared lock).
/// @param current The newly inserted keyframe.
[[nodiscard]] std::optional<LocalBaInput> buildLocalBaInput(const Map& map, KeyFrameId current);

/// Apply side (hold the exclusive lock). Writes the optimized poses of the non-fixed keyframes and the points, removes
/// the outlier observations, and refreshes the derived data of the changed points. IDs that went stale since the read
/// are skipped. A stopped result is applied as it is (the original writes the partial result back); a result whose
/// sizes do not match the input is ignored. Covisibility edges of the keyframes that lost observations are recomputed,
/// so the weights match the shared-point counts.
LocalBaApplyStats applyLocalBa(Map& map, const LocalBaInput& input, const optim::LocalBaResult& result);

}  // namespace orb

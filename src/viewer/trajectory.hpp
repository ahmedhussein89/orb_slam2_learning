#pragma once

#include "io/euroc_groundtruth.hpp"
#include "io/tum_writer.hpp"
#include "viewer/orbit_camera.hpp"
#include "viewer/overlay.hpp"
#include "viewer/theme.hpp"

#include <glviz/scene_view.hpp>
#include <sophus/se3.hpp>

#include <array>
#include <cstddef>
#include <cstdint>
#include <optional>
#include <span>
#include <string>
#include <vector>

namespace orb::viewer {

struct TrajectoryOptions final {
  std::size_t ateMinInterval = 10;      ///< ATE is recomputed after at least this many new poses ...
  std::size_t ateIntervalDivisor = 64;  ///< ... or n / divisor new poses, whichever is more (total cost ~ O(n log n)).
  double groundTruthSpacing = 0.02;     ///< Ground-truth polyline vertices are at least this far apart [m].
};

/// Estimated and ground-truth trajectories for the Map panel plus a live ATE. No GL, no threads (one owner).
///
/// Both polylines are drawn in the estimate world (the cam0 frame of the first pose): the ground truth is moved there
/// with a rigid transform fixed by the first estimated pose that has a ground-truth sample (a display alignment that
/// drifts with the estimate; the ATE numbers use the full SE3 alignment of computeAte). Both are camera positions: the
/// ground-truth body pose is composed with T_BS. The ground-truth polyline grows with the estimate (it stops at the
/// newest estimated timestamp). Timestamps are nanoseconds.
class TrajectoryView final {
 public:
  explicit TrajectoryView(TrajectoryOptions options = {}) : options_(options) {}

  /// Sets the ground truth (sorted by time, as parseEurocGroundTruth returns it) and T_BS of cam0. Resets the drawn
  /// ground truth and the ATE; keeps the estimated poses.
  void setGroundTruth(std::vector<GroundTruthSample> groundTruth, const Sophus::SE3d& T_BS);

  /// Drops the estimated poses and everything derived from them (polylines, ground-truth polyline, ATE). Keeps the
  /// ground truth data, so the poses can be added again (replay seeks backwards).
  void clearEstimate();

  /// Appends one tracked pose T_W_C (cam0 in the estimate world), timestamps increasing.
  void addEstimatedPose(std::int64_t timestampNs, const Sophus::SE3d& T_W_C);

  /// Line-list vertices (2 per segment), valid until the next add/set call.
  [[nodiscard]] std::span<const glviz::ColorVertex> estimatedLines() const { return estimatedLines_; }
  [[nodiscard]] std::span<const glviz::ColorVertex> groundTruthLines() const { return groundTruthLines_; }

  /// The same two paths seen from above (world x, z), for the top-down panel. The ground truth is aligned like the
  /// 3D polyline (and is thinned to `groundTruthSpacing`).
  [[nodiscard]] const std::vector<TopDownPoint>& estimatedTopDown() const { return estimatedXz_; }
  [[nodiscard]] const std::vector<TopDownPoint>& groundTruthTopDown() const { return groundTruthXz_; }

  /// The newest estimated pose T_W_C (heading and the current camera frustum); empty before the first pose.
  [[nodiscard]] const std::optional<Sophus::SE3d>& latestPose() const { return latestPose_; }

  /// Bounds in 3D of both polylines (invalid when there is no pose yet).
  [[nodiscard]] const Aabb& bounds() const { return bounds_; }

  /// Grows whenever any polyline changed (the vertex caches above are rebuilt only then).
  [[nodiscard]] std::uint64_t version() const { return version_; }

  [[nodiscard]] std::size_t poseCount() const { return estimate_.size(); }
  [[nodiscard]] bool hasGroundTruth() const { return !groundTruth_.empty(); }

  /// Last computed ATE (nullopt: no ground truth, fewer than 3 matched poses, or not computed yet).
  [[nodiscard]] const std::optional<AteResult>& ate() const { return ate_; }
  /// "n/a" or "RMSE 0.123 m, 456 matched poses".
  [[nodiscard]] std::string ateText() const;
  /// How many times computeAte ran (for tests of the rate limit).
  [[nodiscard]] std::size_t ateRuns() const { return ateRuns_; }

 private:
  void appendGroundTruth(std::int64_t untilNs);
  void updateAte();
  void rebuildBounds();

  TrajectoryOptions options_;
  std::vector<TimedPose> estimate_;
  std::vector<GroundTruthSample> groundTruth_;
  Sophus::SE3d T_BS_;
  std::vector<glviz::ColorVertex> estimatedLines_;
  std::vector<glviz::ColorVertex> groundTruthLines_;
  std::vector<TopDownPoint> estimatedXz_;
  std::vector<TopDownPoint> groundTruthXz_;
  std::optional<Sophus::SE3d> latestPose_;
  Aabb bounds_;
  std::optional<Sophus::SE3d> align_;  ///< Ground-truth world to estimate world.
  std::size_t gtCursor_ = 0;
  std::optional<Eigen::Vector3d> lastGt_;  ///< Last ground-truth vertex, in the estimate world.
  std::optional<AteResult> ate_;
  std::size_t posesAtLastAte_ = 0;
  std::size_t ateRuns_ = 0;
  std::uint64_t version_ = 0;
};

}  // namespace orb::viewer

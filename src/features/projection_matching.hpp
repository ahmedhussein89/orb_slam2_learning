#pragma once

#include "core/stereo_camera.hpp"
#include "features/brief_pattern.hpp"
#include "features/keypoint_grid.hpp"

#include <opencv2/core.hpp>
#include <sophus/se3.hpp>

#include <Eigen/Core>
#include <cstdint>
#include <span>
#include <vector>

namespace orb {

/// The 3D points to project into a frame. Non-owning views over parallel arrays (struct of arrays): entry `i` of every
/// non-empty span describes candidate `i`. Plain data: the same struct serves "points seen in the last frame" (motion
/// model tracking) and "points of the local map" (later phases); only the caller's way of filling it differs.
struct ProjectionCandidates final {
  std::span<const Eigen::Vector3d> pointsW;  ///< Positions in the world frame.
  /// Descriptors, `kDescriptorBytes` (32) contiguous bytes per candidate: `pointsW.size() * 32` bytes in total.
  std::span<const std::uint8_t> descriptors;
  /// Pyramid level at which the point is expected to be seen (for the last frame: the octave of the keypoint that
  /// observed it; for the local map: predicted from the distance). It scales the search radius and picks the levels
  /// of the keypoints that are compared.
  std::span<const int> levels;
  /// Optional (needed only with `checkOrientation`): keypoint angle [deg] of the observation that made the point.
  std::span<const float> angles;
  /// Optional: unit mean viewing direction of the point in the world frame. When given, a point is skipped when the
  /// camera sees it from an angle larger than acos(`minViewCos`) away from this direction.
  std::span<const Eigen::Vector3d> normals;
};

/// The frame that is searched: its keypoints (with the grid), descriptors, optional stereo right-u, camera and the
/// pose to project with. Non-owning views, `grid` must have been built from `keypoints`.
struct ProjectionTarget final {
  std::span<const cv::KeyPoint> keypoints;
  cv::Mat descriptors;  ///< CV_8UC1, one 32-byte row per keypoint.
  const KeypointGrid& grid;
  std::span<const float> uRight;        ///< Optional: right-image x per keypoint, negative = none (`Frame::uRight`).
  std::span<const float> scaleFactors;  ///< scaleFactor^level of the extractor (`Frame::scaleFactors`).
  StereoCamera camera;
  Sophus::SE3d tcw;  ///< World -> camera pose to project with (a prediction, in tracking).
  /// Optional: one flag per keypoint, non-zero = not a candidate (already taken by a match found earlier, as the loop
  /// closing projection of the original skips taken keypoints while it searches). Empty = all keypoints are candidates.
  std::span<const std::uint8_t> excluded = {};
};

/// Settings of `searchByProjection`. Defaults are the original ORB-SLAM2 values for the motion model search.
struct ProjectionMatchParams final {
  /// Search radius [px] at pyramid level 0 (`th` in the original: 7 for the motion model, 15 for the widened search).
  /// The window is a square of half side `radius * scaleFactors[level]` around the projection.
  float radius = 7.0F;
  int maxDescriptorDistance = 100;  ///< Hamming distance limit (`TH_HIGH`).
  /// Ratio test: a best match is rejected when its distance is above `nnRatio` times the second best distance of a
  /// keypoint on the same pyramid level. 1.0 switches it off (the original does not use it for the last-frame
  /// search); the local-map search of the original uses 0.8.
  float nnRatio = 1.0F;
  int levelsBelow = 1;  ///< Keypoints from `level - levelsBelow` ...
  int levelsAbove = 1;  ///< ... to `level + levelsAbove` are compared (clamped to the existing levels).
  /// Orientation consistency: histogram of the angle differences between candidate and matched keypoint; matches that
  /// are not in one of the three fullest bins are dropped (a match whose keypoint rotated differently from the rest is
  /// likely wrong). Needs `ProjectionCandidates::angles`.
  bool checkOrientation = false;
  int orientationBins = 30;
  float minViewCos = 0.5F;  ///< Used only when `ProjectionCandidates::normals` is given.
};

/// One result: candidate `candidate` (index into the `ProjectionCandidates` arrays) matches keypoint `keypoint`.
struct ProjectionMatch final {
  std::uint32_t candidate = 0;
  std::uint32_t keypoint = 0;
  int distance = 0;  ///< Hamming distance of the two descriptors.
};

/// Projects every candidate into the target frame with `target.tcw` and looks for its keypoint in a window around the
/// projection. Pure function: the result depends only on the arguments, no state.
///
/// For each candidate:
///   1. Transform into the camera frame; skip it if it is behind the camera or projects outside the image, or (with
///      normals) is seen from too oblique an angle.
///   2. Window = square of half side `radius * scaleFactors[level]` around the projection. Only keypoints of the
///      levels [level - levelsBelow, level + levelsAbove] are considered (`featuresInArea`, uses the grid).
///   3. A keypoint with a stereo match must agree with the projection in the right image too: the projected right-u
///      (u - bf / z) must be within the window radius of its `uRight`.
///   4. The keypoint with the smallest Hamming distance wins if the distance is <= `maxDescriptorDistance` (and
///      passes the optional ratio test).
/// Afterwards a keypoint claimed by several candidates keeps only the one with the smaller distance (the original
/// allows duplicates; we keep the matching one-to-one so that no observation counts twice in the pose optimization).
/// Finally the optional orientation histogram filter runs.
///
/// Result: one entry per matched candidate, ordered by candidate index. Preconditions (asserted in debug builds): the
/// optional spans are empty or have one entry per candidate; the candidate levels are >= 0; descriptors have 32
/// columns.
[[nodiscard]] std::vector<ProjectionMatch> searchByProjection(const ProjectionCandidates& candidates,
                                                              const ProjectionTarget& target,
                                                              const ProjectionMatchParams& params = {});

}  // namespace orb

/// @file
/// Triangulation of new map points from a new keyframe and its covisible neighbors (local mapping, read -> compute ->
/// apply): `triangulateNewPoints` only reads the map, `applyNewPoints` writes the result.
#pragma once

#include "map/map.hpp"

#include <Eigen/Core>
#include <cstddef>
#include <cstdint>
#include <span>
#include <vector>

namespace orb {

inline constexpr std::size_t kDefaultNumNeighbors = 10;
inline constexpr int kDefaultMaxDescriptorDistance = 50;  // `TH_LOW`
inline constexpr double kDefaultMaxCosParallax = 0.9998;
inline constexpr double kDefaultEpipolarChi2 = 3.84;  // 1 dof, 95 %
inline constexpr double kDefaultEpipoleRadius = 10.0;
inline constexpr double kDefaultChi2Mono = 5.991;    // 2 dof, 95 %
inline constexpr double kDefaultChi2Stereo = 7.815;  // 3 dof, 95 %
inline constexpr double kDefaultRatioFactor = 1.5;
inline constexpr int kDefaultOrientationBins = 30;

/// Settings of `triangulateNewPoints`. Defaults are the original ORB-SLAM2 values.
struct TriangulationParams final {
  std::size_t numNeighbors = kDefaultNumNeighbors;  ///< Best covisible keyframes that are matched with the new one.
  int maxDescriptorDistance = kDefaultMaxDescriptorDistance;  ///< Hamming distance limit for a pair.
  /// A pair is triangulated from the two rays only if cos(angle between them) is below this (enough parallax); stereo
  /// keypoints can use their depth instead.
  double maxCosParallax = kDefaultMaxCosParallax;
  double epipolarChi2 = kDefaultEpipolarChi2;  ///< Squared distance of a keypoint to the epipolar line, in sigma^2.
  double epipoleRadius =
      kDefaultEpipoleRadius;  ///< Mono pairs closer than this [px, times the level scale] to the epipole are skipped.
  double chi2Mono = kDefaultChi2Mono;        ///< Reprojection test of a mono observation.
  double chi2Stereo = kDefaultChi2Stereo;    ///< Reprojection test of a stereo observation.
  double ratioFactor = kDefaultRatioFactor;  ///< Scale consistency slack, times the scale step between two levels.
  /// Keep only the pairs whose keypoint angle differences fall in the three fullest bins of a histogram (as the
  /// original does): without the bag of words this is what removes most wrong pairs. 0 bins = off.
  int orientationBins = kDefaultOrientationBins;
};

/// A new point found by `triangulateNewPoints`: its position and the two keypoints that see it.
struct NewPointCandidate final {
  Eigen::Vector3d positionW = Eigen::Vector3d::Zero();
  KeyFrameId keyFrameA;  ///< The new keyframe.
  std::uint32_t keypointA = 0;
  KeyFrameId keyFrameB;  ///< The covisible neighbor.
  std::uint32_t keypointB = 0;
};

/// What `applyNewPoints` did.
struct TriangulationStats final {
  int pointsCreated = 0;
  int candidatesSkipped = 0;  ///< Stale IDs or keypoints that got a point since the read.
};

/// Read side. For each of the best covisible neighbors of `current` (skipped when its camera is closer to the current
/// one than the stereo baseline: too little parallax), matches the keypoints that observe no map point in both
/// keyframes by the epipolar constraint (distance to the epipolar line within the keypoint's sigma) and the descriptor
/// distance, then triangulates each pair (two rays when the parallax is enough, else the stereo depth of a stereo
/// keypoint) and keeps it if the depth is positive in both keyframes, the reprojection error is within chi2 in both
/// (stereo keypoints include the right image) and the distances agree with the pyramid levels. A keypoint of `current`
/// gets at most one point. Brute force over the unmatched keypoints (no bag of words yet). Deterministic.
/// @param map Map to read (hold the shared lock).
/// @param current The new keyframe.
[[nodiscard]] std::vector<NewPointCandidate> triangulateNewPoints(const Map& map, KeyFrameId current,
                                                                  const TriangulationParams& params = {});

/// Apply side (hold the exclusive lock). Creates a map point per candidate with its two observations and refreshes the
/// point data, then recomputes the covisibility of `current` and of the neighbors that gained observations. Candidates
/// whose IDs went stale, or whose keypoints observe a point now, are skipped.
TriangulationStats applyNewPoints(Map& map, KeyFrameId current, std::span<const NewPointCandidate> candidates);

}  // namespace orb

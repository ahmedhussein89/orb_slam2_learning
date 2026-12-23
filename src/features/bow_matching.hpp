#pragma once

#include "core/bow_types.hpp"
#include "features/brief_pattern.hpp"

#include <opencv2/core.hpp>

#include <cstdint>
#include <span>
#include <vector>

namespace orb {

/// One side of a bag-of-words match: a keyframe or a frame. Non-owning views, entry `i` of every non-empty span
/// describes keypoint `i`.
struct BowMatchSide final {
  std::span<const cv::KeyPoint> keypoints;
  /// `keypoints.size() * kDescriptorBytes` contiguous bytes (a continuous `cv::Mat` of one 32-byte row per keypoint).
  std::span<const std::uint8_t> descriptors;
  /// Direct index of this side (`Vocabulary::transform`); both sides must use the same vocabulary and `levelsUp`.
  const FeatureVector& features;
  /// Optional: one flag per keypoint, 0 = keypoint is not a candidate. Used to restrict a side to the keypoints that
  /// have a map point (keyframe side of relocalization; both sides of loop detection). Empty = all are candidates.
  std::span<const std::uint8_t> valid;
};

inline constexpr int kBowMaxDescriptorDistance = 50;  ///< `TH_LOW` of the original.
inline constexpr float kBowNnRatio = 0.6F;
inline constexpr int kBowOrientationBins = 30;

/// Settings of `searchByBoW`. Defaults are the original ORB-SLAM2 values.
struct BowMatchParams final {
  int maxDescriptorDistance = kBowMaxDescriptorDistance;  ///< Hamming distance limit (`TH_LOW`).
  /// A best match is rejected when its distance is not below `nnRatio` times the second best distance among the
  /// candidates under the same node (0.6 for relocalization and loop closing in the original, 0.75 for the
  /// keyframe-to-keyframe search of the local mapping).
  float nnRatio = kBowNnRatio;
  /// Orientation consistency, same rule as `ProjectionMatchParams::checkOrientation`: matches whose angle difference
  /// is not in one of the three fullest histogram bins are dropped.
  bool checkOrientation = true;
  int orientationBins = kBowOrientationBins;
};

/// One result: keypoint `first` of side A matches keypoint `second` of side B.
struct BowMatch final {
  std::uint32_t first = 0;
  std::uint32_t second = 0;
  int distance = 0;  ///< Hamming distance of the two descriptors.
};

/// Matches two sets of keypoints through their vocabulary nodes: only descriptors that fall under the same node of the
/// direct index are compared, which cuts the O(n * m) brute force to a few hundred distances per node. Pure function.
///
/// For every node that both sides have, for every valid keypoint of A under it: the best and second best Hamming
/// distance to the valid keypoints of B under the same node; the pair is kept when best <= `maxDescriptorDistance` and
/// best < `nnRatio` * second best (a single candidate has no second best and passes). Afterwards the result is made
/// one-to-one (a keypoint of B claimed by several keypoints of A keeps the smaller distance; the original marks B
/// keypoints as taken while it runs, so the outcome can differ in rare ties) and the optional orientation filter runs.
///
/// The same function serves the keyframe-to-frame search of relocalization (A = keyframe with `valid` = has a map
/// point, B = the new frame) and the keyframe-to-keyframe search of loop closing (`valid` on both sides): the caller
/// maps the index pairs to map points.
///
/// Result: ordered by `first`. Preconditions (asserted in debug builds): the descriptor spans hold one descriptor per
/// keypoint, `valid` is empty or has one flag per keypoint, the indices in the feature vectors are in range.
[[nodiscard]] std::vector<BowMatch> searchByBoW(const BowMatchSide& sideA, const BowMatchSide& sideB,
                                                const BowMatchParams& params = {});

}  // namespace orb

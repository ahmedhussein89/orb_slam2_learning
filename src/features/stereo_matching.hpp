#pragma once

#include "core/stereo_camera.hpp"

#include <opencv2/core.hpp>

#include <span>
#include <vector>

namespace orb {

/// Features of one image of the stereo pair, as produced by `OrbExtractor`. Non-owning views (plus a cv::Mat header).
struct StereoSideFeatures final {
  std::span<const cv::KeyPoint> keypoints;  ///< Level-0 coordinates, `octave` = pyramid level.
  cv::Mat descriptors;                      ///< CV_8UC1, one 32-byte row per keypoint.
  std::span<const cv::Mat> pyramid;         ///< The sharp image pyramid the keypoints were detected on.
};

/// Settings of `computeStereoMatches`. Defaults follow the original ORB-SLAM2 behaviour.
struct StereoMatchParams final {
  int maxDescriptorDistance = 75;  ///< Hamming distance limit for a candidate: (50 + 100) / 2 in the original.
  int windowHalf = 5;              ///< SAD window is (2 * windowHalf + 1)^2 = 11 x 11 pixels.
  int shiftRange = 5;              ///< The SAD window slides over -shiftRange..+shiftRange pixels (pyramid level).
  int levelTolerance = 1;          ///< A right candidate may differ by this many pyramid levels from the left keypoint.
  double rowBandScale = 2.0;       ///< Row band half height = rowBandScale * level scale [px].
  double outlierMedianFactor = 1.5 * 1.4;  ///< Keep matches with SAD <= factor * median SAD.
};

/// Result of the stereo matching: one entry per left keypoint, -1 when the keypoint has no valid stereo match.
struct StereoMatches final {
  std::vector<float> uRight;  ///< Sub-pixel x of the match in the right image (level-0 pixels).
  std::vector<float> depth;   ///< Depth [m] = bf / (uLeft - uRight).
};

/// Finds, for every left keypoint, the same scene point in the right image of a rectified pair, and turns the
/// disparity into depth. Pure function: the result depends only on the arguments.
///
/// For each left keypoint:
///   1. Candidates are right keypoints on (about) the same row (rectified images: the epipolar line is the row), whose
///      pyramid level differs by at most `levelTolerance`, and whose x lies in [uL - maxDisparity, uL]. The row band
///      of a right keypoint is wider on coarse levels (`rowBandScale` * scale, as its position is less precise): it
///      covers the integer rows [floor(y - band), ceil(y + band)], and the left keypoint looks up row lround(v).
///      maxDisparity = bf / minDepth, with minDepth = baseline: nothing closer than one baseline is expected.
///   2. The candidate with the smallest Hamming descriptor distance wins, if the distance is below
///      `maxDescriptorDistance`.
///   3. Refinement on the left keypoint's pyramid level: an 11 x 11 window around the left keypoint is compared (sum of
///      absolute differences, SAD, after subtracting each window's centre pixel to ignore brightness offsets) with
///      windows around the right match, slid by -shiftRange..+shiftRange pixels. A parabola through the SAD values at
///      the best shift and its two neighbours gives the sub-pixel shift. The result is scaled back to level 0.
///   4. The disparity must lie inside [0, maxDisparity]; a disparity <= 0 is set to 0.01 px (a very far point).
/// Finally, matches whose best SAD is above `outlierMedianFactor` times the median SAD of all matches are dropped.
/// (The comparison is `<=`, so a perfect-match image with median 0 does not reject everything.)
///
/// `scaleFactors` are the per-level scales (scaleFactor^level, e.g. `OrbExtractor::scaleFactors()`); they must be the
/// ones of the extractor that made the pyramids and keypoints. They are passed in, not recomputed, so that the matcher
/// can never disagree with the extractor.
///
/// Preconditions (asserted in debug builds): both pyramids have `scaleFactors.size()` levels of the same sizes, every
/// keypoint octave is in [0, scaleFactors.size()), `descriptors.rows == keypoints.size()` on both sides, `camera.bf >
/// 0`, `camera.fx > 0`.
[[nodiscard]] StereoMatches computeStereoMatches(const StereoSideFeatures& left, const StereoSideFeatures& right,
                                                 std::span<const float> scaleFactors, const StereoCamera& camera,
                                                 const StereoMatchParams& params = {});

}  // namespace orb

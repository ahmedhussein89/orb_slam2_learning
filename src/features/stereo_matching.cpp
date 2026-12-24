#include "features/stereo_matching.hpp"

#include "core/profiling.hpp"
#include "features/hamming.hpp"

#include <algorithm>
#include <array>
#include <cassert>
#include <climits>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <optional>
#include <span>
#include <utility>
#include <vector>

namespace orb {
namespace {

constexpr int kMaxShift = 16;  // upper limit of StereoMatchParams::shiftRange (sizes the SAD curve buffer)
constexpr float kNoMatch = -1.0F;

/// For every image row, the indices of the right keypoints whose row band covers it. A keypoint is inserted in
/// increasing index order, so the lists (and therefore the matching) are deterministic.
std::vector<std::vector<std::uint32_t>> buildRowIndex(std::span<const cv::KeyPoint> keypoints,
                                                      std::span<const float> scales, int nRows, double rowBandScale) {
  std::vector<std::vector<std::uint32_t>> rows(static_cast<std::size_t>(nRows));
  for (std::size_t i = 0; i < keypoints.size(); ++i) {
    const cv::KeyPoint& kp = keypoints[i];
    assert(kp.octave >= 0 && static_cast<std::size_t>(kp.octave) < scales.size());
    const float band = static_cast<float>(rowBandScale) * scales[static_cast<std::size_t>(kp.octave)];
    const int first = std::max(0, static_cast<int>(std::floor(kp.pt.y - band)));
    const int last = std::min(nRows - 1, static_cast<int>(std::ceil(kp.pt.y + band)));
    for (int row = first; row <= last; ++row) {
      rows[static_cast<std::size_t>(row)].push_back(static_cast<std::uint32_t>(i));
    }
  }
  return rows;
}

bool windowInside(const cv::Mat& image, int centerX, int centerY, int half) {
  return centerX - half >= 0 && centerX + half < image.cols && centerY - half >= 0 && centerY + half < image.rows;
}

/// SAD between the (2h+1) x (2h+1) window around (leftX, y) in `leftLevel` and the one around (rightX, y) in
/// `rightLevel`, after subtracting each window's centre pixel (insensitive to a brightness offset between the two
/// cameras). The caller guarantees that both windows are inside their images.
int sumAbsDiff(const cv::Mat& leftLevel, int leftX, const cv::Mat& rightLevel, int rightX, int y, int half) {
  const int leftCentre = leftLevel.at<std::uint8_t>(y, leftX);
  const int rightCentre = rightLevel.at<std::uint8_t>(y, rightX);
  int sad = 0;
  for (int dy = -half; dy <= half; ++dy) {
    const std::uint8_t* leftRow = leftLevel.ptr<std::uint8_t>(y + dy) + leftX;
    const std::uint8_t* rightRow = rightLevel.ptr<std::uint8_t>(y + dy) + rightX;
    for (int dx = -half; dx <= half; ++dx) {
      sad += std::abs((leftRow[dx] - leftCentre) - (rightRow[dx] - rightCentre));
    }
  }
  return sad;
}

/// Result of the sub-pixel search for one left keypoint.
struct Refined final {
  float uRight;  ///< x in the right image, level-0 pixels.
  int sad;       ///< SAD at the best integer shift.
};

/// Slides the left window over the right image around `rightX` (level pixels) and returns the sub-pixel position of
/// the best match, or no value if the search is not usable (window outside the image, minimum at the end of the
/// range so that no parabola can be fitted, or a parabola that moves the minimum by more than one pixel).
std::optional<Refined> refineWithSad(const cv::Mat& leftLevel, const cv::Mat& rightLevel, int leftX, int leftY,
                                     int rightX, float scale, const StereoMatchParams& params) {
  const int half = params.windowHalf;
  const int range = params.shiftRange;
  assert(half >= 0 && range >= 1 && range <= kMaxShift);

  if (!windowInside(leftLevel, leftX, leftY, half) || !windowInside(rightLevel, rightX - range, leftY, half) ||
      !windowInside(rightLevel, rightX + range, leftY, half)) {
    return std::nullopt;
  }

  std::array<int, 2 * kMaxShift + 1> sads{};
  int bestSad = INT_MAX;
  int bestShift = 0;
  for (int shift = -range; shift <= range; ++shift) {
    const int sad = sumAbsDiff(leftLevel, leftX, rightLevel, rightX + shift, leftY, half);
    const int slot = shift + range;
    sads[static_cast<std::size_t>(slot)] = sad;
    if (sad < bestSad) {
      bestSad = sad;
      bestShift = shift;
    }
  }

  // The minimum must have a neighbour on both sides for the parabola.
  if (bestShift == -range || bestShift == range) {
    return std::nullopt;
  }

  // Parabola through (-1, sadBefore), (0, sadBest), (+1, sadAfter): its vertex is at
  //   delta = (sadBefore - sadAfter) / (2 * (sadBefore + sadAfter - 2 * sadBest)).
  const int bestSlotInt = bestShift + range;
  const auto bestSlot = static_cast<std::size_t>(bestSlotInt);
  const double sadBefore = sads[bestSlot - 1];
  const double sadAfter = sads[bestSlot + 1];
  const double curvature = sadBefore + sadAfter - 2.0 * bestSad;
  const double delta = curvature > 0.0 ? (sadBefore - sadAfter) / (2.0 * curvature) : 0.0;
  if (std::abs(delta) > 1.0) {
    return std::nullopt;
  }

  return Refined{.uRight = scale * static_cast<float>(rightX + bestShift + delta), .sad = bestSad};
}

}  // namespace

StereoMatches computeStereoMatches(const StereoSideFeatures& left, const StereoSideFeatures& right,
                                   std::span<const float> scaleFactors, const StereoCamera& camera,
                                   const StereoMatchParams& params) {
  ORB_ZONE("computeStereoMatches");
  assert(camera.bf > 0.0 && camera.fx > 0.0);
  assert(static_cast<std::size_t>(left.descriptors.rows) == left.keypoints.size());
  assert(static_cast<std::size_t>(right.descriptors.rows) == right.keypoints.size());

  StereoMatches result;
  result.uRight.assign(left.keypoints.size(), kNoMatch);
  result.depth.assign(left.keypoints.size(), kNoMatch);
  if (left.keypoints.empty() || right.keypoints.empty()) {
    return result;
  }
  assert(!left.pyramid.empty() && left.pyramid.size() == scaleFactors.size() &&
         right.pyramid.size() == scaleFactors.size());
  const std::span<const float> scales = scaleFactors;
  const int nRows = left.pyramid.front().rows;
  const auto rowIndex = buildRowIndex(right.keypoints, scales, nRows, params.rowBandScale);

  // Disparity range: from 0 (infinitely far) to bf / minDepth with minDepth = baseline.
  const float minDisparity = 0.0F;
  const auto maxDisparity = static_cast<float>(camera.bf / camera.baseline());

  // (SAD, left keypoint index) of every accepted match, for the median test.
  std::vector<std::pair<int, std::size_t>> sadAndIndex;
  sadAndIndex.reserve(left.keypoints.size());

  for (std::size_t iLeft = 0; iLeft < left.keypoints.size(); ++iLeft) {
    const cv::KeyPoint& kpLeft = left.keypoints[iLeft];
    const int level = kpLeft.octave;
    assert(level >= 0 && std::cmp_less(level, scales.size()));
    const float uLeft = kpLeft.pt.x;
    const float vLeft = kpLeft.pt.y;

    // Step 1 + 2: best descriptor among the candidates on this row.
    const int row = static_cast<int>(std::lround(vLeft));
    if (row < 0 || row >= nRows) continue;
    const float minU = uLeft - maxDisparity;
    const float maxU = uLeft - minDisparity;

    const auto* descLeft = left.descriptors.ptr<unsigned char>(static_cast<int>(iLeft));
    int bestDistance = params.maxDescriptorDistance;
    std::optional<std::size_t> bestRight;
    for (const std::uint32_t iRight : rowIndex[static_cast<std::size_t>(row)]) {
      const cv::KeyPoint& kpRight = right.keypoints[iRight];
      if (std::abs(kpRight.octave - level) > params.levelTolerance) continue;
      if (kpRight.pt.x < minU || kpRight.pt.x > maxU) continue;

      const int distance = descriptorDistance(descLeft, right.descriptors.ptr<unsigned char>(static_cast<int>(iRight)));
      if (distance < bestDistance) {  // strict: the lowest index wins a tie
        bestDistance = distance;
        bestRight = iRight;
      }
    }
    if (!bestRight) continue;

    // Step 3: sub-pixel refinement on the left keypoint's pyramid level (both windows come from that level).
    const float scale = scales[static_cast<std::size_t>(level)];
    const cv::Mat& leftLevel = left.pyramid[static_cast<std::size_t>(level)];
    const cv::Mat& rightLevel = right.pyramid[static_cast<std::size_t>(level)];
    const int leftX = static_cast<int>(std::lround(uLeft / scale));
    const int leftY = static_cast<int>(std::lround(vLeft / scale));
    const int rightX = static_cast<int>(std::lround(right.keypoints[*bestRight].pt.x / scale));

    const auto refined = refineWithSad(leftLevel, rightLevel, leftX, leftY, rightX, scale, params);
    if (!refined) continue;

    // Step 4: disparity range check.
    float disparity = uLeft - refined->uRight;
    if (disparity < minDisparity || disparity > maxDisparity) continue;
    float uRight = refined->uRight;
    if (disparity <= 0.0F) {  // matches at infinity: keep them, with a tiny positive disparity
      disparity = 0.01F;
      uRight = uLeft - disparity;
    }

    result.uRight[iLeft] = uRight;
    result.depth[iLeft] = static_cast<float>(camera.bf) / disparity;
    sadAndIndex.emplace_back(refined->sad, iLeft);
  }

  // Outlier rejection: a match whose SAD is much worse than the typical one is probably wrong.
  if (!sadAndIndex.empty()) {
    std::ranges::sort(sadAndIndex);
    const std::size_t middle = sadAndIndex.size() / 2;
    const auto median = static_cast<double>(sadAndIndex[middle].first);
    const double limit = params.outlierMedianFactor * median;
    for (const auto& [sad, index] : sadAndIndex) {
      if (static_cast<double>(sad) > limit) {
        result.uRight[index] = kNoMatch;
        result.depth[index] = kNoMatch;
      }
    }
  }
  return result;
}

}  // namespace orb

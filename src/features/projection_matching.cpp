#include "features/projection_matching.hpp"

#include "features/hamming.hpp"

#include <algorithm>
#include <array>
#include <cassert>
#include <climits>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <utility>

namespace orb {
namespace {

constexpr std::uint32_t kNone = UINT32_MAX;

/// Keeps the matches in the three fullest bins of the histogram of (candidate angle - keypoint angle). A second or
/// third bin counts only if it holds at least 10 % of the fullest bin's matches. Removes the others from `matches`.
void filterByOrientation(std::vector<ProjectionMatch>& matches, std::span<const float> candidateAngles,
                         std::span<const cv::KeyPoint> keypoints, int nBins) {
  if (matches.empty() || nBins <= 0) return;
  const auto bins = static_cast<std::size_t>(nBins);

  std::vector<std::size_t> binOf(matches.size());
  std::vector<int> count(bins, 0);
  for (std::size_t m = 0; m < matches.size(); ++m) {
    float rotation = candidateAngles[matches[m].candidate] - keypoints[matches[m].keypoint].angle;
    rotation = std::fmod(rotation, 360.0F);
    if (rotation < 0.0F) rotation += 360.0F;
    // lround can give nBins for angles just below 360 degrees: that is bin 0 again.
    const long bin = std::lround(rotation * static_cast<float>(nBins) / 360.0F) % nBins;
    binOf[m] = static_cast<std::size_t>(bin);
    ++count[binOf[m]];
  }

  // The three fullest bins (ties: the lower bin index wins, for determinism).
  std::vector<std::size_t> order(bins);
  for (std::size_t b = 0; b < bins; ++b) order[b] = b;
  const std::size_t nTop = std::min<std::size_t>(3, bins);
  std::ranges::partial_sort(
      order.begin(), order.begin() + static_cast<std::ptrdiff_t>(nTop), order.end(),
      [&](std::size_t a, std::size_t b) { return count[a] != count[b] ? count[a] > count[b] : a < b; });
  if (order.empty()) return;  // cannot happen (nBins > 0); also tells the compiler that order[0] exists
  const int maxCount = count[order[0]];
  std::array<bool, 3> keepRank{true, false, false};
  for (std::size_t rank = 1; rank < nTop; ++rank) {
    keepRank[rank] = static_cast<float>(count[order[rank]]) >= 0.1F * static_cast<float>(maxCount);
  }
  std::vector<bool> keepBin(bins, false);
  for (std::size_t rank = 0; rank < nTop; ++rank) {
    if (keepRank[rank]) keepBin[order[rank]] = true;
  }

  std::size_t out = 0;
  for (std::size_t m = 0; m < matches.size(); ++m) {
    if (keepBin[binOf[m]]) matches[out++] = matches[m];
  }
  matches.resize(out);
}

}  // namespace

std::vector<ProjectionMatch> searchByProjection(const ProjectionCandidates& candidates, const ProjectionTarget& target,
                                                const ProjectionMatchParams& params) {
  const std::size_t nCandidates = candidates.pointsW.size();
  const std::size_t nKeypoints = target.keypoints.size();
  const auto nLevels = static_cast<int>(target.scaleFactors.size());
  assert(candidates.descriptors.size() == nCandidates * static_cast<std::size_t>(kDescriptorBytes));
  assert(candidates.levels.size() == nCandidates);
  assert(candidates.angles.empty() || candidates.angles.size() == nCandidates);
  assert(candidates.normals.empty() || candidates.normals.size() == nCandidates);
  assert(target.uRight.empty() || target.uRight.size() == nKeypoints);
  assert(target.excluded.empty() || target.excluded.size() == nKeypoints);
  assert(target.descriptors.rows == static_cast<int>(nKeypoints) && target.descriptors.cols == kDescriptorBytes);
  assert(!params.checkOrientation || candidates.angles.size() == nCandidates);

  std::vector<ProjectionMatch> matches;
  if (nCandidates == 0 || nKeypoints == 0 || nLevels == 0 || target.grid.empty()) {
    return matches;
  }

  const ImageBounds& bounds = target.grid.bounds;
  const Eigen::Vector3d cameraCenterW = target.tcw.inverse().translation();
  const bool useViewing = !candidates.normals.empty();
  const bool haveRight = !target.uRight.empty();
  const bool haveExcluded = !target.excluded.empty();

  // Step 1-4: best keypoint of each candidate.
  std::vector<std::uint32_t> found;  // reused grid query buffer
  std::vector<ProjectionMatch> best;
  best.reserve(nCandidates);
  for (std::size_t c = 0; c < nCandidates; ++c) {
    const Eigen::Vector3d pointCam = target.tcw * candidates.pointsW[c];
    if (!(pointCam.z() > 0.0)) continue;  // behind the camera (negated test also rejects NaN)

    const Eigen::Vector2d uv = target.camera.project(pointCam);
    const auto u = static_cast<float>(uv.x());
    const auto v = static_cast<float>(uv.y());
    // Negated "inside" test: also rejects NaN.
    const bool inside = u >= bounds.minX && u < bounds.maxX && v >= bounds.minY && v < bounds.maxY;
    if (!inside) continue;

    if (useViewing) {
      const Eigen::Vector3d toCamera = (cameraCenterW - candidates.pointsW[c]).normalized();
      if (toCamera.dot(candidates.normals[c]) < static_cast<double>(params.minViewCos)) continue;
    }

    const int level = std::clamp(candidates.levels[c], 0, nLevels - 1);
    const float radius = params.radius * target.scaleFactors[static_cast<std::size_t>(level)];
    const int minLevel = std::max(0, level - params.levelsBelow);
    const int maxLevel = std::min(nLevels - 1, level + params.levelsAbove);
    const auto uRightProjected = static_cast<float>(uv.x() - target.camera.bf / pointCam.z());

    featuresInArea(target.grid, target.keypoints, u, v, radius, minLevel, maxLevel, found);

    const std::uint8_t* descriptor = candidates.descriptors.data() + c * static_cast<std::size_t>(kDescriptorBytes);
    int bestDistance = INT_MAX;
    int secondDistance = INT_MAX;  // best distance on the level of the best keypoint
    int bestLevel = -1;
    int secondLevel = -1;
    std::uint32_t bestKeypoint = kNone;
    for (const std::uint32_t k : found) {
      if (haveExcluded && target.excluded[k] != 0) continue;
      if (haveRight && target.uRight[k] >= 0.0F && std::abs(uRightProjected - target.uRight[k]) > radius) continue;
      const int distance = descriptorDistance(descriptor, target.descriptors.ptr<unsigned char>(static_cast<int>(k)));
      const int keypointLevel = target.keypoints[k].octave;
      if (distance < bestDistance) {
        secondDistance = bestDistance;
        secondLevel = bestLevel;
        bestDistance = distance;
        bestLevel = keypointLevel;
        bestKeypoint = k;
      } else if (distance < secondDistance) {
        secondDistance = distance;
        secondLevel = keypointLevel;
      }
    }

    if (bestKeypoint == kNone || bestDistance > params.maxDescriptorDistance) continue;
    if (bestLevel == secondLevel &&
        static_cast<float>(bestDistance) > params.nnRatio * static_cast<float>(secondDistance)) {
      continue;  // ambiguous: a nearly as good keypoint on the same level
    }
    best.push_back({.candidate = static_cast<std::uint32_t>(c), .keypoint = bestKeypoint, .distance = bestDistance});
  }

  // One-to-one: of the candidates that picked the same keypoint, the smaller distance wins (the earlier candidate on
  // ties). `owner[k]` is the index into `best` of the current winner of keypoint k.
  std::vector<std::uint32_t> owner(nKeypoints, kNone);
  std::vector<bool> dropped(best.size(), false);
  for (std::size_t i = 0; i < best.size(); ++i) {
    std::uint32_t& current = owner[best[i].keypoint];
    if (current == kNone) {
      current = static_cast<std::uint32_t>(i);
    } else if (best[i].distance < best[current].distance) {
      dropped[current] = true;
      current = static_cast<std::uint32_t>(i);
    } else {
      dropped[i] = true;
    }
  }
  matches.reserve(best.size());
  for (std::size_t i = 0; i < best.size(); ++i) {
    if (!dropped[i]) matches.push_back(best[i]);
  }

  if (params.checkOrientation) {
    filterByOrientation(matches, candidates.angles, target.keypoints, params.orientationBins);
  }
  return matches;
}

}  // namespace orb

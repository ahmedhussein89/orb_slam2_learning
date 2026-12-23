#include "loop/loop_matching.hpp"

#include "features/bow_matching.hpp"
#include "features/keypoint_grid.hpp"
#include "features/projection_matching.hpp"
#include "map/keyframe.hpp"
#include "map/map.hpp"
#include "map/map_point.hpp"

#include <Eigen/Core>
#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <map>
#include <set>
#include <span>
#include <utility>
#include <vector>

namespace orb::loop {
namespace {

constexpr double kImageSizeFactor = 2.0;  // the principal point is taken as the image center
constexpr double kMinViewCos = 0.5;       // the original: a point seen from more than 60 degrees is skipped
constexpr int kLevelsBelow = 1;           // keypoint levels predicted - 1 .. predicted
constexpr int kLevelsAbove = 0;

bool usable(const KeyFrame& keyFrame) {
  return !keyFrame.keypoints.empty() && keyFrame.descriptors.isContinuous() &&
         std::cmp_equal(keyFrame.descriptors.rows, keyFrame.keypoints.size()) &&
         keyFrame.points.size() == keyFrame.keypoints.size();
}

std::vector<std::uint8_t> livePointFlags(const Map& map, const KeyFrame& keyFrame) {
  std::vector<std::uint8_t> flags(keyFrame.points.size(), 0);
  for (std::size_t i = 0; i < flags.size(); ++i) {
    flags[i] = map.mapPoint(keyFrame.points[i]) != nullptr ? 1 : 0;
  }
  return flags;
}

BowMatchSide sideOf(const KeyFrame& keyFrame, const std::vector<std::uint8_t>& flags) {
  return {.keypoints = keyFrame.keypoints,
          .descriptors = {keyFrame.descriptors.ptr<std::uint8_t>(), keyFrame.keypoints.size() * kDescriptorBytes},
          .features = keyFrame.bowFeatures,
          .valid = flags};
}

ImageBounds boundsOf(const KeyFrame& keyFrame) {
  return {.minX = 0.0F,
          .maxX = static_cast<float>(kImageSizeFactor * keyFrame.camera.cx),
          .minY = 0.0F,
          .maxY = static_cast<float>(kImageSizeFactor * keyFrame.camera.cy)};
}

/// Points to project into one keyframe: positions in the target CAMERA frame, plus what the matcher needs.
struct Projected final {
  std::vector<std::size_t> source;       ///< Caller's index of each candidate (gating drops some).
  std::vector<Eigen::Vector3d> pointsW;  ///< In the target's world frame: `target.tcw^-1 * camera point`.
  std::vector<std::uint8_t> descriptors;
  std::vector<int> levels;
};

/// Adds the point to `out` if its camera-frame position `pc` is inside its distance range (`minD` .. `maxD` already
/// include the 0.8 / 1.2 margins).
void addCandidate(Projected& out, std::size_t source, const Eigen::Vector3d& pc, const KeyFrame& target,
                  const MapPoint& point) {
  const double distance = pc.norm();
  if (distance < kMinDistanceFactor * point.minDistance || distance > kMaxDistanceFactor * point.maxDistance) {
    return;
  }
  out.source.push_back(source);
  out.pointsW.push_back(target.tcw.inverse() * pc);
  out.descriptors.insert(out.descriptors.end(), point.descriptor.begin(), point.descriptor.end());
  out.levels.push_back(predictOctave(point.maxDistance, distance, target.scaleFactors));
}

/// Runs the projection search of `candidates` in `target`; matches carry the caller's index in `candidate`.
std::vector<ProjectionMatch> project(const KeyFrame& target, const Projected& candidates, float radius,
                                     int maxDescriptorDistance, std::span<const std::uint8_t> excluded = {}) {
  if (candidates.source.empty()) {
    return {};
  }
  const KeypointGrid grid = buildKeypointGrid(target.keypoints, boundsOf(target));
  const ProjectionTarget searched{.keypoints = target.keypoints,
                                  .descriptors = target.descriptors,
                                  .grid = grid,
                                  .uRight = target.uRight,
                                  .scaleFactors = target.scaleFactors,
                                  .camera = target.camera,
                                  .tcw = target.tcw,
                                  .excluded = excluded};
  const ProjectionMatchParams params{.radius = radius,
                                     .maxDescriptorDistance = maxDescriptorDistance,
                                     .nnRatio = 1.0F,
                                     .levelsBelow = kLevelsBelow,
                                     .levelsAbove = kLevelsAbove,
                                     .checkOrientation = false};
  const ProjectionCandidates searchCandidates{.pointsW = candidates.pointsW,
                                              .descriptors = candidates.descriptors,
                                              .levels = candidates.levels,
                                              .angles = {},
                                              .normals = {}};
  return searchByProjection(searchCandidates, searched, params);
}

/// keypoint of `source` -> matched keypoint of `target`, for the live points of `source` seen through `toTarget`
/// (maps the source camera frame into the target camera frame). Skips the keypoints flagged in `skip`.
std::map<std::uint32_t, std::uint32_t> oneDirection(const Map& map, const KeyFrame& source, const KeyFrame& target,
                                                    const Sophus::SE3d& toTarget, const std::set<std::uint32_t>& skip,
                                                    float radius, int maxDescriptorDistance) {
  Projected candidates;
  std::vector<std::uint32_t> keypoints;  // candidate index -> source keypoint
  for (std::size_t i = 0; i < source.points.size(); ++i) {
    const MapPoint* point = map.mapPoint(source.points[i]);
    if (point == nullptr || skip.contains(static_cast<std::uint32_t>(i))) {
      continue;
    }
    const Eigen::Vector3d inTarget = toTarget * (source.tcw * point->positionW);
    if (inTarget.z() <= 0.0) {
      continue;
    }
    keypoints.push_back(static_cast<std::uint32_t>(i));
    addCandidate(candidates, keypoints.size() - 1, inTarget, target, *point);
  }
  std::map<std::uint32_t, std::uint32_t> result;
  // Target keypoints that already belong to a pair are NOT hidden from this search (as in the original): a point
  // that finds one as its best match is dropped by the mutual check, instead of falling back to a worse neighbor.
  for (const ProjectionMatch& match : project(target, candidates, radius, maxDescriptorDistance)) {
    result.emplace(keypoints.at(candidates.source.at(match.candidate)), match.keypoint);
  }
  return result;
}

}  // namespace

KeypointPairs matchByBow(const Map& map, KeyFrameId first, KeyFrameId second, const BowMatchParams& params) {
  const KeyFrame* a = map.keyFrame(first);
  const KeyFrame* b = map.keyFrame(second);
  if (a == nullptr || b == nullptr || !usable(*a) || !usable(*b) || a->bowFeatures.empty() || b->bowFeatures.empty()) {
    return {};
  }
  const std::vector<std::uint8_t> flagsA = livePointFlags(map, *a);
  const std::vector<std::uint8_t> flagsB = livePointFlags(map, *b);
  return searchByBoW(sideOf(*a, flagsA), sideOf(*b, flagsB), params);
}

KeypointPairs searchBySim3(const Map& map, KeyFrameId first, KeyFrameId second, const Sophus::SE3d& t12,
                           std::span<const BowMatch> existing, float radius, int maxDescriptorDistance) {
  const KeyFrame* a = map.keyFrame(first);
  const KeyFrame* b = map.keyFrame(second);
  if (a == nullptr || b == nullptr || !usable(*a) || !usable(*b)) {
    return {};
  }
  std::set<std::uint32_t> takenA;
  std::set<std::uint32_t> takenB;
  for (const BowMatch& match : existing) {
    takenA.insert(match.first);
    takenB.insert(match.second);
  }
  // Points of keyframe 1 into image 2 with t12^-1, points of keyframe 2 into image 1 with t12.
  const auto forward = oneDirection(map, *a, *b, t12.inverse(), takenA, radius, maxDescriptorDistance);
  const auto backward = oneDirection(map, *b, *a, t12, takenB, radius, maxDescriptorDistance);
  KeypointPairs added;
  for (const auto& [keypointA, keypointB] : forward) {
    const auto mutual = backward.find(keypointB);
    if (!takenB.contains(keypointB) && mutual != backward.end() && mutual->second == keypointA) {
      added.push_back({.first = keypointA, .second = keypointB, .distance = 0});
    }
  }
  return added;
}

int searchByProjectionWithPose(const Map& map, KeyFrameId target, const Sophus::SE3d& tcw,
                               std::span<const MapPointId> points, std::vector<MapPointId>& matched, float radius,
                               int maxDescriptorDistance) {
  const KeyFrame* keyFrame = map.keyFrame(target);
  if (keyFrame == nullptr || !usable(*keyFrame)) {
    return 0;
  }
  matched.resize(keyFrame->keypoints.size());
  const std::set<MapPointId> alreadyFound(matched.begin(), matched.end());
  const Eigen::Vector3d center = tcw.inverse().translation();

  Projected candidates;
  std::vector<MapPointId> ids;
  for (const MapPointId id : points) {
    const MapPoint* point = map.mapPoint(id);
    if (point == nullptr || alreadyFound.contains(id)) {
      continue;
    }
    const Eigen::Vector3d inCamera = tcw * point->positionW;
    if (inCamera.z() <= 0.0) {
      continue;
    }
    // Angle between the mean viewing direction (camera -> point) and the ray from the (corrected) camera.
    const double distance = inCamera.norm();
    if (point->normal.squaredNorm() > 0.0 && point->normal.dot(point->positionW - center) < kMinViewCos * distance) {
      continue;
    }
    ids.push_back(id);
    // The matcher projects with the keyframe's own pose: express the point in its world frame.
    addCandidate(candidates, ids.size() - 1, inCamera, *keyFrame, *point);
  }
  int added = 0;
  std::vector<std::uint8_t> taken(matched.size(), 0);
  for (std::size_t i = 0; i < matched.size(); ++i) {
    taken[i] = matched[i].valid() ? 1 : 0;
  }
  for (const ProjectionMatch& match : project(*keyFrame, candidates, radius, maxDescriptorDistance, taken)) {
    matched.at(match.keypoint) = ids.at(candidates.source.at(match.candidate));
    ++added;
  }
  return added;
}

}  // namespace orb::loop

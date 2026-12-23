#include "mapping/fusion.hpp"

#include "features/keypoint_grid.hpp"
#include "features/projection_matching.hpp"
#include "map/keyframe.hpp"
#include "map/map.hpp"
#include "map/map_point.hpp"

#include <opencv2/core/types.hpp>

#include <Eigen/Core>
#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <map>
#include <set>
#include <unordered_set>
#include <utility>
#include <vector>

namespace orb {
namespace {

constexpr double kMinNormalNorm2 = 0.5;  // a point normal is a unit vector or zero (unknown)
constexpr int kLevelsBelow = 1;          // keypoint levels predicted - 1 .. predicted
constexpr int kLevelsAbove = 0;
constexpr double kImageSizeFactor = 2.0;  // the principal point is taken as the image center

bool observedBy(const MapPoint& point, KeyFrameId keyFrame) {
  return std::ranges::any_of(
      point.observations, [keyFrame](const MapObservation& observation) { return observation.keyFrame == keyFrame; });
}

ImageBounds boundsOf(const KeyFrame& keyFrame, const FusionParams& params) {
  if (params.imageBounds.maxX > params.imageBounds.minX && params.imageBounds.maxY > params.imageBounds.minY) {
    return params.imageBounds;
  }
  return {.minX = 0.0F,
          .maxX = static_cast<float>(kImageSizeFactor * keyFrame.camera.cx),
          .minY = 0.0F,
          .maxY = static_cast<float>(kImageSizeFactor * keyFrame.camera.cy)};
}

/// Reprojection error of `pointW` against keypoint `keypoint` of `keyFrame`, within chi2 (the right image counts for a
/// stereo keypoint). The sigma of a keypoint is the scale factor of its level.
bool reprojectsWell(const KeyFrame& keyFrame, const Eigen::Vector3d& pointW, std::size_t keypoint,
                    const FusionParams& params) {
  const Eigen::Vector3d pointCam = keyFrame.tcw * pointW;
  if (!(pointCam.z() > 0.0)) {
    return false;
  }
  const Eigen::Vector2d pixel = keyFrame.camera.project(pointCam);
  const cv::KeyPoint& observed = keyFrame.keypoints.at(keypoint);
  const double errorX = pixel.x() - static_cast<double>(observed.pt.x);
  const double errorY = pixel.y() - static_cast<double>(observed.pt.y);
  double scale = 1.0;
  if (observed.octave >= 0 && std::cmp_less(observed.octave, keyFrame.scaleFactors.size())) {
    scale = static_cast<double>(keyFrame.scaleFactors.at(static_cast<std::size_t>(observed.octave)));
  }
  const double sigma2 = scale * scale;
  const bool stereo = keypoint < keyFrame.uRight.size() && keyFrame.uRight.at(keypoint) >= 0.0F;
  if (stereo) {
    const double errorRight =
        (pixel.x() - (keyFrame.camera.bf / pointCam.z())) - static_cast<double>(keyFrame.uRight.at(keypoint));
    return ((errorX * errorX) + (errorY * errorY) + (errorRight * errorRight)) <= params.chi2Stereo * sigma2;
  }
  return ((errorX * errorX) + (errorY * errorY)) <= params.chi2Mono * sigma2;
}

/// First-level neighbors of `current` followed by the second-level ones (no repeats, not `current`).
std::vector<KeyFrameId> collectTargets(const Map& map, KeyFrameId current, const FusionParams& params) {
  std::vector<KeyFrameId> targets = map.bestCovisibleKeyFrames(current, params.numFirstNeighbors);
  std::set<KeyFrameId> seen(targets.begin(), targets.end());
  seen.insert(current);
  const std::vector<KeyFrameId> first = targets;
  for (const KeyFrameId neighbor : first) {
    for (const KeyFrameId second : map.bestCovisibleKeyFrames(neighbor, params.numSecondNeighbors)) {
      if (seen.insert(second).second) {
        targets.push_back(second);
      }
    }
  }
  return targets;
}

/// Projects `candidates` into `target` and appends the merges and links of the matches to `plan`.
void fuseInto(const Map& map, KeyFrameId targetId, const std::vector<MapPointId>& candidates,
              const FusionParams& params, FusionPlan& plan) {
  const KeyFrame* target = map.keyFrame(targetId);
  if (target == nullptr || target->keypoints.empty() ||
      std::cmp_not_equal(target->descriptors.rows, target->keypoints.size())) {
    return;
  }
  const Eigen::Vector3d center = target->cameraCenter();

  // Search arrays (struct of arrays) of the candidates that can be seen from the target.
  std::vector<MapPointId> ids;
  std::vector<Eigen::Vector3d> positions;
  std::vector<std::uint8_t> descriptors;
  std::vector<int> levels;
  std::vector<Eigen::Vector3d> normals;
  for (const MapPointId pointId : candidates) {
    const MapPoint* point = map.mapPoint(pointId);
    if (point == nullptr || observedBy(*point, targetId) || point->normal.squaredNorm() < kMinNormalNorm2) {
      continue;
    }
    const double distance = (point->positionW - center).norm();
    if (distance < kMinDistanceFactor * point->minDistance || distance > kMaxDistanceFactor * point->maxDistance) {
      continue;
    }
    ids.push_back(pointId);
    positions.push_back(point->positionW);
    descriptors.insert(descriptors.end(), point->descriptor.begin(), point->descriptor.end());
    levels.push_back(predictOctave(point->maxDistance, distance, target->scaleFactors));
    normals.emplace_back(-point->normal);  // the matcher wants point -> camera
  }
  if (ids.empty()) {
    return;
  }

  const KeypointGrid grid = buildKeypointGrid(target->keypoints, boundsOf(*target, params));
  const ProjectionTarget searched{.keypoints = target->keypoints,
                                  .descriptors = target->descriptors,
                                  .grid = grid,
                                  .uRight = target->uRight,
                                  .scaleFactors = target->scaleFactors,
                                  .camera = target->camera,
                                  .tcw = target->tcw};
  const ProjectionMatchParams matchParams{.radius = params.radius,
                                          .maxDescriptorDistance = params.maxDescriptorDistance,
                                          .nnRatio = 1.0F,
                                          .levelsBelow = kLevelsBelow,
                                          .levelsAbove = kLevelsAbove,
                                          .checkOrientation = false,
                                          .minViewCos = params.minViewCos};
  const ProjectionCandidates searchCandidates{
      .pointsW = positions, .descriptors = descriptors, .levels = levels, .angles = {}, .normals = normals};

  for (const ProjectionMatch& match : searchByProjection(searchCandidates, searched, matchParams)) {
    if (params.checkReprojection && !reprojectsWell(*target, positions.at(match.candidate), match.keypoint, params)) {
      continue;
    }
    const MapPointId point = ids.at(match.candidate);
    const MapPointId existing = target->points.at(match.keypoint);
    if (existing.valid()) {
      plan.merges.push_back({.first = point, .second = existing, .keepFirst = params.keepCandidate});
    } else {
      plan.links.push_back({.point = point, .keyFrame = targetId, .keypoint = match.keypoint});
    }
  }
}

/// Follows the "replaced by" chain to the surviving point.
MapPointId resolve(const std::map<MapPointId, MapPointId>& replacedBy, MapPointId point) {
  for (auto found = replacedBy.find(point); found != replacedBy.end(); found = replacedBy.find(point)) {
    point = found->second;
  }
  return point;
}

/// What `applyFusion` collects while it applies the plan.
struct ApplyState final {
  FusionStats stats;
  std::map<MapPointId, MapPointId> replacedBy;
  std::set<KeyFrameId> changedKeyFrames;
  std::set<MapPointId> changedPoints;
};

/// Merges two points: the one with more observations is kept (ties: the older), the other one's observations move over.
void applyMerge(Map& map, const FusionMerge& merge, ApplyState& state) {
  const MapPointId firstId = resolve(state.replacedBy, merge.first);
  const MapPointId secondId = resolve(state.replacedBy, merge.second);
  const MapPoint* first = map.mapPoint(firstId);
  const MapPoint* second = map.mapPoint(secondId);
  if (firstId == secondId || first == nullptr || second == nullptr) {
    return;
  }
  const bool keepFirst = merge.keepFirst || (first->observations.size() != second->observations.size()
                                                 ? first->observations.size() > second->observations.size()
                                                 : first->serial < second->serial);
  const MapPointId keep = keepFirst ? firstId : secondId;
  const MapPointId drop = keepFirst ? secondId : firstId;
  const int dropVisible = keepFirst ? second->visible : first->visible;
  const int dropFound = keepFirst ? second->found : first->found;
  const std::vector<MapObservation> moved =
      keepFirst ? second->observations : first->observations;  // copy: erase changes it
  for (const MapObservation& observation : moved) {
    map.eraseObservation(drop, observation.keyFrame);
    state.changedKeyFrames.insert(observation.keyFrame);
    if (map.addObservation(keep, observation.keyFrame, observation.keypoint)) {
      ++state.stats.observationsAdded;
    }
  }
  // The kept point inherits the search statistics of the dropped one (both start at 1 as in the original, so the ratio
  // of a point that was never counted stays 1).
  map.addPointSearchCounts(keep, dropVisible, dropFound);
  state.replacedBy[drop] = keep;
  state.changedPoints.insert(keep);
  ++state.stats.pointsMerged;
}

}  // namespace

void fuseIntoKeyFrame(const Map& map, KeyFrameId target, const std::vector<MapPointId>& candidates,
                      const FusionParams& params, FusionPlan& plan) {
  fuseInto(map, target, candidates, params, plan);
}

std::vector<KeyFrameId> fusionNeighborhood(const Map& map, KeyFrameId current, const FusionParams& params) {
  if (map.keyFrame(current) == nullptr) {
    return {};
  }
  std::vector<KeyFrameId> out = collectTargets(map, current, params);
  out.push_back(current);
  return out;
}

FusionPlan searchInNeighbors(const Map& map, KeyFrameId current, const FusionParams& params) {
  FusionPlan plan;
  const KeyFrame* currentKeyFrame = map.keyFrame(current);
  if (currentKeyFrame == nullptr) {
    return plan;
  }
  const std::vector<KeyFrameId> targets = collectTargets(map, current, params);

  // 1. The points of the current keyframe into every neighbor.
  std::vector<MapPointId> currentPoints;
  for (const MapPointId pointId : currentKeyFrame->points) {
    if (pointId.valid()) {
      currentPoints.push_back(pointId);
    }
  }
  for (const KeyFrameId target : targets) {
    fuseInto(map, target, currentPoints, params, plan);
  }

  // 2. The points of all neighbors into the current keyframe (each point once).
  std::vector<MapPointId> neighborPoints;
  std::unordered_set<std::uint64_t> seen;
  for (const KeyFrameId target : targets) {
    const KeyFrame* neighbor = map.keyFrame(target);
    if (neighbor == nullptr) {
      continue;
    }
    for (const MapPointId pointId : neighbor->points) {
      const MapPoint* point = map.mapPoint(pointId);
      if (point != nullptr && seen.insert(point->serial).second) {
        neighborPoints.push_back(pointId);
      }
    }
  }
  fuseInto(map, current, neighborPoints, params, plan);
  return plan;
}

FusionStats applyFusion(Map& map, KeyFrameId current, const FusionPlan& plan) {
  ApplyState state;
  for (const FusionMerge& merge : plan.merges) {
    applyMerge(map, merge, state);
  }
  for (const FusionLink& link : plan.links) {
    const MapPointId point = resolve(state.replacedBy, link.point);
    if (map.addObservation(point, link.keyFrame, link.keypoint)) {
      state.changedKeyFrames.insert(link.keyFrame);
      state.changedPoints.insert(point);
      ++state.stats.observationsAdded;
    }
  }

  // Refresh derived data: the changed points and every point of the current keyframe (as the original does).
  if (const KeyFrame* currentKeyFrame = map.keyFrame(current); currentKeyFrame != nullptr) {
    for (const MapPointId pointId : currentKeyFrame->points) {
      if (pointId.valid()) {
        state.changedPoints.insert(pointId);
      }
    }
  }
  for (const MapPointId pointId : state.changedPoints) {
    map.updateMapPoint(pointId);
  }
  state.changedKeyFrames.insert(current);
  for (const KeyFrameId handle : state.changedKeyFrames) {
    map.updateCovisibility(handle);
  }
  return state.stats;
}

}  // namespace orb

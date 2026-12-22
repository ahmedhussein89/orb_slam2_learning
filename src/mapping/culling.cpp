#include "mapping/culling.hpp"

#include "map/keyframe.hpp"
#include "map/map.hpp"
#include "map/map_point.hpp"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <iterator>
#include <span>
#include <utility>
#include <vector>

namespace orb {
namespace {

/// The keyframe with the lowest serial (invalid ID for an empty map).
KeyFrameId oldestKeyFrame(const Map& map) {
  KeyFrameId oldest;
  std::uint64_t oldestSerial = 0;
  map.keyFrames().forEach([&](KeyFrameId handle, const KeyFrame& keyFrame) {
    if (!oldest.valid() || keyFrame.serial < oldestSerial) {
      oldest = handle;
      oldestSerial = keyFrame.serial;
    }
  });
  return oldest;
}

/// True if the keypoint of `keyFrame` takes part in the redundancy test: it has a map point and, for a stereo camera,
/// a depth within `thDepth`.
bool isCheckedPoint(const KeyFrame& keyFrame, std::size_t keypoint) {
  if (!keyFrame.points.at(keypoint).valid()) {
    return false;
  }
  if (keyFrame.camera.bf <= 0.0) {
    return true;
  }
  if (keypoint >= keyFrame.depth.size()) {
    return false;
  }
  const auto depth = static_cast<double>(keyFrame.depth.at(keypoint));
  return depth >= 0.0 && depth <= keyFrame.thDepth;
}

/// True if at least `params.minOtherObservers` keyframes other than `self` observe `point` at a keypoint level of at
/// most `octave + slack`.
bool observedByOthers(const Map& map, const MapPoint& point, KeyFrameId self, int octave,
                      const KeyFrameCullingParams& params) {
  if (std::cmp_less(point.observations.size(), params.minOtherObservers + 1)) {
    return false;
  }
  int count = 0;
  for (const MapObservation& obs : point.observations) {
    if (obs.keyFrame == self) {
      continue;
    }
    const KeyFrame* other = map.keyFrame(obs.keyFrame);
    if (other == nullptr || obs.keypoint >= other->keypoints.size()) {
      continue;
    }
    if (other->keypoints.at(obs.keypoint).octave <= octave + params.scaleLevelSlack &&
        ++count >= params.minOtherObservers) {
      return true;
    }
  }
  return false;
}

}  // namespace

std::vector<MapPointId> findCullableMapPoints(const Map& map, KeyFrameId current, const MapPointCullingParams& params) {
  std::vector<MapPointId> out;
  const KeyFrame* currentKeyFrame = map.keyFrame(current);
  if (currentKeyFrame == nullptr) {
    return out;
  }
  const std::uint64_t currentSerial = currentKeyFrame->serial;

  // Creation serials of the keyframes up to the current one: a point's age is how many of them came after it.
  std::vector<std::uint64_t> serials;
  map.keyFrames().forEach([&](KeyFrameId, const KeyFrame& keyFrame) {
    if (keyFrame.serial <= currentSerial) {
      serials.push_back(keyFrame.serial);
    }
  });
  std::ranges::sort(serials);

  map.mapPoints().forEach([&](MapPointId handle, const MapPoint& point) {
    const auto firstNewer = std::ranges::upper_bound(serials, point.serial);
    const int age = static_cast<int>(std::distance(firstNewer, serials.end()));
    if (age >= params.checkedKeyFrames) {
      return;
    }
    const bool lowRatio = point.visible > 0 && static_cast<double>(point.found) < params.minFoundRatio * point.visible;
    const bool fewObservations =
        age >= params.minAgeForObservationCheck &&
        map.weightedObservations(handle, params.stereoObservationWeight) <= params.maxWeightedObservations;
    if (lowRatio || fewObservations) {
      out.push_back(handle);
    }
  });
  return out;
}

int cullMapPoints(Map& map, std::span<const MapPointId> points) {
  // Observers first: erasing a point lowers the shared-point counts of their covisibility edges.
  std::vector<KeyFrameId> observers;
  for (const MapPointId handle : points) {
    if (const MapPoint* point = map.mapPoint(handle); point != nullptr) {
      for (const MapObservation& obs : point->observations) {
        observers.push_back(obs.keyFrame);
      }
    }
  }
  int erased = 0;
  for (const MapPointId handle : points) {
    if (map.eraseMapPoint(handle)) {
      ++erased;
    }
  }
  std::ranges::sort(observers);
  observers.erase(std::ranges::unique(observers).begin(), observers.end());
  for (const KeyFrameId observer : observers) {
    map.updateCovisibility(observer);  // no-op for a keyframe that is gone
  }
  return erased;
}

bool isKeyFrameRedundant(const Map& map, KeyFrameId keyFrame, const KeyFrameCullingParams& params) {
  const KeyFrame* target = map.keyFrame(keyFrame);
  if (target == nullptr || keyFrame == oldestKeyFrame(map)) {
    return false;
  }
  int checked = 0;
  int redundant = 0;
  for (std::size_t i = 0; i < target->points.size(); ++i) {
    if (!isCheckedPoint(*target, i)) {
      continue;
    }
    const MapPoint* point = map.mapPoint(target->points.at(i));
    if (point == nullptr || i >= target->keypoints.size()) {
      continue;
    }
    ++checked;
    if (observedByOthers(map, *point, keyFrame, target->keypoints.at(i).octave, params)) {
      ++redundant;
    }
  }
  return static_cast<double>(redundant) > params.redundantRatio * checked;
}

std::vector<KeyFrameId> findRedundantKeyFrames(const Map& map, KeyFrameId current,
                                               const KeyFrameCullingParams& params) {
  std::vector<KeyFrameId> out;
  const KeyFrame* currentKeyFrame = map.keyFrame(current);
  if (currentKeyFrame == nullptr) {
    return out;
  }
  for (const CovisibilityEdge& edge : currentKeyFrame->covisibility) {
    if (edge.keyFrame != current && isKeyFrameRedundant(map, edge.keyFrame, params)) {
      out.push_back(edge.keyFrame);
    }
  }
  return out;
}

int cullKeyFrames(Map& map, std::span<const KeyFrameId> candidates, const KeyFrameCullingParams& params) {
  int erased = 0;
  for (const KeyFrameId handle : candidates) {
    if (isKeyFrameRedundant(map, handle, params) && map.eraseKeyFrame(handle)) {
      ++erased;
    }
  }
  return erased;
}

}  // namespace orb

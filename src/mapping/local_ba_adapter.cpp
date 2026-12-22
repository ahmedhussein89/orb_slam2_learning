#include "mapping/local_ba_adapter.hpp"

#include "map/keyframe.hpp"
#include "map/map.hpp"
#include "map/map_point.hpp"
#include "optim/local_ba.hpp"

#include <opencv2/core/types.hpp>

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <optional>
#include <unordered_map>
#include <utility>
#include <vector>

namespace orb {
namespace {

// Weight of a keypoint of pyramid level `octave`: 1 / sigma^2 with sigma = scaleFactor^octave pixels.
double inverseSigma2(const KeyFrame& keyFrame, int octave) {
  if (octave < 0 || std::cmp_greater_equal(octave, keyFrame.scaleFactors.size())) {
    return 1.0;
  }
  const auto scale = static_cast<double>(keyFrame.scaleFactors.at(static_cast<std::size_t>(octave)));
  return 1.0 / (scale * scale);
}

std::uint64_t oldestKeyFrameSerial(const Map& map) {
  std::uint64_t oldest = std::numeric_limits<std::uint64_t>::max();
  map.keyFrames().forEach(
      [&oldest](KeyFrameId /*id*/, const KeyFrame& keyFrame) { oldest = std::min(oldest, keyFrame.serial); });
  return oldest;
}

}  // namespace

std::optional<LocalBaInput> buildLocalBaInput(const Map& map, KeyFrameId current) {
  const KeyFrame* currentKeyFrame = map.keyFrame(current);
  if (currentKeyFrame == nullptr) {
    return std::nullopt;
  }

  LocalBaInput input;
  input.camera = {.fx = currentKeyFrame->camera.fx,
                  .fy = currentKeyFrame->camera.fy,
                  .cx = currentKeyFrame->camera.cx,
                  .cy = currentKeyFrame->camera.cy,
                  .bf = currentKeyFrame->camera.bf};
  const std::uint64_t oldest = oldestKeyFrameSerial(map);

  // Index tables keyed by creation serial (never reused), not by slot.
  std::unordered_map<std::uint64_t, std::uint32_t> keyFrameIndex;
  std::unordered_map<std::uint64_t, std::uint32_t> pointIndex;
  const auto addKeyFrame = [&](KeyFrameId handle, const KeyFrame& keyFrame, bool local) {
    keyFrameIndex.emplace(keyFrame.serial, static_cast<std::uint32_t>(input.keyFrames.size()));
    input.keyFrames.push_back(handle);
    input.problem.keyFrames.push_back({.tcw = keyFrame.tcw, .fixed = !local || keyFrame.serial == oldest});
  };

  // Local keyframes: current first, then its covisible neighbors (strongest first).
  addKeyFrame(current, *currentKeyFrame, true);
  for (const CovisibilityEdge& edge : currentKeyFrame->covisibility) {
    const KeyFrame* neighbor = map.keyFrame(edge.keyFrame);
    if (neighbor != nullptr && !keyFrameIndex.contains(neighbor->serial)) {
      addKeyFrame(edge.keyFrame, *neighbor, true);
    }
  }
  const std::size_t numLocal = input.keyFrames.size();

  // Local points: everything the local keyframes observe.
  for (std::size_t k = 0; k < numLocal; ++k) {
    const KeyFrame* keyFrame = map.keyFrame(input.keyFrames.at(k));
    if (keyFrame == nullptr) {
      continue;
    }
    for (const MapPointId pointId : keyFrame->points) {
      const MapPoint* point = map.mapPoint(pointId);
      if (point == nullptr || pointIndex.contains(point->serial)) {
        continue;
      }
      pointIndex.emplace(point->serial, static_cast<std::uint32_t>(input.points.size()));
      input.points.push_back(pointId);
      input.problem.points.push_back(point->positionW);
    }
  }
  if (input.points.empty()) {
    return std::nullopt;
  }

  // Observations of the local points; keyframes outside the local set that see them become fixed keyframes.
  for (std::size_t pi = 0; pi < input.points.size(); ++pi) {
    const MapPoint* point = map.mapPoint(input.points.at(pi));
    if (point == nullptr) {
      continue;
    }
    for (const MapObservation& observation : point->observations) {
      const KeyFrame* keyFrame = map.keyFrame(observation.keyFrame);
      if (keyFrame == nullptr || observation.keypoint >= keyFrame->keypoints.size() ||
          observation.keypoint >= keyFrame->uRight.size()) {
        continue;
      }
      if (!keyFrameIndex.contains(keyFrame->serial)) {
        addKeyFrame(observation.keyFrame, *keyFrame, false);
      }
      const cv::KeyPoint& keypoint = keyFrame->keypoints.at(observation.keypoint);
      optim::BaObservation obs;
      obs.keyFrame = keyFrameIndex.at(keyFrame->serial);
      obs.point = static_cast<std::uint32_t>(pi);
      obs.uv = {static_cast<double>(keypoint.pt.x), static_cast<double>(keypoint.pt.y)};
      obs.uRight = static_cast<double>(keyFrame->uRight.at(observation.keypoint));
      obs.invSigma2 = inverseSigma2(*keyFrame, keypoint.octave);
      input.problem.observations.push_back(obs);
    }
  }
  return input;
}

LocalBaApplyStats applyLocalBa(Map& map, const LocalBaInput& input, const optim::LocalBaResult& result) {
  LocalBaApplyStats stats;
  if (result.stopped || result.poses.size() != input.keyFrames.size() || result.points.size() != input.points.size()) {
    return stats;
  }
  for (std::size_t k = 0; k < input.keyFrames.size(); ++k) {
    if (input.problem.keyFrames.at(k).fixed) {
      continue;
    }
    if (map.setKeyFramePose(input.keyFrames.at(k), result.poses.at(k))) {
      ++stats.posesUpdated;
    }
  }
  for (std::size_t pi = 0; pi < input.points.size(); ++pi) {
    if (map.setMapPointPosition(input.points.at(pi), result.points.at(pi))) {
      ++stats.pointsUpdated;
    }
  }
  std::vector<KeyFrameId> touched;  // keyframes that lost an observation
  for (const std::uint32_t index : result.outliers) {
    const optim::BaObservation& obs = input.problem.observations.at(index);
    if (map.eraseObservation(input.points.at(obs.point), input.keyFrames.at(obs.keyFrame))) {
      ++stats.observationsErased;
      touched.push_back(input.keyFrames.at(obs.keyFrame));
    }
  }
  // Every shared-point count that changed involves a touched keyframe, and `updateCovisibility` mirrors its edges into
  // the neighbors, so refreshing these keyframes is enough. Index order (outliers ascending) keeps it deterministic.
  std::ranges::sort(touched);
  touched.erase(std::ranges::unique(touched).begin(), touched.end());
  for (const KeyFrameId handle : touched) {
    map.updateCovisibility(handle);
  }
  // Normals and distance ranges depend on the new poses and positions. A point erased above (no observations left)
  // is stale now and skipped by the ID lookup.
  for (const MapPointId point : input.points) {
    map.updateMapPoint(point);
  }
  return stats;
}

}  // namespace orb

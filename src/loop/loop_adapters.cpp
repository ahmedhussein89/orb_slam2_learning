#include "loop/loop_adapters.hpp"

#include "map/keyframe.hpp"
#include "map/map.hpp"
#include "map/map_point.hpp"
#include "optim/essential_graph.hpp"
#include "optim/global_ba.hpp"

#include <opencv2/core/types.hpp>

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <map>
#include <optional>
#include <set>
#include <utility>
#include <vector>

namespace orb::loop {
namespace {

/// Keyframes oldest first (creation serial), the order of every problem built here. The pointers are valid while the
/// caller's lock is held.
struct OrderedKeyFrames final {
  std::vector<KeyFrameId> ids;
  std::vector<const KeyFrame*> frames;
};

OrderedKeyFrames keyFramesBySerial(const Map& map) {
  std::vector<std::pair<std::uint64_t, std::pair<KeyFrameId, const KeyFrame*>>> ordered;
  map.keyFrames().forEach([&ordered](KeyFrameId id, const KeyFrame& keyFrame) {
    ordered.emplace_back(keyFrame.serial, std::pair{id, &keyFrame});
  });
  std::ranges::sort(ordered, {}, &decltype(ordered)::value_type::first);
  OrderedKeyFrames out;
  for (const auto& entry : ordered) {
    out.ids.push_back(entry.second.first);
    out.frames.push_back(entry.second.second);
  }
  return out;
}

double inverseSigma2(const KeyFrame& keyFrame, int octave) {
  if (octave < 0 || std::cmp_greater_equal(octave, keyFrame.scaleFactors.size())) {
    return 1.0;
  }
  const auto scale = static_cast<double>(keyFrame.scaleFactors.at(static_cast<std::size_t>(octave)));
  return 1.0 / (scale * scale);
}

/// Parent in the spanning tree: the stored one if it is alive, else the strongest covisible keyframe that is older.
std::optional<KeyFrameId> parentOf(const Map& map, const EssentialGraphContext& context, KeyFrameId id,
                                   const KeyFrame& keyFrame) {
  if (const auto stored = context.parents.find(id); stored != context.parents.end()) {
    if (map.keyFrame(stored->second) != nullptr) {
      return stored->second;
    }
  }
  for (const CovisibilityEdge& edge : keyFrame.covisibility) {  // strongest first
    if (edge.serial < keyFrame.serial && map.keyFrame(edge.keyFrame) != nullptr) {
      return edge.keyFrame;
    }
  }
  return std::nullopt;
}

Sophus::SE3d poseBefore(const EssentialGraphContext& context, KeyFrameId id, const Sophus::SE3d& mapPose) {
  const auto found = context.nonCorrected.find(id);
  return found != context.nonCorrected.end() ? found->second : mapPose;
}

}  // namespace

std::optional<EssentialGraphInput> buildEssentialGraphInput(const Map& map, const EssentialGraphContext& context) {
  EssentialGraphInput input;
  const OrderedKeyFrames ordered = keyFramesBySerial(map);
  input.keyFrames = ordered.ids;
  input.correctedReference = context.correctedReference;
  if (input.keyFrames.size() < 2) {
    return std::nullopt;
  }
  std::map<KeyFrameId, std::uint32_t> indexOf;
  for (std::size_t k = 0; k < input.keyFrames.size(); ++k) {
    const KeyFrameId id = input.keyFrames[k];
    indexOf.emplace(id, static_cast<std::uint32_t>(k));
    input.problem.keyFrames.push_back({.tcw = ordered.frames[k]->tcw, .fixed = id == context.loopKeyFrame});
  }
  const auto mapPose = [&](std::uint32_t index) -> const Sophus::SE3d& {
    return input.problem.keyFrames.at(index).tcw;
  };
  const auto before = [&](std::uint32_t index) {
    return poseBefore(context, input.keyFrames.at(index), mapPose(index));
  };

  std::set<std::pair<std::uint32_t, std::uint32_t>> inserted;  // pairs from the loop connections
  const auto addEdge = [&](std::uint32_t i, std::uint32_t j, const Sophus::SE3d& tiw, const Sophus::SE3d& tjw) {
    input.problem.edges.push_back({.i = i, .j = j, .measured = optim::relativePose(tiw, tjw)});
  };
  const auto pairOf = [](std::uint32_t i, std::uint32_t j) { return std::pair{std::min(i, j), std::max(i, j)}; };

  // 1. The links the fusion created between the two sides of the loop, on the (partly corrected) map poses.
  for (const auto& [id, links] : context.loopConnections) {
    const auto from = indexOf.find(id);
    if (from == indexOf.end()) {
      continue;
    }
    for (const CovisibilityEdge& link : links) {
      const auto to = indexOf.find(link.keyFrame);
      if (to == indexOf.end()) {
        continue;
      }
      const bool loopPair = id == context.current && link.keyFrame == context.loopKeyFrame;
      if (!loopPair && link.weight < kEssentialGraphMinWeight) {
        continue;
      }
      addEdge(from->second, to->second, mapPose(from->second), mapPose(to->second));
      inserted.insert(pairOf(from->second, to->second));
    }
  }
  // The current <-> loop keyframe constraint always exists, even if the fusion left them without shared points.
  if (const auto cur = indexOf.find(context.current), loop = indexOf.find(context.loopKeyFrame);
      cur != indexOf.end() && loop != indexOf.end() && inserted.insert(pairOf(cur->second, loop->second)).second) {
    addEdge(cur->second, loop->second, mapPose(cur->second), mapPose(loop->second));
  }

  // 2. Parents first (the covisibility edges skip tree edges), then the tree, earlier loop edges and covisibility.
  std::vector<std::optional<std::uint32_t>> parent(input.keyFrames.size());
  for (std::size_t k = 0; k < input.keyFrames.size(); ++k) {
    const auto found = parentOf(map, context, input.keyFrames[k], *ordered.frames[k]);
    if (found) {
      parent[k] = indexOf.at(*found);
    }
  }
  std::set<std::pair<std::uint32_t, std::uint32_t>> loopPairs;
  for (const auto& [a, b] : context.loopEdges) {
    const auto ia = indexOf.find(a);
    const auto ib = indexOf.find(b);
    if (ia != indexOf.end() && ib != indexOf.end()) {
      loopPairs.insert(pairOf(ia->second, ib->second));
    }
  }
  for (std::uint32_t i = 0; i < input.keyFrames.size(); ++i) {
    const KeyFrame* keyFrame = ordered.frames[i];
    if (parent[i]) {
      addEdge(i, *parent[i], before(i), before(*parent[i]));
    }
    for (const CovisibilityEdge& edge : keyFrame->covisibility) {
      if (edge.weight < kEssentialGraphMinWeight) {
        break;  // sorted by weight, strongest first
      }
      const auto found = indexOf.find(edge.keyFrame);
      if (found == indexOf.end() || edge.serial >= keyFrame->serial) {
        continue;  // each pair from its newer end
      }
      const std::uint32_t j = found->second;
      const bool isParent = parent[i] == j;
      const bool isChild = parent[j] == i;
      if (isParent || isChild || loopPairs.contains(pairOf(i, j)) || inserted.contains(pairOf(i, j))) {
        continue;
      }
      addEdge(i, j, before(i), before(j));
    }
  }
  for (const auto& pair : loopPairs) {  // earlier loop edges, measured before the correction
    addEdge(pair.second, pair.first, before(pair.second), before(pair.first));
  }
  if (input.problem.edges.empty()) {
    return std::nullopt;
  }
  return input;
}

int applyEssentialGraph(Map& map, const EssentialGraphInput& input, const optim::EssentialGraphResult& result) {
  if (result.stopped || result.poses.size() != input.keyFrames.size()) {
    return 0;
  }
  std::map<KeyFrameId, std::uint32_t> indexOf;
  for (std::size_t k = 0; k < input.keyFrames.size(); ++k) {
    indexOf.emplace(input.keyFrames[k], static_cast<std::uint32_t>(k));
    map.setKeyFramePose(input.keyFrames[k], result.poses[k]);
  }
  std::vector<MapPointId> points;
  map.mapPoints().forEach([&points](MapPointId id, const MapPoint& /*point*/) { points.push_back(id); });
  int moved = 0;
  for (const MapPointId id : points) {
    const MapPoint* point = map.mapPoint(id);
    if (point == nullptr) {
      continue;
    }
    const auto corrected = input.correctedReference.find(id);
    const KeyFrameId reference =
        corrected != input.correctedReference.end() ? corrected->second : point->referenceKeyFrame;
    const auto found = indexOf.find(reference);
    if (found == indexOf.end()) {
      continue;  // created after the problem was built
    }
    // Into the camera of the reference keyframe with its old pose, back to the world with its optimized pose.
    const Sophus::SE3d& oldPose = input.problem.keyFrames.at(found->second).tcw;
    const Sophus::SE3d& newPose = result.poses.at(found->second);
    if (map.setMapPointPosition(id, newPose.inverse() * (oldPose * point->positionW))) {
      ++moved;
    }
  }
  for (const MapPointId id : points) {
    map.updateMapPoint(id);
  }
  return moved;
}

std::optional<LocalBaInput> buildGlobalBaInput(const Map& map) {
  LocalBaInput input;
  const OrderedKeyFrames ordered = keyFramesBySerial(map);
  input.keyFrames = ordered.ids;
  if (input.keyFrames.empty()) {
    return std::nullopt;
  }
  const KeyFrame& first = *ordered.frames.front();
  input.camera = {.fx = first.camera.fx,
                  .fy = first.camera.fy,
                  .cx = first.camera.cx,
                  .cy = first.camera.cy,
                  .bf = first.camera.bf};
  std::map<MapPointId, std::uint32_t> pointIndex;
  for (const KeyFrame* keyFrame : ordered.frames) {
    input.problem.keyFrames.push_back({.tcw = keyFrame->tcw, .fixed = false});
  }
  for (std::size_t k = 0; k < input.keyFrames.size(); ++k) {
    const KeyFrame& keyFrame = *ordered.frames[k];
    for (std::size_t kp = 0; kp < keyFrame.points.size(); ++kp) {
      const MapPoint* point = map.mapPoint(keyFrame.points[kp]);
      if (point == nullptr || kp >= keyFrame.uRight.size()) {
        continue;
      }
      auto [slot, isNew] = pointIndex.try_emplace(keyFrame.points[kp], static_cast<std::uint32_t>(input.points.size()));
      if (isNew) {
        input.points.push_back(keyFrame.points[kp]);
        input.problem.points.push_back(point->positionW);
      }
      const cv::KeyPoint& keypoint = keyFrame.keypoints.at(kp);
      optim::BaObservation obs;
      obs.keyFrame = static_cast<std::uint32_t>(k);
      obs.point = slot->second;
      obs.uv = {static_cast<double>(keypoint.pt.x), static_cast<double>(keypoint.pt.y)};
      obs.uRight = static_cast<double>(keyFrame.uRight.at(kp));
      obs.invSigma2 = inverseSigma2(keyFrame, keypoint.octave);
      input.problem.observations.push_back(obs);
    }
  }
  if (input.points.empty()) {
    return std::nullopt;
  }
  return input;
}

int applyGlobalBa(Map& map, const LocalBaInput& input, const optim::LocalBaResult& result) {
  if (result.stopped || result.poses.size() != input.keyFrames.size() || result.points.size() != input.points.size()) {
    return 0;
  }
  for (std::size_t k = 1; k < input.keyFrames.size(); ++k) {  // keyframe 0 is the fixed gauge
    map.setKeyFramePose(input.keyFrames[k], result.poses[k]);
  }
  int updated = 0;
  for (std::size_t p = 0; p < input.points.size(); ++p) {
    if (map.setMapPointPosition(input.points[p], result.points[p])) {
      ++updated;
    }
  }
  for (const MapPointId id : input.points) {
    map.updateMapPoint(id);
  }
  return updated;
}

}  // namespace orb::loop

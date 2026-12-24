#include "loop/loop_adapters.hpp"

#include "map/keyframe.hpp"
#include "map/map.hpp"
#include "map/map_point.hpp"
#include "mapping/local_ba_adapter.hpp"
#include "optim/essential_graph.hpp"
#include "optim/local_ba.hpp"

#include <opencv2/core/types.hpp>
#include <sophus/se3.hpp>

#include <Eigen/Core>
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
  map.keyFrames().forEach([&ordered](KeyFrameId keyFrameId, const KeyFrame& keyFrame) {
    ordered.emplace_back(keyFrame.serial, std::pair{keyFrameId, &keyFrame});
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

/// Parent in the spanning tree (`KeyFrame::parent`), else the strongest covisible keyframe that is older.
std::optional<KeyFrameId> parentOf(const Map& map, const KeyFrame& keyFrame) {
  if (map.keyFrame(keyFrame.parent) != nullptr) {
    return keyFrame.parent;
  }
  for (const CovisibilityEdge& edge : keyFrame.covisibility) {  // strongest first
    if (edge.serial < keyFrame.serial && map.keyFrame(edge.keyFrame) != nullptr) {
      return edge.keyFrame;
    }
  }
  return std::nullopt;
}

Sophus::SE3d poseBefore(const EssentialGraphContext& context, KeyFrameId keyFrameId, const Sophus::SE3d& mapPose) {
  const auto found = context.nonCorrected.find(keyFrameId);
  return found != context.nonCorrected.end() ? found->second : mapPose;
}

using IndexPair = std::pair<std::uint32_t, std::uint32_t>;
using IndexOf = std::map<KeyFrameId, std::uint32_t>;

IndexPair pairOf(std::uint32_t first, std::uint32_t second) {
  return {std::min(first, second), std::max(first, second)};
}

/// Lookup tables of the essential graph build: the edges already added and the spanning tree, by keyframe index.
struct GraphIndex final {
  IndexOf indexOf;
  std::set<IndexPair> inserted;  // pairs from the loop connections
  std::set<IndexPair> loopPairs;
  std::vector<std::optional<std::uint32_t>> parent;
};

const Sophus::SE3d& mapPoseAt(const EssentialGraphInput& input, std::uint32_t index) {
  return input.problem.keyFrames.at(index).tcw;
}

Sophus::SE3d poseBeforeAt(const EssentialGraphContext& context, const EssentialGraphInput& input, std::uint32_t index) {
  return poseBefore(context, input.keyFrames.at(index), mapPoseAt(input, index));
}

void addEdge(optim::EssentialGraphProblem& problem, std::uint32_t fromIndex, std::uint32_t toIndex,
             const Sophus::SE3d& fromPose, const Sophus::SE3d& toPose) {
  problem.edges.push_back({.i = fromIndex, .j = toIndex, .measured = optim::relativePose(fromPose, toPose)});
}

/// The links the fusion created between the two sides of the loop, on the (partly corrected) map poses, plus the
/// current <-> loop keyframe constraint, which always exists even if the fusion left them without shared points.
/// Fills `graph.inserted`.
void addLoopConnectionEdges(const EssentialGraphContext& context, GraphIndex& graph, EssentialGraphInput& input) {
  for (const auto& [keyFrameId, links] : context.loopConnections) {
    const auto from = graph.indexOf.find(keyFrameId);
    if (from == graph.indexOf.end()) {
      continue;
    }
    for (const CovisibilityEdge& link : links) {
      const auto target = graph.indexOf.find(link.keyFrame);
      if (target == graph.indexOf.end()) {
        continue;
      }
      const bool loopPair = keyFrameId == context.current && link.keyFrame == context.loopKeyFrame;
      if (!loopPair && link.weight < kEssentialGraphMinWeight) {
        continue;
      }
      addEdge(input.problem, from->second, target->second, mapPoseAt(input, from->second),
              mapPoseAt(input, target->second));
      graph.inserted.insert(pairOf(from->second, target->second));
    }
  }
  if (const auto cur = graph.indexOf.find(context.current), loop = graph.indexOf.find(context.loopKeyFrame);
      cur != graph.indexOf.end() && loop != graph.indexOf.end() &&
      graph.inserted.insert(pairOf(cur->second, loop->second)).second) {
    addEdge(input.problem, cur->second, loop->second, mapPoseAt(input, cur->second), mapPoseAt(input, loop->second));
  }
}

std::vector<std::optional<std::uint32_t>> parentIndices(const Map& map, const OrderedKeyFrames& ordered,
                                                        const IndexOf& indexOf) {
  std::vector<std::optional<std::uint32_t>> parent(ordered.frames.size());
  for (std::size_t k = 0; k < ordered.frames.size(); ++k) {
    const auto found = parentOf(map, *ordered.frames.at(k));
    if (found) {
      parent.at(k) = indexOf.at(*found);
    }
  }
  return parent;
}

std::set<IndexPair> earlierLoopPairs(const EssentialGraphContext& context, const IndexOf& indexOf) {
  std::set<IndexPair> loopPairs;
  for (const auto& [firstId, secondId] : context.loopEdges) {
    const auto firstIt = indexOf.find(firstId);
    const auto secondIt = indexOf.find(secondId);
    if (firstIt != indexOf.end() && secondIt != indexOf.end()) {
      loopPairs.insert(pairOf(firstIt->second, secondIt->second));
    }
  }
  return loopPairs;
}

/// Covisibility edges of one keyframe towards older keyframes that are neither tree nor loop edges.
void addCovisibilityEdges(const KeyFrame& keyFrame, std::uint32_t newerIndex, const EssentialGraphContext& context,
                          const GraphIndex& graph, EssentialGraphInput& input) {
  for (const CovisibilityEdge& edge : keyFrame.covisibility) {
    if (edge.weight < kEssentialGraphMinWeight) {
      break;  // sorted by weight, strongest first
    }
    const auto found = graph.indexOf.find(edge.keyFrame);
    if (found == graph.indexOf.end() || edge.serial >= keyFrame.serial) {
      continue;  // each pair from its newer end
    }
    const std::uint32_t olderIndex = found->second;
    const bool isParent = graph.parent.at(newerIndex) == olderIndex;
    const bool isChild = graph.parent.at(olderIndex) == newerIndex;
    if (isParent || isChild || graph.loopPairs.contains(pairOf(newerIndex, olderIndex)) ||
        graph.inserted.contains(pairOf(newerIndex, olderIndex))) {
      continue;
    }
    addEdge(input.problem, newerIndex, olderIndex, poseBeforeAt(context, input, newerIndex),
            poseBeforeAt(context, input, olderIndex));
  }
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
  GraphIndex graph;
  for (std::size_t k = 0; k < input.keyFrames.size(); ++k) {
    const KeyFrameId keyFrameId = input.keyFrames.at(k);
    graph.indexOf.emplace(keyFrameId, static_cast<std::uint32_t>(k));
    input.problem.keyFrames.push_back({.tcw = ordered.frames.at(k)->tcw, .fixed = keyFrameId == context.loopKeyFrame});
  }

  // 1. The new links between the two sides of the loop.
  addLoopConnectionEdges(context, graph, input);

  // 2. Parents first (the covisibility edges skip tree edges), then the tree, earlier loop edges and covisibility.
  graph.parent = parentIndices(map, ordered, graph.indexOf);
  graph.loopPairs = earlierLoopPairs(context, graph.indexOf);
  for (std::uint32_t index = 0; index < input.keyFrames.size(); ++index) {
    const std::optional<std::uint32_t> parentIndex = graph.parent.at(index);
    if (parentIndex.has_value()) {
      addEdge(input.problem, index, *parentIndex, poseBeforeAt(context, input, index),
              poseBeforeAt(context, input, *parentIndex));
    }
    addCovisibilityEdges(*ordered.frames.at(index), index, context, graph, input);
  }
  for (const auto& pair : graph.loopPairs) {  // earlier loop edges, measured before the correction
    addEdge(input.problem, pair.second, pair.first, poseBeforeAt(context, input, pair.second),
            poseBeforeAt(context, input, pair.first));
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
    indexOf.emplace(input.keyFrames.at(k), static_cast<std::uint32_t>(k));
    map.setKeyFramePose(input.keyFrames.at(k), result.poses.at(k));
  }
  std::vector<MapPointId> points;
  map.mapPoints().forEach([&points](MapPointId pointId, const MapPoint& /*point*/) { points.push_back(pointId); });
  int moved = 0;
  for (const MapPointId pointId : points) {
    const MapPoint* point = map.mapPoint(pointId);
    if (point == nullptr) {
      continue;
    }
    const auto corrected = input.correctedReference.find(pointId);
    const KeyFrameId reference =
        corrected != input.correctedReference.end() ? corrected->second : point->referenceKeyFrame;
    const auto found = indexOf.find(reference);
    if (found == indexOf.end()) {
      continue;  // created after the problem was built
    }
    // Into the camera of the reference keyframe with its old pose, back to the world with its optimized pose.
    const Sophus::SE3d& oldPose = input.problem.keyFrames.at(found->second).tcw;
    const Sophus::SE3d& newPose = result.poses.at(found->second);
    if (map.setMapPointPosition(pointId, newPose.inverse() * (oldPose * point->positionW))) {
      ++moved;
    }
  }
  for (const MapPointId pointId : points) {
    map.updateMapPoint(pointId);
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
    const KeyFrame& keyFrame = *ordered.frames.at(k);
    for (std::size_t kp = 0; kp < keyFrame.points.size(); ++kp) {
      const MapPointId pointId = keyFrame.points.at(kp);
      const MapPoint* point = map.mapPoint(pointId);
      if (point == nullptr || kp >= keyFrame.uRight.size()) {
        continue;
      }
      auto [slot, isNew] = pointIndex.try_emplace(pointId, static_cast<std::uint32_t>(input.points.size()));
      if (isNew) {
        input.points.push_back(pointId);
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
    map.setKeyFramePose(input.keyFrames.at(k), result.poses.at(k));
  }
  int updated = 0;
  for (std::size_t slot = 0; slot < input.points.size(); ++slot) {
    if (map.setMapPointPosition(input.points.at(slot), result.points.at(slot))) {
      ++updated;
    }
  }
  for (const MapPointId pointId : input.points) {
    map.updateMapPoint(pointId);
  }
  return updated;
}
namespace {

struct PoseChange final {
  Sophus::SE3d before;
  Sophus::SE3d after;
  bool fromProblem = false;
};
using PoseChanges = std::map<KeyFrameId, PoseChange>;

/// Pose of one keyframe before and after the BA. `changes` already holds its parent (parents are visited first).
PoseChange poseChangeOf(const KeyFrame& keyFrame, KeyFrameId keyFrameId,
                        const std::map<KeyFrameId, std::size_t>& indexOf, const optim::LocalBaResult& result,
                        const PoseChanges& changes) {
  PoseChange change{.before = keyFrame.tcw, .after = keyFrame.tcw, .fromProblem = false};
  if (const auto found = indexOf.find(keyFrameId); found != indexOf.end()) {
    change.fromProblem = true;
    if (found->second > 0) {  // keyframe 0 is the fixed gauge
      change.after = result.poses.at(found->second);
    }
  } else if (const auto parent = changes.find(keyFrame.parent); parent != changes.end()) {
    // Created while the BA ran: keep the pose relative to the parent (`Tchild,parent` of the map now).
    change.after = (keyFrame.tcw * parent->second.before.inverse()) * parent->second.after;
  }
  return change;
}

/// Compute (no change yet): the pose of every keyframe before and after, walking the spanning tree from the root so
/// that a parent is always known before its children.
PoseChanges collectPoseChanges(const Map& map, const LocalBaInput& input, const optim::LocalBaResult& result) {
  std::map<KeyFrameId, std::size_t> indexOf;
  for (std::size_t k = 0; k < input.keyFrames.size(); ++k) {
    indexOf.emplace(input.keyFrames.at(k), k);
  }
  PoseChanges changes;
  std::vector<KeyFrameId> queue;
  if (const KeyFrameId root = map.spanningTreeRoot(); map.keyFrame(root) != nullptr) {
    queue.push_back(root);
  }
  for (std::size_t head = 0; head < queue.size(); ++head) {
    const KeyFrameId keyFrameId = queue.at(head);
    const KeyFrame* keyFrame = map.keyFrame(keyFrameId);
    if (keyFrame == nullptr) {
      continue;
    }
    changes.emplace(keyFrameId, poseChangeOf(*keyFrame, keyFrameId, indexOf, result, changes));
    for (const KeyFrameId child : keyFrame->children) {
      queue.push_back(child);
    }
  }
  return changes;
}

void applyKeyFramePoses(Map& map, const LocalBaInput& input, const PoseChanges& changes, GlobalBaMergeStats& stats) {
  for (const auto& [keyFrameId, change] : changes) {
    if (map.setKeyFramePose(keyFrameId, change.after)) {
      if (change.fromProblem) {
        ++stats.keyFramesUpdated;
      } else {
        ++stats.keyFramesPropagated;
      }
    }
  }
  for (const KeyFrameId keyFrameId : input.keyFrames) {
    if (map.keyFrame(keyFrameId) == nullptr) {
      ++stats.keyFramesStale;
    }
  }
}

/// Points of the problem get their optimized position. Returns the IDs that moved.
std::vector<MapPointId> applyProblemPoints(Map& map, const LocalBaInput& input, const optim::LocalBaResult& result,
                                           GlobalBaMergeStats& stats) {
  std::vector<MapPointId> changed;
  changed.reserve(input.points.size());
  for (std::size_t slot = 0; slot < input.points.size(); ++slot) {
    if (map.setMapPointPosition(input.points.at(slot), result.points.at(slot))) {
      ++stats.pointsUpdated;
      changed.push_back(input.points.at(slot));
    } else {
      ++stats.pointsStale;
    }
  }
  return changed;
}

/// Points created after the problem was built move with their reference keyframe. Appends the IDs that moved.
void propagatePoints(Map& map, const LocalBaInput& input, const PoseChanges& changes, GlobalBaMergeStats& stats,
                     std::vector<MapPointId>& changed) {
  const std::set<MapPointId> inProblem(input.points.begin(), input.points.end());
  std::vector<MapPointId> others;
  map.mapPoints().forEach([&](MapPointId pointId, const MapPoint& /*point*/) {
    if (!inProblem.contains(pointId)) {
      others.push_back(pointId);
    }
  });
  for (const MapPointId pointId : others) {
    const MapPoint* point = map.mapPoint(pointId);
    if (point == nullptr) {
      continue;
    }
    const auto found = changes.find(point->referenceKeyFrame);
    if (found == changes.end()) {
      continue;  // its reference keyframe is gone or unreachable: no pose to follow
    }
    // Into the camera of the reference keyframe with its old pose, back to the world with its corrected pose.
    const Eigen::Vector3d moved = found->second.after.inverse() * (found->second.before * point->positionW);
    if (map.setMapPointPosition(pointId, moved)) {
      ++stats.pointsPropagated;
      changed.push_back(pointId);
    }
  }
}

}  // namespace

GlobalBaMergeStats mergeGlobalBa(Map& map, const LocalBaInput& input, const optim::LocalBaResult& result) {
  GlobalBaMergeStats stats;
  if (result.stopped || result.poses.size() != input.keyFrames.size() || result.points.size() != input.points.size()) {
    return stats;
  }
  stats.applied = true;
  const PoseChanges changes = collectPoseChanges(map, input, result);  // 1. compute
  applyKeyFramePoses(map, input, changes, stats);                      // 2. apply: poses, then the points
  std::vector<MapPointId> changed = applyProblemPoints(map, input, result, stats);
  propagatePoints(map, input, changes, stats, changed);
  for (const MapPointId pointId : changed) {
    map.updateMapPoint(pointId);
  }
  return stats;
}

}  // namespace orb::loop

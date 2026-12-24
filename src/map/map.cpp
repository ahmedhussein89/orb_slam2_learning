#include "map/map.hpp"

#include "features/brief_pattern.hpp"
#include "map/keyframe.hpp"
#include "map/map_point.hpp"

#include <sophus/se3.hpp>

#include <Eigen/Core>
#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <expected>
#include <format>
#include <limits>
#include <map>
#include <optional>
#include <span>
#include <string>
#include <utility>
#include <vector>

namespace orb {

// The indices come from loops bounded by the container sizes or from slot IDs that were just checked live.
// NOLINTBEGIN(cppcoreguidelines-pro-bounds-avoid-unchecked-container-access)

std::vector<KeyFrameId> Map::bestCovisibleKeyFrames(KeyFrameId handle, std::size_t count) const {
  std::vector<KeyFrameId> out;
  const KeyFrame* keyFrame = keyFrameArena.get(handle);
  if (keyFrame == nullptr) {
    return out;
  }
  for (const CovisibilityEdge& edge : keyFrame->covisibility) {
    if (out.size() >= count) {
      break;
    }
    if (keyFrameArena.contains(edge.keyFrame)) {
      out.push_back(edge.keyFrame);
    }
  }
  return out;
}

MapExtract Map::extract(std::span<const KeyFrameId> keyFrames) const {
  MapExtract out;
  std::vector<KeyFrameId> ids;
  for (const KeyFrameId handle : keyFrames) {
    if (keyFrameArena.contains(handle)) {
      ids.push_back(handle);
    }
  }
  std::ranges::sort(ids);  // slot order, like the map itself
  ids.erase(std::ranges::unique(ids).begin(), ids.end());

  // Pass 1: copy the objects (their links still hold original IDs) and note the new IDs.
  std::map<KeyFrameId, KeyFrameId> keyFrameCopies;
  std::map<MapPointId, MapPointId> pointCopies;
  for (const KeyFrameId handle : ids) {
    const KeyFrame* original = keyFrameArena.get(handle);
    if (original == nullptr) {
      continue;  // cannot happen: `ids` only holds live keyframes
    }
    KeyFrame copy = *original;
    copy.bow = {};
    copy.bowFeatures = {};
    const KeyFrameId copied = out.map.keyFrameArena.insert(std::move(copy));
    keyFrameCopies.emplace(handle, copied);
    out.keyFrameOrigins.push_back(handle);
    for (const MapPointId pointId : original->points) {
      if (const MapPoint* point = mapPointArena.get(pointId); point != nullptr && !pointCopies.contains(pointId)) {
        pointCopies.emplace(pointId, out.map.mapPointArena.insert(*point));
        out.pointOrigins.push_back(pointId);
      }
    }
  }

  // Pass 2: point the links into the copy; links to anything that was not copied are dropped.
  const auto copyOfKeyFrame = [&](KeyFrameId handle) {
    const auto found = keyFrameCopies.find(handle);
    return found != keyFrameCopies.end() ? found->second : KeyFrameId{};
  };
  for (const auto& [handle, copied] : keyFrameCopies) {
    KeyFrame* copiedFrame = out.map.keyFrameArena.get(copied);
    if (copiedFrame == nullptr) {
      continue;
    }
    KeyFrame& keyFrame = *copiedFrame;
    for (MapPointId& pointId : keyFrame.points) {
      const auto found = pointCopies.find(pointId);
      pointId = found != pointCopies.end() ? found->second : MapPointId{};
    }
    for (CovisibilityEdge& edge : keyFrame.covisibility) {
      edge.keyFrame = copyOfKeyFrame(edge.keyFrame);
    }
    std::erase_if(keyFrame.covisibility, [](const CovisibilityEdge& edge) { return !edge.keyFrame.valid(); });
    keyFrame.parent = copyOfKeyFrame(keyFrame.parent);
    for (KeyFrameId& child : keyFrame.children) {
      child = copyOfKeyFrame(child);
    }
    std::erase_if(keyFrame.children, [](KeyFrameId child) { return !child.valid(); });
  }
  for (const auto& [original, copied] : pointCopies) {
    MapPoint* copiedPoint = out.map.mapPointArena.get(copied);
    if (copiedPoint == nullptr) {
      continue;
    }
    MapPoint& point = *copiedPoint;
    for (MapObservation& obs : point.observations) {
      obs.keyFrame = copyOfKeyFrame(obs.keyFrame);
    }
    std::erase_if(point.observations, [](const MapObservation& obs) { return !obs.keyFrame.valid(); });
    point.referenceKeyFrame = copyOfKeyFrame(point.referenceKeyFrame);
  }
  out.map.treeRoot = copyOfKeyFrame(treeRoot);
  out.map.nextSerial = nextSerial;
  return out;
}

KeyFrameId MapExtract::original(KeyFrameId copied) const {
  return copied.valid() && copied.index < keyFrameOrigins.size() ? keyFrameOrigins.at(copied.index) : KeyFrameId{};
}

MapPointId MapExtract::original(MapPointId copied) const {
  return copied.valid() && copied.index < pointOrigins.size() ? pointOrigins.at(copied.index) : MapPointId{};
}

KeyFrameId MapExtract::copyOf(KeyFrameId original) const {
  const auto found = std::ranges::find(keyFrameOrigins, original);
  if (!original.valid() || found == keyFrameOrigins.end()) {
    return {};
  }
  // The copy was filled without erasing: slot index = position, generation 0.
  return {.index = static_cast<std::uint32_t>(found - keyFrameOrigins.begin()), .generation = 0};
}

MapPointId MapExtract::copyOf(MapPointId original) const {
  const auto found = std::ranges::find(pointOrigins, original);
  if (!original.valid() || found == pointOrigins.end()) {
    return {};
  }
  return {.index = static_cast<std::uint32_t>(found - pointOrigins.begin()), .generation = 0};
}

int Map::weightedObservations(MapPointId point, int stereoWeight) const {
  const MapPoint* target = mapPointArena.get(point);
  if (target == nullptr) {
    return 0;
  }
  int total = 0;
  for (const MapObservation& obs : target->observations) {
    const KeyFrame* observer = keyFrameArena.get(obs.keyFrame);
    const bool stereo =
        observer != nullptr && obs.keypoint < observer->uRight.size() && observer->uRight[obs.keypoint] >= 0.0F;
    total += stereo ? stereoWeight : 1;
  }
  return total;
}

KeyFrameId Map::addKeyFrame(KeyFrame keyFrame) {
  keyFrame.serial = nextSerial++;
  keyFrame.points.assign(keyFrame.keypoints.size(), MapPointId{});
  keyFrame.covisibility.clear();
  keyFrame.parent = {};
  keyFrame.children.clear();
  ++mapRevision;
  const bool first = !keyFrameArena.contains(treeRoot);
  const KeyFrameId handle = keyFrameArena.insert(std::move(keyFrame));
  if (first) {
    treeRoot = handle;
  }
  return handle;
}

MapPointId Map::addMapPoint(const Eigen::Vector3d& positionW, KeyFrameId keyFrame, std::uint32_t keypoint) {
  KeyFrame* observer = mutableKeyFrame(keyFrame);
  if (observer == nullptr || keypoint >= observer->points.size() || observer->points[keypoint].valid()) {
    return {};
  }

  MapPoint point;
  point.serial = nextSerial++;
  point.positionW = positionW;
  point.observations.push_back({.keyFrame = keyFrame, .keypoint = keypoint});
  point.referenceKeyFrame = keyFrame;
  const MapPointId handle = mapPointArena.insert(std::move(point));
  observer->points[keypoint] = handle;
  updateMapPoint(handle);  // also bumps the revision
  return handle;
}

bool Map::addObservation(MapPointId point, KeyFrameId keyFrame, std::uint32_t keypoint) {
  MapPoint* target = mutableMapPoint(point);
  KeyFrame* observer = mutableKeyFrame(keyFrame);
  if (target == nullptr || observer == nullptr) {
    return false;
  }
  if (keypoint >= observer->points.size() || observer->points[keypoint].valid()) {
    return false;
  }
  if (std::ranges::any_of(target->observations, [&](const MapObservation& obs) { return obs.keyFrame == keyFrame; })) {
    return false;
  }
  target->observations.push_back({.keyFrame = keyFrame, .keypoint = keypoint});
  observer->points[keypoint] = point;
  ++mapRevision;
  return true;
}

bool Map::eraseObservation(MapPointId point, KeyFrameId keyFrame) {
  MapPoint* target = mutableMapPoint(point);
  if (target == nullptr) {
    return false;
  }
  const auto found =
      std::ranges::find_if(target->observations, [&](const MapObservation& obs) { return obs.keyFrame == keyFrame; });
  if (found == target->observations.end()) {
    return false;
  }

  if (KeyFrame* observer = mutableKeyFrame(keyFrame);
      observer != nullptr && found->keypoint < observer->points.size() && observer->points[found->keypoint] == point) {
    observer->points[found->keypoint] = MapPointId{};
  }
  target->observations.erase(found);
  ++mapRevision;

  if (target->observations.empty()) {
    mapPointArena.erase(point);
    return true;
  }
  if (target->referenceKeyFrame == keyFrame) {
    // The oldest remaining observer (smallest serial) takes over.
    const auto oldest = std::ranges::min_element(target->observations, {}, [this](const MapObservation& obs) {
      const KeyFrame* observer = keyFrameArena.get(obs.keyFrame);
      return observer != nullptr ? observer->serial : std::uint64_t{0};
    });
    target->referenceKeyFrame = oldest->keyFrame;
  }
  updateMapPoint(point);
  return true;
}

bool Map::eraseMapPoint(MapPointId point) {
  const MapPoint* target = mapPointArena.get(point);
  if (target == nullptr) {
    return false;
  }
  for (const MapObservation& obs : target->observations) {
    KeyFrame* observer = mutableKeyFrame(obs.keyFrame);
    if (observer != nullptr && obs.keypoint < observer->points.size() && observer->points[obs.keypoint] == point) {
      observer->points[obs.keypoint] = MapPointId{};
    }
  }
  mapPointArena.erase(point);
  ++mapRevision;
  return true;
}

bool Map::updateMapPoint(MapPointId point) {
  MapPoint* target = mutableMapPoint(point);
  if (target == nullptr) {
    return false;
  }

  std::vector<const std::uint8_t*> descriptors;
  std::vector<Eigen::Vector3d> centers;
  descriptors.reserve(target->observations.size());
  centers.reserve(target->observations.size());
  for (const MapObservation& obs : target->observations) {
    const KeyFrame* observer = keyFrameArena.get(obs.keyFrame);
    if (observer == nullptr) {
      continue;
    }
    centers.push_back(observer->cameraCenter());
    if (std::cmp_less(obs.keypoint, observer->descriptors.rows)) {
      descriptors.push_back(observer->descriptors.ptr<std::uint8_t>(static_cast<int>(obs.keypoint)));
    }
  }
  if (!descriptors.empty()) {
    const std::uint8_t* best = descriptors[representativeDescriptorIndex(descriptors)];
    std::copy_n(best, kDescriptorBytes, target->descriptor.begin());
  }
  target->normal = meanViewingDirection(target->positionW, centers);

  const KeyFrame* reference = keyFrameArena.get(target->referenceKeyFrame);
  const auto refObs = std::ranges::find_if(
      target->observations, [&](const MapObservation& obs) { return obs.keyFrame == target->referenceKeyFrame; });
  if (reference != nullptr && refObs != target->observations.end() && refObs->keypoint < reference->keypoints.size()) {
    const double distance = (target->positionW - reference->cameraCenter()).norm();
    const DistanceRange range =
        scaleInvariantDistances(distance, reference->keypoints[refObs->keypoint].octave, reference->scaleFactors);
    target->minDistance = range.minDistance;
    target->maxDistance = range.maxDistance;
  }
  ++mapRevision;
  return true;
}

bool Map::setKeyFramePose(KeyFrameId handle, const Sophus::SE3d& tcw) {
  KeyFrame* target = mutableKeyFrame(handle);
  if (target == nullptr) {
    return false;
  }
  target->tcw = tcw;
  ++mapRevision;
  return true;
}

bool Map::setMapPointPosition(MapPointId point, const Eigen::Vector3d& positionW) {
  MapPoint* target = mutableMapPoint(point);
  if (target == nullptr) {
    return false;
  }
  target->positionW = positionW;
  ++mapRevision;
  return true;
}

bool Map::addPointSearchCounts(MapPointId point, int visible, int found) {
  MapPoint* target = mutableMapPoint(point);
  if (target == nullptr) {
    return false;
  }
  target->visible += visible;
  target->found += found;
  ++mapRevision;
  return true;
}

bool Map::setKeyFrameBow(KeyFrameId handle, BowVector bow, FeatureVector features) {
  KeyFrame* keyFrame = mutableKeyFrame(handle);
  if (keyFrame == nullptr) {
    return false;
  }
  keyFrame->bow = std::move(bow);
  keyFrame->bowFeatures = std::move(features);
  keyFrameIndex.add(handle, keyFrame->bow);
  return true;
}

bool Map::eraseKeyFrame(KeyFrameId handle) {
  const KeyFrame* target = mutableKeyFrame(handle);
  if (target == nullptr) {
    return false;
  }
  // Copies: the loops below edit the keyframe's own vectors.
  const std::vector<MapPointId> points = target->points;
  for (const MapPointId pointId : points) {
    if (pointId.valid()) {
      eraseObservation(pointId, handle);
    }
  }
  std::vector<KeyFrameId> neighbors;
  neighbors.reserve(target->covisibility.size());
  for (const CovisibilityEdge& edge : target->covisibility) {
    neighbors.push_back(edge.keyFrame);
    if (KeyFrame* neighbor = mutableKeyFrame(edge.keyFrame); neighbor != nullptr) {
      std::erase_if(neighbor->covisibility,
                    [&](const CovisibilityEdge& edgeRef) { return edgeRef.keyFrame == handle; });
    }
  }
  if (!neighbors.empty()) {  // the covisibility edges are sorted: the first is the strongest
    if (const KeyFrame* parent = keyFrameArena.get(neighbors.front()); parent != nullptr) {
      erasedKeyFrames[handle] = {.parent = neighbors.front(), .tcp = target->tcw * parent->tcw.inverse()};
    }
  }
  detachFromTree(handle);
  keyFrameArena.erase(handle);
  keyFrameIndex.erase(handle);
  ++mapRevision;
  for (const KeyFrameId neighbor : neighbors) {
    updateCovisibility(neighbor);
  }
  return true;
}

void Map::attachToTree(KeyFrameId child, KeyFrameId parent) {
  if (KeyFrame* childFrame = mutableKeyFrame(child); childFrame != nullptr) {
    childFrame->parent = parent;
  }
  if (KeyFrame* parentFrame = mutableKeyFrame(parent); parentFrame != nullptr) {
    parentFrame->children.push_back(child);
  }
}

KeyFrameId Map::promoteOldestOrphan(std::vector<KeyFrameId>& orphans) {
  if (orphans.empty()) {
    return {};
  }
  const auto oldest = std::ranges::min_element(orphans, {}, [this](KeyFrameId child) {
    const KeyFrame* frame = keyFrameArena.get(child);
    return frame != nullptr ? frame->serial : std::numeric_limits<std::uint64_t>::max();
  });
  const KeyFrameId root = *oldest;
  if (KeyFrame* rootFrame = mutableKeyFrame(root); rootFrame != nullptr) {
    rootFrame->parent = {};
  }
  orphans.erase(oldest);
  return root;
}

Map::OrphanLink Map::strongestOrphanLink(std::span<const KeyFrameId> orphans,
                                         std::span<const KeyFrameId> candidates) const {
  OrphanLink best;
  for (std::size_t i = 0; i < orphans.size(); ++i) {
    const KeyFrame* orphan = keyFrameArena.get(orphans[i]);
    if (orphan == nullptr) {
      continue;
    }
    for (const CovisibilityEdge& edge : orphan->covisibility) {
      if (edge.weight > best.weight && std::ranges::contains(candidates, edge.keyFrame)) {
        best = {.weight = edge.weight, .orphan = i, .parent = edge.keyFrame};
      }
    }
  }
  return best;
}

void Map::detachFromTree(KeyFrameId handle) {
  KeyFrame* target = mutableKeyFrame(handle);
  if (target == nullptr) {
    return;
  }
  std::vector<KeyFrameId> orphans = std::move(target->children);
  target->children.clear();
  std::erase_if(orphans, [this](KeyFrameId child) { return !keyFrameArena.contains(child); });  // stale or invalid
  KeyFrameId fallback = target->parent;  // takes the children that no candidate covers
  if (KeyFrame* oldParent = mutableKeyFrame(fallback); oldParent != nullptr) {
    std::erase(oldParent->children, handle);
  } else {
    fallback = {};  // no (live) parent: the children that no candidate covers stay without one
  }
  if (handle == treeRoot) {
    treeRoot = promoteOldestOrphan(orphans);  // the oldest child becomes the new root
    if (treeRoot.valid()) {
      fallback = treeRoot;
    }
  }
  // Greedy: the (orphan, candidate) pair with the most shared points goes first; the orphan then is a candidate too.
  std::vector<KeyFrameId> candidates;
  if (fallback.valid()) {
    candidates.push_back(fallback);
  }
  while (!orphans.empty()) {
    const OrphanLink best = strongestOrphanLink(orphans, candidates);
    const int bestWeight = best.weight;
    const std::size_t bestOrphan = best.orphan;
    const KeyFrameId bestParent = best.parent;
    if (bestWeight == 0) {
      break;
    }
    attachToTree(orphans[bestOrphan], bestParent);
    candidates.push_back(orphans[bestOrphan]);
    orphans.erase(orphans.begin() + static_cast<std::ptrdiff_t>(bestOrphan));
  }
  for (const KeyFrameId orphan : orphans) {
    if (fallback.valid()) {
      attachToTree(orphan, fallback);
    } else {
      if (KeyFrame* orphanFrame = mutableKeyFrame(orphan); orphanFrame != nullptr) {
        orphanFrame->parent = {};  // parentless until its next `updateCovisibility` finds a neighbor
      }
    }
  }
}

void Map::sortEdges(std::vector<CovisibilityEdge>& edges) {
  std::ranges::sort(edges, [](const CovisibilityEdge& lhs, const CovisibilityEdge& rhs) {
    return lhs.weight != rhs.weight ? lhs.weight > rhs.weight : lhs.serial < rhs.serial;
  });
}

std::map<KeyFrameId, int> Map::sharedPointCounts(KeyFrameId handle, const KeyFrame& keyFrame) const {
  std::map<KeyFrameId, int> counts;
  for (const MapPointId pointId : keyFrame.points) {
    const MapPoint* point = mapPointArena.get(pointId);
    if (point == nullptr) {
      continue;
    }
    for (const MapObservation& obs : point->observations) {
      if (obs.keyFrame != handle) {
        ++counts[obs.keyFrame];
      }
    }
  }
  return counts;
}

void Map::mirrorCovisibility(KeyFrameId handle, std::vector<CovisibilityEdge> edges) {
  KeyFrame* keyFrame = mutableKeyFrame(handle);
  if (keyFrame == nullptr) {
    return;
  }
  // Mirror: drop the old edges to `handle` in the old neighbors, then add the new ones.
  for (const CovisibilityEdge& old : keyFrame->covisibility) {
    if (KeyFrame* neighbor = mutableKeyFrame(old.keyFrame); neighbor != nullptr) {
      std::erase_if(neighbor->covisibility,
                    [&](const CovisibilityEdge& edgeRef) { return edgeRef.keyFrame == handle; });
    }
  }
  for (const CovisibilityEdge& edge : edges) {
    KeyFrame* neighbor = mutableKeyFrame(edge.keyFrame);
    if (neighbor == nullptr) {
      continue;  // cannot happen: only live keyframes got an edge above
    }
    std::erase_if(neighbor->covisibility, [&](const CovisibilityEdge& edgeRef) { return edgeRef.keyFrame == handle; });
    neighbor->covisibility.push_back({.keyFrame = handle, .serial = keyFrame->serial, .weight = edge.weight});
    sortEdges(neighbor->covisibility);
  }
  keyFrame->covisibility = std::move(edges);
}

bool Map::updateCovisibility(KeyFrameId handle) {
  const KeyFrame* keyFrame = keyFrameArena.get(handle);
  if (keyFrame == nullptr) {
    return false;
  }

  const std::map<KeyFrameId, int> counts = sharedPointCounts(handle, *keyFrame);
  std::vector<CovisibilityEdge> edges;
  for (const auto& [otherId, weight] : counts) {
    if (const KeyFrame* other = keyFrameArena.get(otherId); other != nullptr) {
      edges.push_back({.keyFrame = otherId, .serial = other->serial, .weight = weight});
    }
  }
  sortEdges(edges);
  // Keep the strong edges; a keyframe without any keeps the edge to its strongest neighbor.
  const auto weak = std::ranges::find_if(
      edges, [](const CovisibilityEdge& edgeRef) { return edgeRef.weight < kMinCovisibilityWeight; });
  edges.erase(weak == edges.begin() && !edges.empty() ? edges.begin() + 1 : weak, edges.end());

  // First connection: the strongest neighbor becomes the spanning tree parent (the root never has one).
  // A neighbor that does not have this keyframe among its ancestors (an unconnected neighbor could later pick it back).
  if (!keyFrame->parent.valid() && handle != treeRoot) {
    const auto hangsFromHandle = [&](KeyFrameId start) {
      for (KeyFrameId current = start; current.valid();) {
        if (current == handle) {
          return true;
        }
        const KeyFrame* ancestor = keyFrameArena.get(current);
        if (ancestor == nullptr) {
          break;
        }
        current = ancestor->parent;
      }
      return false;
    };
    if (const auto best = std::ranges::find_if(
            edges, [&](const CovisibilityEdge& edgeRef) { return !hangsFromHandle(edgeRef.keyFrame); });
        best != edges.end()) {
      attachToTree(handle, best->keyFrame);
    }
  }

  mirrorCovisibility(handle, std::move(edges));
  ++mapRevision;
  return true;
}

std::optional<Map::ResolvedReference> Map::resolveReference(KeyFrameId reference) const {
  Sophus::SE3d relative;
  KeyFrameId current = reference;
  // Every record points to a keyframe that was alive when it was made, so the chain only moves forward in time.
  while (keyFrameArena.get(current) == nullptr) {
    const auto record = erasedKeyFrames.find(current);
    if (record == erasedKeyFrames.end()) {
      return std::nullopt;
    }
    relative = relative * record->second.tcp;
    current = record->second.parent;
  }
  return ResolvedReference{.alive = current, .trelative = relative};
}

std::expected<Map, std::string> Map::restore(std::vector<KeyFrame> keyFrames, std::vector<MapPoint> points,
                                             KeyFrameId root) {
  Map out;
  std::uint64_t newestSerial = 0;
  std::map<std::uint64_t, KeyFrameId> bySerial;  // creation order = the order of the keyframe database entries
  for (KeyFrame& keyFrame : keyFrames) {
    newestSerial = std::max(newestSerial, keyFrame.serial);
    const std::uint64_t serial = keyFrame.serial;
    bySerial.emplace(serial, out.keyFrameArena.insert(std::move(keyFrame)));
  }
  for (MapPoint& point : points) {
    newestSerial = std::max(newestSerial, point.serial);
    out.mapPointArena.insert(std::move(point));
  }
  for (const auto& [serial, handle] : bySerial) {
    if (const KeyFrame* keyFrame = out.keyFrameArena.get(handle); keyFrame != nullptr && !keyFrame->bow.empty()) {
      out.keyFrameIndex.add(handle, keyFrame->bow);
    }
  }
  out.nextSerial = newestSerial + 1;
  out.treeRoot = root;
  if (root.valid() && !out.keyFrameArena.contains(root)) {
    return std::unexpected(std::string("spanning tree: the root is not a keyframe of the map"));
  }
  if (std::vector<std::string> violations = out.invariantViolations(); !violations.empty()) {
    return std::unexpected(std::move(violations.front()));
  }
  ++out.mapRevision;
  return out;
}

void Map::clear() {
  treeRoot = {};
  erasedKeyFrames.clear();
  keyFrameArena.clear();
  mapPointArena.clear();
  keyFrameIndex.clear();
  ++mapRevision;
}

void Map::checkSpanningTree(std::vector<std::string>& out) const {
  if (const KeyFrame* root = keyFrameArena.get(treeRoot); root != nullptr && root->parent.valid()) {
    out.push_back(std::format("spanning tree: root {} has a parent", root->serial));
  }
  keyFrameArena.forEach([&](KeyFrameId handle, const KeyFrame& keyFrame) {
    if (const KeyFrame* parent = keyFrameArena.get(keyFrame.parent); keyFrame.parent.valid()) {
      if (parent == nullptr) {
        out.push_back(std::format("keyframe {}: spanning tree parent is stale", keyFrame.serial));
      } else if (std::ranges::count(parent->children, handle) != 1) {
        out.push_back(std::format("keyframe {}: not listed once among the children of its parent {}", keyFrame.serial,
                                  parent->serial));
      }
    }
    for (const KeyFrameId childId : keyFrame.children) {
      if (const KeyFrame* child = keyFrameArena.get(childId); child == nullptr || child->parent != handle) {
        out.push_back(std::format("keyframe {}: child is stale or does not point back", keyFrame.serial));
      }
    }
    // Walk up: a tree reaches its root (or a keyframe without a parent) in fewer steps than there are keyframes.
    KeyFrameId current = handle;
    std::size_t steps = 0;
    for (const KeyFrame* node = keyFrameArena.get(current);
         steps <= keyFrameArena.size() && node != nullptr && node->parent.valid(); node = keyFrameArena.get(current)) {
      current = node->parent;
      ++steps;
    }
    if (steps > keyFrameArena.size()) {
      out.push_back(std::format("keyframe {}: spanning tree cycle", keyFrame.serial));
    }
  });
}

void Map::checkKeyFrame(KeyFrameId handle, const KeyFrame& keyFrame, std::vector<std::string>& out) const {
  if (keyFrame.serial == 0 || keyFrame.serial >= nextSerial) {
    out.push_back(std::format("keyframe {}: serial {} was not issued by the map", handle.index, keyFrame.serial));
  }
  if (keyFrame.points.size() != keyFrame.keypoints.size()) {
    out.push_back(std::format("keyframe {}: {} point slots for {} keypoints", keyFrame.serial, keyFrame.points.size(),
                              keyFrame.keypoints.size()));
  }
  for (std::size_t i = 0; i < keyFrame.points.size(); ++i) {
    const MapPointId pointId = keyFrame.points[i];
    if (!pointId.valid()) {
      continue;
    }
    const MapPoint* point = mapPointArena.get(pointId);
    if (point == nullptr) {
      out.push_back(std::format("keyframe {} keypoint {}: stale map point ID", keyFrame.serial, i));
    } else if (std::ranges::find_if(point->observations, [&](const MapObservation& obs) {
                 return obs == MapObservation{.keyFrame = handle, .keypoint = static_cast<std::uint32_t>(i)};
               }) == point->observations.end()) {
      out.push_back(std::format("keyframe {} keypoint {}: point {} has no matching observation", keyFrame.serial, i,
                                point->serial));
    }
  }
  for (const CovisibilityEdge& edge : keyFrame.covisibility) {
    const KeyFrame* neighbor = keyFrameArena.get(edge.keyFrame);
    if (neighbor == nullptr) {
      out.push_back(std::format("keyframe {}: covisibility edge to a stale keyframe", keyFrame.serial));
    } else if (edge.keyFrame == handle || edge.weight <= 0 || edge.serial != neighbor->serial) {
      out.push_back(std::format("keyframe {}: malformed covisibility edge to {}", keyFrame.serial, neighbor->serial));
    } else if (std::ranges::find(
                   neighbor->covisibility,
                   CovisibilityEdge{.keyFrame = handle, .serial = keyFrame.serial, .weight = edge.weight}) ==
               neighbor->covisibility.end()) {
      out.push_back(std::format("keyframe {}: covisibility edge to {} (weight {}) is not mirrored", keyFrame.serial,
                                neighbor->serial, edge.weight));
    }
  }
}

void Map::checkMapPoint(MapPointId handle, const MapPoint& point, std::vector<std::string>& out) const {
  if (point.serial == 0 || point.serial >= nextSerial) {
    out.push_back(std::format("point {}: serial {} was not issued by the map", handle.index, point.serial));
  }
  if (point.observations.empty()) {
    out.push_back(std::format("point {}: no observations", point.serial));
  }
  for (std::size_t i = 0; i < point.observations.size(); ++i) {
    const MapObservation& obs = point.observations[i];
    const KeyFrame* observer = keyFrameArena.get(obs.keyFrame);
    if (observer == nullptr) {
      out.push_back(std::format("point {}: observation from a stale keyframe", point.serial));
    } else if (obs.keypoint >= observer->points.size() || observer->points[obs.keypoint] != handle) {
      out.push_back(std::format("point {}: keyframe {} keypoint {} does not point back", point.serial, observer->serial,
                                obs.keypoint));
    }
    for (std::size_t j = 0; j < i; ++j) {
      if (point.observations[j].keyFrame == obs.keyFrame) {
        out.push_back(std::format("point {}: two observations from one keyframe", point.serial));
      }
    }
  }
  if (std::ranges::none_of(point.observations,
                           [&](const MapObservation& obs) { return obs.keyFrame == point.referenceKeyFrame; })) {
    out.push_back(std::format("point {}: reference keyframe is not an observer", point.serial));
  }
}

std::vector<std::string> Map::invariantViolations() const {
  std::vector<std::string> out;
  std::vector<std::uint64_t> serials;

  keyFrameArena.forEach([&](KeyFrameId handle, const KeyFrame& keyFrame) {
    serials.push_back(keyFrame.serial);
    checkKeyFrame(handle, keyFrame, out);
  });

  checkSpanningTree(out);

  mapPointArena.forEach([&](MapPointId handle, const MapPoint& point) {
    serials.push_back(point.serial);
    checkMapPoint(handle, point, out);
  });

  std::ranges::sort(serials);
  if (std::ranges::adjacent_find(serials) != serials.end()) {
    out.emplace_back("serials are not unique");
  }
  for (const KeyFrameId indexed : keyFrameIndex.indexedKeyFrames()) {
    if (!keyFrameArena.contains(indexed)) {
      out.push_back(std::format("keyframe database: entry {} is not a live keyframe", indexed.index));
    }
  }
  return out;
}

// NOLINTEND(cppcoreguidelines-pro-bounds-avoid-unchecked-container-access)

}  // namespace orb

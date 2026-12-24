#include "map/map_snapshot.hpp"

#include "core/profiling.hpp"
#include "core/snapshot.hpp"
#include "map/keyframe.hpp"
#include "map/map.hpp"
#include "map/map_point.hpp"

#include <sophus/se3.hpp>

#include <Eigen/Core>
#include <cstdint>
#include <map>
#include <optional>

namespace orb {
namespace {

using PoseTwc = decltype(MapSnapshot::currentPose);

/// Row-major 3x4 T_wc of the world -> camera pose `tcw`.
PoseTwc toPoseTwc(const Sophus::SE3d& tcw) {
  PoseTwc out{};
  Eigen::Map<Eigen::Matrix<float, 3, 4, Eigen::RowMajor>> view(out.data());
  view = tcw.inverse().matrix3x4().cast<float>();
  return out;
}

}  // namespace

MapSnapshot makeMapSnapshot(const Map& map, const std::optional<Sophus::SE3d>& currentTcw) {
  ORB_ZONE("makeMapSnapshot");
  MapSnapshot out;
  std::map<KeyFrameId, std::uint32_t> positions;  // slot ID -> index into keyFramePoses
  out.keyFramePoses.reserve(map.keyFrames().size());
  map.keyFrames().forEach([&](KeyFrameId handle, const KeyFrame& keyFrame) {
    positions.emplace(handle, static_cast<std::uint32_t>(out.keyFramePoses.size()));
    out.keyFramePoses.push_back(toPoseTwc(keyFrame.tcw));
  });
  map.keyFrames().forEach([&](KeyFrameId handle, const KeyFrame& keyFrame) {
    const std::uint32_t self = positions.at(handle);
    for (const CovisibilityEdge& edge : keyFrame.covisibility) {
      // The edge is stored on both keyframes: keep it from the first one only.
      if (const auto other = positions.find(edge.keyFrame); other != positions.end() && self < other->second) {
        out.covisEdges.push_back({self, other->second});
        out.covisWeights.push_back(static_cast<float>(edge.weight));
      }
    }
    if (const auto parent = positions.find(keyFrame.parent); parent != positions.end()) {
      out.treeEdges.push_back({parent->second, self});
    }
  });

  out.points.reserve(map.mapPoints().size() * 3);
  map.mapPoints().forEach([&](MapPointId, const MapPoint& point) {
    for (const double coordinate : point.positionW) {
      out.points.push_back(static_cast<float>(coordinate));
    }
  });
  out.pointFlags.assign(map.mapPoints().size(), kPointNone);
  if (currentTcw) {
    out.currentPose = toPoseTwc(*currentTcw);
  }
  return out;
}

}  // namespace orb

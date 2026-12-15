#include "viewer/map_lines.hpp"

#include <algorithm>
#include <limits>

namespace orb::viewer {

namespace {

glviz::ColorVertex transformPoint(const Pose3x4& p, float x, float y, float z, Rgba c) {
  return {p[0] * x + p[1] * y + p[2] * z + p[3],
          p[4] * x + p[5] * y + p[6] * z + p[7],
          p[8] * x + p[9] * y + p[10] * z + p[11],
          c[0],
          c[1],
          c[2],
          c[3]};
}

}  // namespace

std::array<glviz::ColorVertex, kFrustumVertexCount> frustumLines(const Pose3x4& poseTwc, float scale, Rgba colour) {
  const float hw = 0.5F * scale;
  const float hh = 0.375F * scale;
  const float z = scale;
  const auto apex = transformPoint(poseTwc, 0.0F, 0.0F, 0.0F, colour);
  const std::array corners = {transformPoint(poseTwc, -hw, -hh, z, colour), transformPoint(poseTwc, hw, -hh, z, colour),
                              transformPoint(poseTwc, hw, hh, z, colour), transformPoint(poseTwc, -hw, hh, z, colour)};
  std::array<glviz::ColorVertex, kFrustumVertexCount> out{};
  for (std::size_t i = 0; i < 4; ++i) {
    out[2 * i] = apex;
    out[2 * i + 1] = corners[i];
    out[8 + 2 * i] = corners[i];
    out[8 + 2 * i + 1] = corners[(i + 1) % 4];
  }
  return out;
}

void appendFrustums(std::span<const Pose3x4> poses, float scale, Rgba colour, std::vector<glviz::ColorVertex>& out) {
  out.reserve(out.size() + poses.size() * kFrustumVertexCount);
  for (const auto& pose : poses) {
    const auto lines = frustumLines(pose, scale, colour);
    out.insert(out.end(), lines.begin(), lines.end());
  }
}

std::vector<glviz::ColorVertex> edgeLines(std::span<const Pose3x4> poses, std::span<const MapEdge> edges,
                                          float minWeight, Rgba colour) {
  std::vector<glviz::ColorVertex> out;
  out.reserve(edges.size() * 2);
  for (const auto& e : edges) {
    if (e.weight < minWeight || e.a >= poses.size() || e.b >= poses.size()) {
      continue;
    }
    out.push_back(transformPoint(poses[e.a], 0.0F, 0.0F, 0.0F, colour));
    out.push_back(transformPoint(poses[e.b], 0.0F, 0.0F, 0.0F, colour));
  }
  return out;
}

bool isValidPose(const Pose3x4& pose) {
  return std::ranges::any_of(pose, [](float v) { return v != 0.0F; });
}

std::vector<MapEdge> covisibilityEdges(const MapSnapshot& snapshot) {
  const bool weighted = snapshot.covisWeights.size() == snapshot.covisEdges.size();
  std::vector<MapEdge> edges;
  edges.reserve(snapshot.covisEdges.size());
  for (std::size_t i = 0; i < snapshot.covisEdges.size(); ++i) {
    edges.push_back({snapshot.covisEdges[i][0], snapshot.covisEdges[i][1],
                     weighted ? snapshot.covisWeights[i] : std::numeric_limits<float>::infinity()});
  }
  return edges;
}

std::vector<glviz::ColorVertex> snapshotLines(const MapSnapshot* snapshot, const MapLineOptions& options) {
  std::vector<glviz::ColorVertex> out;
  if (snapshot == nullptr) {
    return out;
  }
  if (options.frustums) {
    appendFrustums(snapshot->keyFramePoses, options.frustumScale, kKeyframeColour, out);
    if (isValidPose(snapshot->currentPose)) {
      const auto current = frustumLines(snapshot->currentPose, options.frustumScale, kCurrentCameraColour);
      out.insert(out.end(), current.begin(), current.end());
    }
  }
  if (options.covisibility) {
    const auto edges = covisibilityEdges(*snapshot);
    const auto lines = edgeLines(snapshot->keyFramePoses, edges, options.minWeight, kCovisibilityColour);
    out.insert(out.end(), lines.begin(), lines.end());
  }
  if (options.tree) {
    std::vector<MapEdge> edges;
    edges.reserve(snapshot->treeEdges.size());
    for (const auto& e : snapshot->treeEdges) {
      edges.push_back({e[0], e[1], std::numeric_limits<float>::infinity()});
    }
    const auto lines = edgeLines(snapshot->keyFramePoses, edges, 0.0F, kTreeColour);
    out.insert(out.end(), lines.begin(), lines.end());
  }
  return out;
}

}  // namespace orb::viewer

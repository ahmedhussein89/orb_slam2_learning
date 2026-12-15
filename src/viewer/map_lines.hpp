#pragma once

#include <glviz/scene_view.hpp>

#include <array>
#include <cstdint>
#include <span>
#include <vector>

namespace orb::viewer {

using Pose3x4 = std::array<float, 12>;  ///< Row-major 3x4 T_wc, as in MapSnapshot::keyFramePoses.
using Rgba = std::array<std::uint8_t, 4>;

/// Edge between two keyframes, by snapshot-local index. Used for covisibility and spanning-tree edges.
struct MapEdge {
  std::uint32_t a = 0;
  std::uint32_t b = 0;
  float weight = 0.0F;
};

constexpr std::size_t kFrustumVertexCount = 16;

/// One keyframe frustum as 8 line segments (16 vertices): 4 apex-to-corner edges, then the 4 image-rectangle edges.
/// Camera frame: looks along +z. The rectangle is at z = scale, half-width 0.5 * scale, half-height 0.375 * scale.
[[nodiscard]] std::array<glviz::ColorVertex, kFrustumVertexCount> frustumLines(const Pose3x4& poseTwc, float scale,
                                                                               Rgba colour);

/// Appends frustumLines() of every pose to `out`.
void appendFrustums(std::span<const Pose3x4> poses, float scale, Rgba colour, std::vector<glviz::ColorVertex>& out);

/// Line list (2 vertices per edge) between keyframe centres. Edges with weight < minWeight or with an index outside
/// `poses` are skipped.
[[nodiscard]] std::vector<glviz::ColorVertex> edgeLines(std::span<const Pose3x4> poses, std::span<const MapEdge> edges,
                                                        float minWeight, Rgba colour);

}  // namespace orb::viewer

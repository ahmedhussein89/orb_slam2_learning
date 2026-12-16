#pragma once

#include "core/snapshot.hpp"
#include "viewer/theme.hpp"

#include <glviz/scene_view.hpp>

#include <array>
#include <cstdint>
#include <span>
#include <vector>

namespace orb::viewer {

using Pose3x4 = std::array<float, 12>;  ///< Row-major 3x4 T_wc, as in MapSnapshot::keyFramePoses.
using Rgba = theme::Rgba8;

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

/// What the Map panel draws from a MapSnapshot.
struct MapLineOptions {
  bool frustums = true;  ///< Keyframe frustums.
  float frustumScale = 0.1F;
  bool covisibility = true;
  bool tree = false;
  float minWeight = 15.0F;  ///< Covisibility edges with a smaller weight are hidden.
};

/// The current camera is drawn this many times larger than a keyframe frustum so that it stands out.
constexpr float kCurrentCameraScaleFactor = 3.0F;

constexpr Rgba kKeyframeColour = theme::kEstimate;  ///< Keyframes are part of the estimate.
constexpr Rgba kCurrentCameraColour = theme::kCurrentPose;
constexpr Rgba kCovisibilityColour = {80, 160, 255, 160};  ///< Blue.
constexpr Rgba kTreeColour = {170, 120, 255, 255};         ///< Violet (not orange: that is the estimate).

/// The larger frustum of the current camera in `kCurrentCameraColour` (16 vertices).
[[nodiscard]] std::array<glviz::ColorVertex, kFrustumVertexCount> currentCameraLines(const Pose3x4& poseTwc,
                                                                                     float keyframeScale);

/// True if `pose` holds a rotation (a default-constructed MapSnapshot::currentPose is all zeros: no current camera).
[[nodiscard]] bool isValidPose(const Pose3x4& pose);

/// Converts the snapshot's covisibility edges to MapEdge. Without `covisWeights` (or when its size differs from the
/// edge count) the weight is unknown and is taken as infinite: the edge is never hidden by minWeight.
[[nodiscard]] std::vector<MapEdge> covisibilityEdges(const MapSnapshot& snapshot);

/// All line vertices (pairs) of the Map panel for `snapshot`: keyframe frustums, covisibility edges (>= minWeight) and
/// spanning-tree edges. The current camera is not included (see currentCameraLines: it comes from the newest pose,
/// which exists without a snapshot too). A null snapshot gives no lines. Pure CPU, no GL.
[[nodiscard]] std::vector<glviz::ColorVertex> snapshotLines(const MapSnapshot* snapshot, const MapLineOptions& options);

}  // namespace orb::viewer

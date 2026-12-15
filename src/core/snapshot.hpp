#pragma once

#include <array>
#include <cstdint>
#include <vector>

namespace orb {

// Plain, copyable data handed from SLAM threads to the viewer. No OpenCV, no map types: everything is flat arrays.
// Edges refer to snapshot-local indices (position in `keyFramePoses`), never to map slot IDs, because slots are reused.

/// Per-point flag bits for MapSnapshot::pointFlags.
enum PointFlag : std::uint8_t {
  kPointNone = 0,
  kPointInLocalMap = 1U << 0,
  kPointTrackedNow = 1U << 1,
};

struct MapSnapshot {
  std::uint64_t version = 0;                             // set by SnapshotBuffer::publish
  std::vector<std::array<float, 12>> keyFramePoses;      // row-major 3x4 T_wc per keyframe
  std::vector<float> points;                             // xyz per map point (3 floats each)
  std::vector<std::uint8_t> pointFlags;                  // one PointFlag mask per map point
  std::vector<std::array<std::uint32_t, 2>> covisEdges;  // indices into keyFramePoses
  std::vector<float> covisWeights;                       // shared-point count per covisEdges entry (empty: unknown)
  std::vector<std::array<std::uint32_t, 2>> treeEdges;   // spanning-tree edges, indices into keyFramePoses
  std::array<float, 12> currentPose{};                   // row-major 3x4 T_wc of the current frame
};

/// Per-keypoint flag bits for FrameSnapshot::keypointFlags.
enum KeypointFlag : std::uint8_t {
  kKeypointNone = 0,
  kKeypointStereo = 1U << 0,   // has a valid right match
  kKeypointTracked = 1U << 1,  // matched to a map point
  kKeypointInlier = 1U << 2,   // pose-optimizer inlier
};

struct FrameStats {
  std::uint32_t numKeypointsLeft = 0;
  std::uint32_t numKeypointsRight = 0;
  std::uint32_t numStereoMatches = 0;
  std::uint32_t numMatches = 0;
  std::uint32_t numInliers = 0;
  std::uint32_t numLost = 0;
  float buildFrameMs = 0.F;
  float trackMs = 0.F;
  std::uint8_t state = 0;  // tracker state, interpretation owned by the producer
};

struct FrameSnapshot {
  std::uint64_t version = 0;  // set by SnapshotBuffer::publish
  std::int64_t timestampNs = 0;
  std::vector<std::uint8_t> image;  // 8-bit gray, `height` rows of `stride` bytes
  std::uint32_t width = 0;
  std::uint32_t height = 0;
  std::uint32_t stride = 0;
  std::vector<float> keypoints;             // xy per keypoint (2 floats each)
  std::vector<std::uint8_t> keypointFlags;  // one KeypointFlag mask per keypoint
  std::vector<float> uRight;                // right-image x per keypoint, negative if no match
  FrameStats stats;
};

}  // namespace orb

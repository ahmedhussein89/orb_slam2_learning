/// @file
/// `KeyFrame`: the immutable-by-convention snapshot of a tracked frame that lives in the map, and its ID type.
#pragma once

#include "core/bow_types.hpp"
#include "core/slot_map.hpp"
#include "core/stereo_camera.hpp"

#include <opencv2/core.hpp>
#include <sophus/se3.hpp>

#include <Eigen/Core>
#include <cstdint>
#include <vector>

namespace orb {

struct Frame;
struct KeyFrame;
struct MapPoint;

/// Generational IDs of the map objects (docs/architecture.md, section 4). Distinct types: a keyframe ID never converts
/// to a map point ID. A default-constructed ID is invalid ("no object").
using KeyFrameId = SlotId<KeyFrame>;
using MapPointId = SlotId<MapPoint>;

/// One covisibility edge: `keyFrame` shares `weight` map points with the keyframe that owns the edge. The edge is
/// stored on both keyframes with the same weight. `serial` is a copy of the neighbor's creation serial (it never
/// changes), kept for the deterministic tie-break when edges are sorted.
struct CovisibilityEdge final {
  KeyFrameId keyFrame;
  std::uint64_t serial = 0;
  int weight = 0;

  bool operator==(const CovisibilityEdge&) const = default;
};

/// A frame selected to stay in the map. Plain data, owned by the `Map` and referenced by `KeyFrameId`. The fields
/// `serial`, `points`, `covisibility`, `parent` and `children` belong to the Map: change them only through `Map`
/// functions, which keep both sides of the keyframe <-> map point relation in step.
struct KeyFrame final {
  std::uint64_t serial = 0;      ///< Creation order, set by `Map::addKeyFrame`. Never reused.
  std::int64_t timestampNs = 0;  ///< EuRoC timestamp [ns].
  Sophus::SE3d tcw;              ///< Pose: world -> camera (`p_c = tcw * p_w`).

  StereoCamera camera;              ///< Rectified intrinsics and bf (`Frame::camera`).
  double thDepth = 0.0;             ///< Close / far depth limit [m] (`Frame::thDepth`).
  std::vector<float> scaleFactors;  ///< scaleFactor^level of the extractor.

  std::vector<cv::KeyPoint> keypoints;  ///< Left image (`Frame::keypoints`).
  cv::Mat descriptors;                  ///< Own copy (not shared with the frame), one 32-byte row per keypoint.
  std::vector<float> uRight;            ///< Per keypoint, -1 = no stereo match.
  std::vector<float> depth;             ///< Per keypoint [m], -1 = no stereo match.

  std::vector<MapPointId> points;  ///< Per keypoint: the map point it observes; invalid ID = none.
  /// Keyframes that share map points with this one: weight descending, ties by serial ascending.
  std::vector<CovisibilityEdge> covisibility;

  /// Spanning tree (see `Map::spanningTreeRoot`): the keyframe this one hangs from, invalid for the root and for a
  /// keyframe that has no covisibility edge yet. `children` is the mirror (the keyframes whose parent is this one).
  KeyFrameId parent;
  std::vector<KeyFrameId> children;

  /// Bag-of-words of the descriptors, empty until someone fills them (`Vocabulary::transform(descriptors)`; the map
  /// does not depend on the vocabulary). `bowFeatures` is the direct index for `searchByBoW`.
  BowVector bow;
  FeatureVector bowFeatures;

  /// Camera center in the world frame (translation of `tcw.inverse()`).
  [[nodiscard]] Eigen::Vector3d cameraCenter() const { return tcw.inverse().translation(); }
};

/// Keyframe data of `frame` at pose `tcw`: keypoints, a deep copy of the descriptors, stereo, camera. No map points and
/// no covisibility yet; `Map::addKeyFrame` sizes `points` and sets the serial.
/// @param frame Source frame; the keyframe does not alias its descriptor buffer.
/// @param tcw Pose of the keyframe, world -> camera (the frame's own `tcw` is not used).
[[nodiscard]] KeyFrame makeKeyFrame(const Frame& frame, const Sophus::SE3d& tcw);

}  // namespace orb

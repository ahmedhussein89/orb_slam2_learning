#pragma once

#include <cstdint>
#include <optional>
#include <string>
#include <vector>

namespace orb::viewer {

/// Plain data for the tracking view. Filled by the app from the tracker and frame types: the viewer does not know them.

/// One left keypoint of the rectified image, in pixels.
struct OverlayKeypoint final {
  float u = 0.0F;
  float v = 0.0F;
  float uRight = -1.0F;  ///< x in the right image [px], -1 when there is no stereo match.
  float depth = -1.0F;   ///< Depth [m], -1 when there is no stereo match.
};

struct OverlayPoint final {
  float u = 0.0F;
  float v = 0.0F;
};

/// Camera position in the world, projected on the ground plane (x right, z forward).
struct TopDownPoint final {
  double x = 0.0;
  double z = 0.0;
};

struct OverlayStats final {
  std::string state;
  int keypointsLeft = 0;
  int keypointsRight = 0;
  int stereoMatches = 0;
  int numMatches = 0;
  int numInliers = 0;
  double buildMs = 0.0;
  double trackMs = 0.0;
  int lostCount = 0;
};

/// One map point in the world frame, for the 3D map panel.
struct OverlayMapPoint final {
  float x = 0.0F;
  float y = 0.0F;
  float z = 0.0F;
  bool inView = false;  ///< Visible in the current frame (projects into the image of the tracked pose).
};

/// How the map points are coloured. There is no "reference" mode: the Phase 4 map has no reference keyframe. Add it
/// with the Phase 6 map.
enum class MapColorMode : std::uint8_t { all, local };

struct TrackingOverlay final {
  std::vector<OverlayKeypoint> keypoints;
  std::vector<OverlayPoint> mapPoints;  ///< Map points in view, projected with the tracked pose.
  /// All map points in the world frame. The viewer re-uploads them only when `mapVersion` (their positions) changes,
  /// or, in the `local` mode, when `inViewVersion` (the `inView` flags) changes: bump the versions only on real
  /// changes. Versions start at 1 and only grow.
  std::vector<OverlayMapPoint> map;
  std::uint64_t mapVersion = 0;
  std::uint64_t inViewVersion = 0;
  OverlayStats stats;
  float thDepth = 0.0F;  ///< Close/far depth limit of the frame [m]; the keypoint colours span twice this.
  std::vector<TopDownPoint> trajectory;  ///< Grows with every tracked frame.
};

struct Rgb final {
  std::uint8_t r = 0;
  std::uint8_t g = 0;
  std::uint8_t b = 0;
  friend bool operator==(const Rgb&, const Rgb&) = default;
};

/// Keypoint colour: near = green, `maxDepth` and beyond = blue; no stereo match (depth <= 0) = red.
[[nodiscard]] Rgb depthColor(float depth, float maxDepth);

/// Colour of a map point: `all` = light grey; `local` = cyan when in view, dark grey otherwise.
[[nodiscard]] Rgb mapPointColor(MapColorMode mode, bool inView);

/// Pixel of the camera-frame point (x, y, z) for a pinhole camera; empty when it is behind the camera or outside the
/// `width` x `height` image.
[[nodiscard]] std::optional<OverlayPoint> projectToImage(double x, double y, double z, double fx, double fy, double cx,
                                                         double cy, int width, int height);

/// Maps world (x, z) to a canvas of `canvasWidth` x `canvasHeight` pixels: z points up, the polyline is centered, the
/// aspect ratio is kept and `margin` pixels stay free.
struct TopDownFit final {
  double scale = 1.0;  ///< Pixels per metre.
  double offsetX = 0.0;
  double offsetY = 0.0;
  [[nodiscard]] float screenX(double x) const { return static_cast<float>(offsetX + x * scale); }
  [[nodiscard]] float screenY(double z) const { return static_cast<float>(offsetY - z * scale); }
};

[[nodiscard]] TopDownFit fitTopDown(const std::vector<TopDownPoint>& points, float canvasWidth, float canvasHeight,
                                    float margin);

}  // namespace orb::viewer

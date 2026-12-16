#pragma once

#include <glviz/scene_view.hpp>

#include <array>
#include <optional>

namespace orb::viewer {

/// Axis-aligned box in the world; `valid` once one point was added.
struct Aabb final {
  std::array<float, 3> min{0.0F, 0.0F, 0.0F};
  std::array<float, 3> max{0.0F, 0.0F, 0.0F};
  bool valid = false;

  void extend(const std::array<float, 3>& p);
  void merge(const Aabb& other);
};

/// Orbit camera, pure math (no GL, no ImGui). World frame as in the SLAM world: x right, y down, z forward, so the
/// world "up" is -y. The camera looks at `target` from `distance`; yaw 0 / pitch 0 looks along +z from behind.
/// Pitch is the elevation above the x/z plane (towards -y), clamped to [-pi/2, pi/2]. The view basis is built from yaw
/// and pitch directly, so it stays valid at the poles. Top view: pitch = pi/2, screen right = +x, screen up = +z,
/// the same orientation as the 2D top-down trajectory window.
class OrbitCamera final {
 public:
  static constexpr float kDefaultDistance = 10.0F;
  static constexpr float kMinDistance = 0.1F;
  static constexpr float kMaxDistance = 1000.0F;
  static constexpr float kDefaultFovY = 0.8F;   ///< Vertical field of view [rad].
  static constexpr float kMinFitRadius = 0.5F;  ///< [m]

  using Vec3 = std::array<float, 3>;

  /// Rotates by a screen-space drag in pixels: dragging right turns the scene right, dragging down tilts it down.
  void orbit(float dxPixels, float dyPixels);
  /// Moves the target in the camera plane by a screen-space drag in pixels (the scene follows the mouse). The scale
  /// is `distance` based: `viewportHeightPixels` of screen cover the view height at the target.
  void pan(float dxPixels, float dyPixels, float viewportHeightPixels);
  /// Wheel steps (positive = in): `distance` is multiplied by 0.9^steps and clamped to [kMinDistance, kMaxDistance].
  void zoom(float wheelSteps);
  /// Follow-camera: the target tracks `position`.
  void follow(const Vec3& position) { target_ = position; }
  void topView();
  void reset();
  /// Keeps the viewing direction, moves the target to the centre of `box` and the camera back until the box's bounding
  /// sphere fits the view (`aspect` = width / height). An invalid box changes nothing; a tiny box is treated as a
  /// sphere of `kMinFitRadius`.
  void fit(const Aabb& box, float aspect);

  [[nodiscard]] glviz::Mat4 view() const;
  /// Perspective, OpenGL clip space (z in [-1, 1]); aspect = width / height.
  [[nodiscard]] static glviz::Mat4 projection(float aspect, float fovY = kDefaultFovY, float nearPlane = 0.05F,
                                              float farPlane = 2000.0F);

  [[nodiscard]] Vec3 eye() const;
  [[nodiscard]] Vec3 forward() const;  ///< Unit vector from the eye to the target.
  [[nodiscard]] Vec3 right() const;
  [[nodiscard]] Vec3 up() const;  ///< Screen up in the world.
  [[nodiscard]] const Vec3& target() const { return target_; }
  [[nodiscard]] float distance() const { return distance_; }
  [[nodiscard]] float yaw() const { return yaw_; }
  [[nodiscard]] float pitch() const { return pitch_; }

 private:
  static constexpr float kDefaultYaw = 0.0F;
  static constexpr float kDefaultPitch = 0.5F;

  Vec3 target_{0.0F, 0.0F, 0.0F};
  float distance_ = kDefaultDistance;
  float yaw_ = kDefaultYaw;
  float pitch_ = kDefaultPitch;
};

/// Normalized device coordinates (x, y in [-1, 1] inside the view, y up) of the world point `p`; empty when it is
/// behind the camera. For labels drawn over the 3D view.
[[nodiscard]] std::optional<std::array<float, 2>> projectToNdc(const glviz::Mat4& view, const glviz::Mat4& projection,
                                                               const OrbitCamera::Vec3& p);

}  // namespace orb::viewer

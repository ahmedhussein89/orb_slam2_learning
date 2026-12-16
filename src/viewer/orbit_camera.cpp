#include "viewer/orbit_camera.hpp"

#include <algorithm>
#include <cmath>
#include <numbers>

namespace orb::viewer {
namespace {

constexpr float kHalfPi = std::numbers::pi_v<float> / 2.0F;
constexpr float kOrbitRadPerPixel = 0.005F;
constexpr float kZoomFactorPerStep = 0.9F;

using Vec3 = OrbitCamera::Vec3;

Vec3 cross(const Vec3& a, const Vec3& b) {
  return {a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]};
}

float dot(const Vec3& a, const Vec3& b) { return a[0] * b[0] + a[1] * b[1] + a[2] * b[2]; }

}  // namespace

void Aabb::extend(const std::array<float, 3>& p) {
  if (!valid) {
    min = max = p;
    valid = true;
    return;
  }
  for (std::size_t i = 0; i < 3; ++i) {
    min[i] = std::min(min[i], p[i]);
    max[i] = std::max(max[i], p[i]);
  }
}

void Aabb::merge(const Aabb& other) {
  if (!other.valid) return;
  extend(other.min);
  extend(other.max);
}

void OrbitCamera::orbit(float dxPixels, float dyPixels) {
  yaw_ -= dxPixels * kOrbitRadPerPixel;
  pitch_ = std::clamp(pitch_ + dyPixels * kOrbitRadPerPixel, -kHalfPi, kHalfPi);
}

void OrbitCamera::pan(float dxPixels, float dyPixels, float viewportHeightPixels) {
  if (viewportHeightPixels <= 0.0F) return;
  const float perPixel = 2.0F * distance_ * std::tan(kDefaultFovY / 2.0F) / viewportHeightPixels;
  const Vec3 r = right();
  const Vec3 u = up();
  for (std::size_t i = 0; i < 3; ++i) target_[i] += (-r[i] * dxPixels + u[i] * dyPixels) * perPixel;
}

void OrbitCamera::zoom(float wheelSteps) {
  distance_ = std::clamp(distance_ * std::pow(kZoomFactorPerStep, wheelSteps), kMinDistance, kMaxDistance);
}

void OrbitCamera::topView() {
  pitch_ = kHalfPi;
  yaw_ = 0.0F;
}

void OrbitCamera::fit(const Aabb& box, float aspect) {
  if (!box.valid) return;
  float diagonal = 0.0F;
  for (std::size_t i = 0; i < 3; ++i) {
    target_[i] = 0.5F * (box.min[i] + box.max[i]);
    diagonal += (box.max[i] - box.min[i]) * (box.max[i] - box.min[i]);
  }
  const float radius = std::max(0.5F * std::sqrt(diagonal), kMinFitRadius);
  const float tanHalfY = std::tan(kDefaultFovY / 2.0F);
  const float fovX = 2.0F * std::atan(std::max(aspect, 1e-3F) * tanHalfY);
  const float halfFov = std::min(kDefaultFovY, fovX) / 2.0F;
  constexpr float kBreathingRoom = 1.1F;
  distance_ = std::clamp(kBreathingRoom * radius / std::sin(halfFov), kMinDistance, kMaxDistance);
}

void OrbitCamera::reset() { *this = OrbitCamera{}; }

Vec3 OrbitCamera::forward() const {
  const float cp = std::cos(pitch_);
  return {-std::sin(yaw_) * cp, std::sin(pitch_), std::cos(yaw_) * cp};
}

Vec3 OrbitCamera::right() const { return {std::cos(yaw_), 0.0F, std::sin(yaw_)}; }

Vec3 OrbitCamera::up() const { return cross(right(), forward()); }

Vec3 OrbitCamera::eye() const {
  const Vec3 f = forward();
  return {target_[0] - f[0] * distance_, target_[1] - f[1] * distance_, target_[2] - f[2] * distance_};
}

glviz::Mat4 OrbitCamera::view() const {
  const Vec3 r = right();
  const Vec3 u = up();
  const Vec3 f = forward();
  const Vec3 e = eye();
  glviz::Mat4 v;
  auto& m = v.m;  // column-major: (row, col) = m[col * 4 + row]; the camera looks down -z
  for (std::size_t i = 0; i < 3; ++i) {
    m[i * 4 + 0] = r[i];
    m[i * 4 + 1] = u[i];
    m[i * 4 + 2] = -f[i];
    m[i * 4 + 3] = 0.0F;
  }
  m[12] = -dot(r, e);
  m[13] = -dot(u, e);
  m[14] = dot(f, e);
  m[15] = 1.0F;
  return v;
}

glviz::Mat4 OrbitCamera::projection(float aspect, float fovY, float nearPlane, float farPlane) {
  const float f = 1.0F / std::tan(fovY / 2.0F);
  glviz::Mat4 p;
  p.m = {f / aspect,
         0,
         0,
         0,
         0,
         f,
         0,
         0,
         0,
         0,
         (farPlane + nearPlane) / (nearPlane - farPlane),
         -1.0F,
         0,
         0,
         2.0F * farPlane * nearPlane / (nearPlane - farPlane),
         0};
  return p;
}

std::optional<std::array<float, 2>> projectToNdc(const glviz::Mat4& view, const glviz::Mat4& projection,
                                                 const OrbitCamera::Vec3& p) {
  const auto apply = [](const glviz::Mat4& mat, const std::array<float, 4>& v) {
    std::array<float, 4> out{};
    for (std::size_t row = 0; row < 4; ++row) {
      out[row] = mat.m[row] * v[0] + mat.m[4 + row] * v[1] + mat.m[8 + row] * v[2] + mat.m[12 + row] * v[3];
    }
    return out;
  };
  const std::array<float, 4> clip = apply(projection, apply(view, {p[0], p[1], p[2], 1.0F}));
  if (clip[3] <= 0.0F) return std::nullopt;
  return std::array<float, 2>{clip[0] / clip[3], clip[1] / clip[3]};
}

}  // namespace orb::viewer

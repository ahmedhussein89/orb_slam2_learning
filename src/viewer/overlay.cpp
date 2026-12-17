#include "viewer/overlay.hpp"

#include "viewer/theme.hpp"

#include <algorithm>
#include <cmath>
#include <limits>

namespace orb::viewer {

std::optional<float> keypointDisparity(const OverlayKeypoint& keypoint) {
  if (keypoint.uRight < 0.0F) return std::nullopt;
  return keypoint.u - keypoint.uRight;
}

Rgb depthColor(float depth, float maxDepth) {
  if (depth <= 0.0F) return {255, 0, 0};
  const float t = maxDepth > 0.0F ? std::clamp(depth / maxDepth, 0.0F, 1.0F) : 1.0F;
  return {0, static_cast<std::uint8_t>(std::lround(255.0F * (1.0F - t))),
          static_cast<std::uint8_t>(std::lround(255.0F * t))};
}

Rgb mapPointColor(MapColorMode mode, bool inView) {
  if (mode == MapColorMode::local) return inView ? Rgb{255, 255, 255} : Rgb{70, 70, 80};
  return {theme::kMapPoint[0], theme::kMapPoint[1], theme::kMapPoint[2]};
}

std::optional<OverlayPoint> projectToImage(double x, double y, double z, double fx, double fy, double cx, double cy,
                                           int width, int height) {
  if (z <= 0.0) return std::nullopt;
  const double u = fx * x / z + cx;
  const double v = fy * y / z + cy;
  if (u < 0.0 || v < 0.0 || u >= width || v >= height) return std::nullopt;
  return OverlayPoint{static_cast<float>(u), static_cast<float>(v)};
}

void TopDownBounds::extend(double x, double z) {
  if (!valid) {
    minX = maxX = x;
    minZ = maxZ = z;
    valid = true;
    return;
  }
  minX = std::min(minX, x);
  maxX = std::max(maxX, x);
  minZ = std::min(minZ, z);
  maxZ = std::max(maxZ, z);
}

void TopDownBounds::extend(const std::vector<TopDownPoint>& points) {
  for (const TopDownPoint& p : points) extend(p.x, p.z);
}

void TopDownBounds::padToMinSpan(double span) {
  if (!valid) return;
  const auto pad = [span](double& lo, double& hi) {
    if (hi - lo >= span) return;
    const double centre = (lo + hi) / 2.0;
    lo = centre - span / 2.0;
    hi = centre + span / 2.0;
  };
  pad(minX, maxX);
  pad(minZ, maxZ);
}

TopDownFit fitTopDownBounds(const TopDownBounds& bounds, float canvasWidth, float canvasHeight, float margin) {
  const auto width = static_cast<double>(canvasWidth);
  const auto height = static_cast<double>(canvasHeight);
  if (!bounds.valid) return {.scale = 1.0, .offsetX = width / 2.0, .offsetY = height / 2.0};
  const double availW = std::max(1.0, width - 2.0 * static_cast<double>(margin));
  const double availH = std::max(1.0, height - 2.0 * static_cast<double>(margin));
  const double spanX = bounds.maxX - bounds.minX;
  const double spanZ = bounds.maxZ - bounds.minZ;
  constexpr double kMinSpan = 1e-6;
  constexpr double kUnlimited = std::numeric_limits<double>::infinity();
  const double fitScale =
      std::min(spanX > kMinSpan ? availW / spanX : kUnlimited, spanZ > kMinSpan ? availH / spanZ : kUnlimited);
  const double scale = std::isinf(fitScale) ? 1.0 : fitScale;  // a single point: any scale
  const double centerX = (bounds.minX + bounds.maxX) / 2.0;
  const double centerZ = (bounds.minZ + bounds.maxZ) / 2.0;
  return {.scale = scale, .offsetX = width / 2.0 - centerX * scale, .offsetY = height / 2.0 + centerZ * scale};
}

TopDownFit fitTopDown(const std::vector<TopDownPoint>& points, float canvasWidth, float canvasHeight, float margin) {
  TopDownBounds bounds;
  bounds.extend(points);
  return fitTopDownBounds(bounds, canvasWidth, canvasHeight, margin);
}

double scaleBarMetres(double pixelsPerMetre, double maxPixels) {
  if (!(pixelsPerMetre > 0.0) || !(maxPixels > 0.0)) return 0.0;
  const double maxMetres = maxPixels / pixelsPerMetre;
  if (maxMetres < 1e-3) return 0.0;
  const double decade = std::pow(10.0, std::floor(std::log10(maxMetres)));
  for (const double factor : {5.0, 2.0, 1.0}) {
    if (factor * decade <= maxMetres) return factor * decade;
  }
  return decade;
}

bool keepUniform(std::size_t index, std::size_t total, std::size_t maxShown) {
  if (total <= maxShown) return true;
  return (index * maxShown) / total != ((index + 1) * maxShown) / total;
}

}  // namespace orb::viewer

#include "viewer/overlay.hpp"

#include <algorithm>
#include <cmath>
#include <limits>
#include <ranges>

namespace orb::viewer {

Rgb depthColor(float depth, float maxDepth) {
  if (depth <= 0.0F) return {255, 0, 0};
  const float t = maxDepth > 0.0F ? std::clamp(depth / maxDepth, 0.0F, 1.0F) : 1.0F;
  return {0, static_cast<std::uint8_t>(std::lround(255.0F * (1.0F - t))),
          static_cast<std::uint8_t>(std::lround(255.0F * t))};
}

Rgb mapPointColor(MapColorMode mode, bool inView) {
  if (mode == MapColorMode::local) return inView ? Rgb{0, 220, 255} : Rgb{70, 70, 80};
  return {200, 200, 200};
}

std::optional<OverlayPoint> projectToImage(double x, double y, double z, double fx, double fy, double cx, double cy,
                                           int width, int height) {
  if (z <= 0.0) return std::nullopt;
  const double u = fx * x / z + cx;
  const double v = fy * y / z + cy;
  if (u < 0.0 || v < 0.0 || u >= width || v >= height) return std::nullopt;
  return OverlayPoint{static_cast<float>(u), static_cast<float>(v)};
}

TopDownFit fitTopDown(const std::vector<TopDownPoint>& points, float canvasWidth, float canvasHeight, float margin) {
  const double width = static_cast<double>(canvasWidth);
  const double height = static_cast<double>(canvasHeight);
  if (points.empty()) return {.scale = 1.0, .offsetX = width / 2.0, .offsetY = height / 2.0};
  const auto [minX, maxX] = std::ranges::minmax(points | std::views::transform(&TopDownPoint::x));
  const auto [minZ, maxZ] = std::ranges::minmax(points | std::views::transform(&TopDownPoint::z));
  const double availW = std::max(1.0, width - 2.0 * static_cast<double>(margin));
  const double availH = std::max(1.0, height - 2.0 * static_cast<double>(margin));
  const double spanX = maxX - minX;
  const double spanZ = maxZ - minZ;
  constexpr double kMinSpan = 1e-6;
  constexpr double kUnlimited = std::numeric_limits<double>::infinity();
  const double fitScale =
      std::min(spanX > kMinSpan ? availW / spanX : kUnlimited, spanZ > kMinSpan ? availH / spanZ : kUnlimited);
  const double scale = std::isinf(fitScale) ? 1.0 : fitScale;  // a single point: any scale
  const double centerX = (minX + maxX) / 2.0;
  const double centerZ = (minZ + maxZ) / 2.0;
  return {.scale = scale, .offsetX = width / 2.0 - centerX * scale, .offsetY = height / 2.0 + centerZ * scale};
}

}  // namespace orb::viewer

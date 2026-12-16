#pragma once

#include "viewer/stats_history.hpp"

#include <array>
#include <cstdint>

/// One colour per meaning across every viewer panel (3D map, top-down trajectory, image overlay, plots, status bar),
/// plus the health thresholds that turn a number green, amber or red. GL- and ImGui-free so it can be unit tested.
namespace orb::viewer::theme {

using Rgba8 = std::array<std::uint8_t, 4>;

// Semantic colours.
inline constexpr Rgba8 kEstimate = {255, 160, 0, 255};         ///< Estimated trajectory and keyframes (orange).
inline constexpr Rgba8 kGroundTruth = {0, 200, 255, 255};      ///< Ground-truth trajectory (cyan).
inline constexpr Rgba8 kCurrentPose = {255, 60, 60, 255};      ///< Current camera (red).
inline constexpr Rgba8 kProjectedPoint = {230, 80, 230, 255};  ///< Map points projected into the image (magenta).
inline constexpr Rgba8 kMapPoint = {200, 200, 200, 255};       ///< Map points in the 3D view (light grey).
inline constexpr Rgba8 kGrid = {70, 70, 80, 255};              ///< Floor grid in the 3D view.

// Health colours.
inline constexpr Rgba8 kGood = {80, 200, 120, 255};   ///< Green.
inline constexpr Rgba8 kWarn = {240, 180, 40, 255};   ///< Amber.
inline constexpr Rgba8 kBad = {230, 70, 70, 255};     ///< Red.
inline constexpr Rgba8 kIdle = {140, 140, 150, 255};  ///< Grey (not initialized, no data).

enum class Health : std::uint8_t { good, warn, bad, idle };

[[nodiscard]] constexpr Rgba8 healthColour(Health h) {
  switch (h) {
    case Health::good:
      return kGood;
    case Health::warn:
      return kWarn;
    case Health::bad:
      return kBad;
    case Health::idle:
      break;
  }
  return kIdle;
}

// Thresholds. ORB-SLAM2 calls a frame lost below 30 pose inliers (50 just after relocalization).
inline constexpr int kInliersBad = 30;
inline constexpr int kInliersWarn = 100;
inline constexpr double kSensorRateHz = 20.0;                     ///< EuRoC cameras.
inline constexpr double kFrameBudgetMs = 1000.0 / kSensorRateHz;  ///< Real-time budget per frame (50 ms).
inline constexpr double kFrameWarnMs = kFrameBudgetMs;            ///< Slower than real time from here.
inline constexpr double kFrameBadMs = 2.0 * kFrameBudgetMs;

[[nodiscard]] constexpr Health inlierHealth(int inliers) {
  if (inliers < kInliersBad) return Health::bad;
  if (inliers < kInliersWarn) return Health::warn;
  return Health::good;
}

[[nodiscard]] constexpr Health frameTimeHealth(double frameMs) {
  if (frameMs > kFrameBadMs) return Health::bad;
  if (frameMs > kFrameWarnMs) return Health::warn;
  return Health::good;
}

[[nodiscard]] constexpr Health statusHealth(TrackStatus s) {
  switch (s) {
    case TrackStatus::ok:
      return Health::good;
    case TrackStatus::lost:
      return Health::bad;
    case TrackStatus::notInitialized:
      break;
  }
  return Health::idle;
}

[[nodiscard]] constexpr const char* statusLabel(TrackStatus s) {
  switch (s) {
    case TrackStatus::ok:
      return "TRACKING OK";
    case TrackStatus::lost:
      return "LOST";
    case TrackStatus::notInitialized:
      break;
  }
  return "NOT INITIALIZED";
}

}  // namespace orb::viewer::theme

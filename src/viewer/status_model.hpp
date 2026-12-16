#pragma once

#include "viewer/event_log.hpp"
#include "viewer/stats_history.hpp"
#include "viewer/theme.hpp"

#include <cstddef>
#include <format>
#include <optional>
#include <string>
#include <vector>

/// The numbers behind the status bar: smoothed processing rate, a lookup of the stats of the frame on screen, and
/// text formatting. No GL or ImGui, so it is unit tested.
namespace orb::viewer {

/// Exponentially smoothed time per frame, shown as frames per second and as a multiple of real time.
class RateMeter final {
 public:
  explicit RateMeter(double alpha = 0.1) : alpha_(alpha) {}

  /// `frameMs` = buildFrame + track time of one frame. Non-positive values are ignored.
  void add(double frameMs) {
    if (frameMs <= 0.0) return;
    smoothMs_ = smoothMs_ ? *smoothMs_ + alpha_ * (frameMs - *smoothMs_) : frameMs;
  }

  [[nodiscard]] bool valid() const { return smoothMs_.has_value(); }
  [[nodiscard]] double smoothMs() const { return smoothMs_.value_or(0.0); }
  [[nodiscard]] double fps() const { return smoothMs_ ? 1000.0 / *smoothMs_ : 0.0; }
  /// 1 = exactly as fast as the sensor (20 Hz), 0.5 = twice too slow.
  [[nodiscard]] double realTimeFactor() const { return fps() / theme::kSensorRateHz; }

 private:
  double alpha_;
  std::optional<double> smoothMs_;
};

/// The newest `FrameStats` by frame index, so the status bar can show the numbers of the frame that is on screen
/// even when the worker is already a few frames ahead.
class FrameStatsCache final {
 public:
  explicit FrameStatsCache(std::size_t capacity = 1024) : slots_(capacity > 0 ? capacity : 1) {}

  void add(const FrameStats& s) {
    slots_[s.frameIndex % slots_.size()] = s;
    latest_ = s;
  }

  /// The stats of frame `frameIndex`, or nullptr when it was never added or has been overwritten.
  [[nodiscard]] const FrameStats* find(std::size_t frameIndex) const {
    const auto& slot = slots_[frameIndex % slots_.size()];
    return slot && slot->frameIndex == frameIndex ? &*slot : nullptr;
  }

  [[nodiscard]] const FrameStats* latest() const { return latest_ ? &*latest_ : nullptr; }

 private:
  std::vector<std::optional<FrameStats>> slots_;
  std::optional<FrameStats> latest_;
};

/// Everything the status bar, the Events panel and the progress ticks are built from. Fed once per `FrameStats`.
struct StatusModel final {
  void feed(const FrameStats& s) {
    log.feed(s);
    rate.add(s.buildMs + s.trackMs);
    cache.add(s);
  }

  EventLog log;
  RateMeter rate;
  FrameStatsCache cache;
};

/// "127.9 s".
[[nodiscard]] inline std::string formatSeconds(double seconds) { return std::format("{:.1f} s", seconds); }

/// "14.5 fps (0.73x real time)".
[[nodiscard]] inline std::string formatRate(const RateMeter& rate) {
  return std::format("{:.1f} fps ({:.2f}x real time)", rate.fps(), rate.realTimeFactor());
}

/// Fraction of the sequence done, 0 .. 1 (frame `index` of `count`, both 0-based / counts).
[[nodiscard]] inline float progressFraction(std::size_t index, std::size_t count) {
  return count == 0 ? 0.0F : static_cast<float>(index + 1) / static_cast<float>(count);
}

}  // namespace orb::viewer

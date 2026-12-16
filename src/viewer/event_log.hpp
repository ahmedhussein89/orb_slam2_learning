#pragma once

#include "viewer/stats_history.hpp"

#include <cstddef>
#include <cstdint>
#include <optional>
#include <ranges>
#include <vector>

namespace orb::viewer {

/// What changed in the tracker state. No GL or ImGui here, so it is unit tested.
enum class EventKind : std::uint8_t { initialized, lost, recovered };

/// Bit of `kind` in a filter mask (`kAllEvents` passes every kind).
[[nodiscard]] constexpr unsigned eventBit(EventKind kind) { return 1U << static_cast<unsigned>(kind); }
inline constexpr unsigned kAllEvents =
    eventBit(EventKind::initialized) | eventBit(EventKind::lost) | eventBit(EventKind::recovered);

/// One state transition.
struct TrackEvent final {
  EventKind kind = EventKind::initialized;
  std::size_t frameIndex = 0;
  double seconds = 0.0;        ///< Since the first frame of the sequence.
  std::size_t lostFrames = 0;  ///< `recovered`: how many frames in a row were lost.
};

/// A run of lost frames. `last` grows while `open` (still lost).
struct LostSpan final {
  std::size_t first = 0;
  std::size_t last = 0;
  bool open = false;
};

/// Records the transitions (initialized, lost, recovered) seen in the per-frame stats, and the lost spans for the
/// progress bar. Feed it every `FrameStats` once, in order.
class EventLog final {
 public:
  /// Nominal frame period [ns] used to find the sequence start when the first frame seen is not frame 0.
  static constexpr std::int64_t kFramePeriodNs = 50'000'000;  ///< 20 Hz EuRoC cameras.

  /// Fixes the time origin from the first frame seen (later calls change nothing). Seconds are counted from the
  /// timestamp of frame 0; a first frame with a larger index is moved back by the nominal period.
  void noteFrame(std::size_t frameIndex, std::int64_t timestampNs) {
    if (origin_) return;
    origin_ = timestampNs - static_cast<std::int64_t>(frameIndex) * kFramePeriodNs;
  }

  /// Seconds since the first frame; 0 while no frame was seen.
  [[nodiscard]] double secondsAt(std::int64_t timestampNs) const {
    return origin_ ? static_cast<double>(timestampNs - *origin_) * 1e-9 : 0.0;
  }

  void feed(const FrameStats& s) {
    noteFrame(s.frameIndex, s.timestampNs);
    statsSeen_ = true;
    const double seconds = secondsAt(s.timestampNs);
    switch (s.status) {
      case TrackStatus::lost:
        if (previous_ != TrackStatus::lost) {
          events_.push_back({.kind = EventKind::lost, .frameIndex = s.frameIndex, .seconds = seconds});
          spans_.push_back({.first = s.frameIndex, .last = s.frameIndex, .open = true});
        } else if (!spans_.empty()) {
          spans_.back().last = s.frameIndex;
        }
        break;
      case TrackStatus::ok:
        if (previous_ == TrackStatus::lost) {
          const std::size_t lostFrames = closeSpan();
          events_.push_back(
              {.kind = EventKind::recovered, .frameIndex = s.frameIndex, .seconds = seconds, .lostFrames = lostFrames});
        } else if (previous_ == TrackStatus::notInitialized) {
          events_.push_back({.kind = EventKind::initialized, .frameIndex = s.frameIndex, .seconds = seconds});
        }
        break;
      case TrackStatus::notInitialized:
        if (previous_ == TrackStatus::lost) closeSpan();
        break;
    }
    previous_ = s.status;
  }

  /// Oldest first.
  [[nodiscard]] const std::vector<TrackEvent>& events() const { return events_; }
  [[nodiscard]] const std::vector<LostSpan>& lostSpans() const { return spans_; }

  /// True once any `FrameStats` arrived (the app ran with --track).
  [[nodiscard]] bool statsSeen() const { return statsSeen_; }

  /// The lost span that contains `frameIndex`, if any.
  [[nodiscard]] std::optional<LostSpan> spanAt(std::size_t frameIndex) const {
    for (const LostSpan& span : spans_) {
      if (frameIndex >= span.first && frameIndex <= span.last) return span;
    }
    return std::nullopt;
  }

  /// The events whose kind is in `mask`, newest first.
  [[nodiscard]] std::vector<TrackEvent> newestFirst(unsigned mask = kAllEvents) const {
    std::vector<TrackEvent> out;
    for (const TrackEvent& e : events_ | std::views::reverse) {
      if ((eventBit(e.kind) & mask) != 0U) out.push_back(e);
    }
    return out;
  }

 private:
  /// Closes the newest span and returns its length in frames.
  std::size_t closeSpan() {
    if (spans_.empty()) return 0;
    spans_.back().open = false;
    return spans_.back().last - spans_.back().first + 1;
  }

  std::optional<std::int64_t> origin_;  ///< Timestamp of frame 0 [ns].
  TrackStatus previous_ = TrackStatus::notInitialized;
  bool statsSeen_ = false;
  std::vector<TrackEvent> events_;
  std::vector<LostSpan> spans_;
};

}  // namespace orb::viewer

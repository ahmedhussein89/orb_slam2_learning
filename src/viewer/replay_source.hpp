#pragma once

#include "viewer/stats_history.hpp"

#include <sophus/se3.hpp>

#include <algorithm>
#include <cstddef>
#include <utility>
#include <vector>

namespace orb::viewer {

/// What a recorded session keeps of one frame, as the viewer needs it. No images: they are not recorded.
struct ReplayFrame final {
  FrameStats stats;       ///< Numbers of the frame; `lostCount` is cumulative.
  bool tracked = false;   ///< The frame has a pose (state ok).
  Sophus::SE3d pose;      ///< T_W_C of the frame; meaningful only when `tracked`.
  bool keyFrame = false;  ///< The frame became a keyframe.
};

/// Cursor over the recorded frames of a session: seek in both directions, clamped at both ends, plus a play clock.
/// It computes nothing about the SLAM; no GL or ImGui, so it is unit tested. One owner (the window thread).
class ReplaySource final {
 public:
  explicit ReplaySource(std::vector<ReplayFrame> frames) : frames_(std::move(frames)) {}

  [[nodiscard]] std::size_t count() const { return frames_.size(); }
  [[nodiscard]] bool empty() const { return frames_.empty(); }
  [[nodiscard]] std::size_t index() const { return index_; }

  /// Record `i`. @pre `i < count()`.
  [[nodiscard]] const ReplayFrame& at(std::size_t i) const { return frames_[i]; }
  /// The record at the cursor. @pre `!empty()`.
  [[nodiscard]] const ReplayFrame& current() const { return frames_[index_]; }

  /// Moves the cursor to frame `i`, clamped to the last frame. Returns the new index.
  std::size_t seek(std::size_t i) {
    index_ = frames_.empty() ? 0 : std::min(i, frames_.size() - 1);
    return index_;
  }

  /// Moves the cursor by `delta` frames (negative = backwards), clamped to the first and the last frame.
  std::size_t step(std::ptrdiff_t delta) {
    if (delta < 0) {
      const auto back = static_cast<std::size_t>(-(delta + 1)) + 1;  // |delta| without overflow
      return seek(back > index_ ? 0 : index_ - back);
    }
    const auto forward = static_cast<std::size_t>(delta);
    return seek(forward > frames_.size() ? frames_.size() : index_ + forward);
  }

  [[nodiscard]] bool playing() const { return playing_; }
  void setPlaying(bool on) {
    playing_ = on && index_ + 1 < frames_.size();
    carry_ = 0.0;
  }
  void togglePlaying() {
    if (!playing_ && index_ + 1 >= frames_.size()) seek(0);  // play at the end restarts
    setPlaying(!playing_);
  }

  /// Frames per second while playing; zero or less is ignored.
  [[nodiscard]] double fps() const { return fps_; }
  void setFps(double framesPerSecond) {
    if (framesPerSecond > 0.0) fps_ = framesPerSecond;
  }

  /// Advances the cursor by the time elapsed while playing. Stops playing on the last frame. Returns true if the
  /// cursor moved.
  bool advance(double dtSeconds) {
    if (!playing_) return false;
    carry_ += dtSeconds * fps_;
    const auto whole = static_cast<std::size_t>(carry_);
    carry_ -= static_cast<double>(whole);
    const std::size_t before = index_;
    seek(index_ + whole);
    if (index_ + 1 >= frames_.size()) setPlaying(false);
    return index_ != before;
  }

 private:
  std::vector<ReplayFrame> frames_;
  std::size_t index_ = 0;
  bool playing_ = false;
  double fps_ = 20.0;  ///< The EuRoC camera rate.
  double carry_ = 0.0;
};

}  // namespace orb::viewer

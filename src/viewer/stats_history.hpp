#pragma once

#include <algorithm>
#include <cstddef>
#include <vector>

namespace orb::viewer {

/// Fixed-capacity history: the newest `capacity` values, oldest overwritten. No GL or ImGui here, so it is unit
/// tested. `raw()` and `offset()` match the `values` / `values_offset` arguments of `ImGui::PlotLines`.
class RingBuffer final {
 public:
  explicit RingBuffer(std::size_t capacity = 300) : data_(std::max<std::size_t>(capacity, 1), 0.0F) {}

  void push(float value) {
    data_[head_] = value;
    head_ = (head_ + 1) % data_.size();
    size_ = std::min(size_ + 1, data_.size());
  }

  [[nodiscard]] std::size_t size() const { return size_; }
  [[nodiscard]] std::size_t capacity() const { return data_.size(); }
  [[nodiscard]] bool empty() const { return size_ == 0; }

  /// Value `i` counted from the oldest kept one (0) to the newest (`size() - 1`).
  [[nodiscard]] float at(std::size_t i) const { return data_[(oldest() + i) % data_.size()]; }
  [[nodiscard]] float latest() const { return empty() ? 0.0F : data_[(head_ + data_.size() - 1) % data_.size()]; }

  /// The storage and the index of the oldest kept value. While not full the oldest is index 0 and only `size()`
  /// values are valid.
  [[nodiscard]] const float* raw() const { return data_.data(); }
  [[nodiscard]] std::size_t offset() const { return oldest(); }

  [[nodiscard]] float maxValue() const {
    return empty() ? 0.0F : *std::max_element(data_.begin(), data_.begin() + static_cast<std::ptrdiff_t>(size_));
  }

 private:
  [[nodiscard]] std::size_t oldest() const { return size_ < data_.size() ? 0 : head_; }

  std::vector<float> data_;
  std::size_t head_ = 0;  ///< Next write position.
  std::size_t size_ = 0;
};

/// The per-frame numbers the app already has. Plain data for the `EventQueue` (every frame, none lost).
struct FrameStats final {
  int keypoints = 0;
  int stereoMatches = 0;
  int mapMatches = 0;  ///< Tracked map points (matches to the map).
  int inliers = 0;
  double buildMs = 0.0;
  double trackMs = 0.0;
};

/// One ring per plotted series.
struct StatsHistory final {
  explicit StatsHistory(std::size_t capacity = 300)
      : keypoints(capacity),
        stereoMatches(capacity),
        mapMatches(capacity),
        inliers(capacity),
        buildMs(capacity),
        trackMs(capacity),
        frameMs(capacity) {}

  void add(const FrameStats& s) {
    keypoints.push(static_cast<float>(s.keypoints));
    stereoMatches.push(static_cast<float>(s.stereoMatches));
    mapMatches.push(static_cast<float>(s.mapMatches));
    inliers.push(static_cast<float>(s.inliers));
    buildMs.push(static_cast<float>(s.buildMs));
    trackMs.push(static_cast<float>(s.trackMs));
    frameMs.push(static_cast<float>(s.buildMs + s.trackMs));
  }

  RingBuffer keypoints;
  RingBuffer stereoMatches;
  RingBuffer mapMatches;
  RingBuffer inliers;
  RingBuffer buildMs;
  RingBuffer trackMs;
  RingBuffer frameMs;
};

}  // namespace orb::viewer

#pragma once

#include <algorithm>
#include <cstddef>
#include <cstdint>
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
  [[nodiscard]] float minValue() const {
    return empty() ? 0.0F : *std::min_element(data_.begin(), data_.begin() + static_cast<std::ptrdiff_t>(size_));
  }
  /// Mean of the kept values (0 when empty).
  [[nodiscard]] float averageValue() const {
    if (empty()) return 0.0F;
    double sum = 0.0;
    for (std::size_t i = 0; i < size_; ++i) sum += static_cast<double>(data_[i]);
    return static_cast<float>(sum / static_cast<double>(size_));
  }

 private:
  [[nodiscard]] std::size_t oldest() const { return size_ < data_.size() ? 0 : head_; }

  std::vector<float> data_;
  std::size_t head_ = 0;  ///< Next write position.
  std::size_t size_ = 0;
};

/// Tracker state as the viewer sees it. A viewer copy of `orb::TrackingState`, so the viewer does not depend on
/// `src/tracking`.
enum class TrackStatus : std::uint8_t { notInitialized, ok, lost };

/// The per-frame numbers the app already has. Plain data for the `EventQueue` (every frame, none lost).
struct FrameStats final {
  std::size_t frameIndex = 0;    ///< 0-based index of the frame in the sequence.
  std::int64_t timestampNs = 0;  ///< EuRoC timestamp [ns].
  TrackStatus status = TrackStatus::notInitialized;
  int lostCount = 0;  ///< Frames not tracked so far (cumulative).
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
        frameMs(capacity),
        status(capacity) {}

  void add(const FrameStats& s) {
    keypoints.push(static_cast<float>(s.keypoints));
    stereoMatches.push(static_cast<float>(s.stereoMatches));
    mapMatches.push(static_cast<float>(s.mapMatches));
    inliers.push(static_cast<float>(s.inliers));
    buildMs.push(static_cast<float>(s.buildMs));
    trackMs.push(static_cast<float>(s.trackMs));
    frameMs.push(static_cast<float>(s.buildMs + s.trackMs));
    status.push(static_cast<float>(static_cast<int>(s.status)));
  }

  /// Tracker status of the frame `i` counted from the oldest kept one (same indexing as `RingBuffer::at`).
  [[nodiscard]] TrackStatus statusAt(std::size_t i) const {
    const auto value = static_cast<int>(status.at(i));
    if (value == static_cast<int>(TrackStatus::ok)) return TrackStatus::ok;
    if (value == static_cast<int>(TrackStatus::lost)) return TrackStatus::lost;
    return TrackStatus::notInitialized;
  }

  RingBuffer keypoints;
  RingBuffer stereoMatches;
  RingBuffer mapMatches;
  RingBuffer inliers;
  RingBuffer buildMs;
  RingBuffer trackMs;
  RingBuffer frameMs;
  RingBuffer status;  ///< `TrackStatus` per frame as a number; read it with `statusAt`.
};

}  // namespace orb::viewer

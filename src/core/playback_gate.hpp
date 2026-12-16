#pragma once

#include <chrono>
#include <condition_variable>
#include <mutex>
#include <stop_token>

namespace orb {

/// Run / pause / step / speed control between a UI thread and one worker that processes frames.
///
/// The worker calls `waitForNext(stop)` between two frames. The UI thread calls play/pause/step/setSpeed from any
/// thread. The wait blocks on a condition variable (no spinning) and a stop request wakes it. The gate knows nothing
/// about SLAM and lives outside it: the worker decides where in its loop it waits.
class PlaybackGate {
 public:
  using Clock = std::chrono::steady_clock;

  /// What the UI shows.
  struct State final {
    bool playing = false;
    double speed = 0.0;  ///< Frame rate cap in frames per second, 0 = unlimited.
    bool finished = false;
  };

  explicit PlaybackGate(bool playing = false) { data_.playing = playing; }

  void play() {
    set([](Data& d) {
      d.playing = true;
      d.steps = 0;
    });
  }
  void pause() {
    set([](Data& d) { d.playing = false; });
  }
  void toggle() {
    set([](Data& d) {
      d.playing = !d.playing;
      d.steps = 0;
    });
  }

  /// While paused: lets exactly one more `waitForNext` return true. Ignored while playing.
  void step() {
    set([](Data& d) {
      if (!d.playing) ++d.steps;
    });
  }

  /// Frame rate cap while playing. Zero or less = unlimited. Does not affect single steps.
  void setSpeed(double framesPerSecond) {
    set([framesPerSecond](Data& d) { d.speed = framesPerSecond > 0.0 ? framesPerSecond : 0.0; });
  }

  /// The worker has no more frames (done or failed). Only changes what `state()` reports.
  void finish() {
    set([](Data& d) { d.finished = true; });
  }

  [[nodiscard]] State state() const {
    std::scoped_lock lock(mutex_);
    return {.playing = data_.playing, .speed = data_.speed, .finished = data_.finished};
  }

  /// Worker side. Blocks while paused until `play()` or `step()` (a step is consumed here), then, while playing, until
  /// the frame rate cap allows the next frame. Returns false when `stop` was requested (the caller leaves its loop).
  [[nodiscard]] bool waitForNext(const std::stop_token& stop) {
    std::unique_lock lock(mutex_);
    for (;;) {
      if (stop.stop_requested()) return false;  // also while playing: the wait below returns at once then
      if (!cv_.wait(lock, stop, [this] { return data_.playing || data_.steps > 0; })) return false;
      if (!data_.playing) {
        --data_.steps;
        return release();
      }
      if (data_.speed <= 0.0) return release();
      const double speed = data_.speed;
      const auto due =
          lastRelease_ + std::chrono::duration_cast<Clock::duration>(std::chrono::duration<double>(1.0 / speed));
      if (Clock::now() >= due) return release();
      // Sleep until due, but wake for a pause, a speed change or a stop; the loop then re-evaluates.
      cv_.wait_until(lock, stop, due, [this, speed] { return !data_.playing || data_.speed != speed; });
      if (stop.stop_requested()) return false;
    }
  }

 private:
  struct Data final {
    bool playing = false;
    double speed = 0.0;
    bool finished = false;
    int steps = 0;  ///< Pending single steps (only while paused).
  };

  template <class F>
  void set(F&& change) {
    {
      std::scoped_lock lock(mutex_);
      std::forward<F>(change)(data_);
    }
    cv_.notify_all();
  }

  bool release() {
    lastRelease_ = Clock::now();
    return true;
  }

  mutable std::mutex mutex_;
  std::condition_variable_any cv_;
  Data data_;
  Clock::time_point lastRelease_{
      Clock::duration::zero()};  ///< When the worker was last let through (the speed cap counts from here).
};

}  // namespace orb

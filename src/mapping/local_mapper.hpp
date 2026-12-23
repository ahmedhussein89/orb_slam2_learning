/// @file
/// The local mapping worker (Phase 7): a `std::jthread` that takes keyframes from a queue and runs `processKeyFrame`
/// on each, in order. Tracking talks to it through three calls: `insertKeyFrame` (queue + abort the running BA),
/// `acceptKeyFrames` (the original's `AcceptKeyFrames`: true while the worker is idle) and `queueSize`.
///
/// Locking: the worker owns no map lock. `processKeyFrame` takes the map's one `std::shared_mutex` (through
/// `SharedMap`) for each read and apply and computes with no lock held (docs/architecture.md, sections 4 and 7). The
/// only mutex here guards the queue and the idle flags, and is never held while the map lock is.
#pragma once

#include "map/map.hpp"
#include "mapping/local_mapping.hpp"

#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <deque>
#include <functional>
#include <mutex>
#include <stop_token>
#include <thread>

namespace orb {

/// One local mapping step for a keyframe. The default is `processKeyFrame`; tests pass a fake one.
using LocalMappingStep =
    std::function<LocalMappingStats(SharedMap&, KeyFrameId, const LocalMappingParams&, std::stop_token)>;

/// Local mapping on its own thread. The thread starts in the constructor and is stopped and joined in the destructor:
/// keyframes still queued are dropped, and a running BA is cancelled through its stop token.
///
/// Cancellation of BA: each keyframe is processed with its own stop token. It fires when (a) a newer keyframe is
/// inserted while this one runs (`insertKeyFrame`, `interruptBa`), (b) more keyframes were already waiting when this
/// one was taken (the original runs BA only when the queue is empty), or (c) the worker is stopped. The token is also
/// the backlog signal of `processKeyFrame`: once it fired, fusion, BA and keyframe culling are skipped. A BA that is
/// interrupted mid-solve still writes back its partial result, as in the original.
class LocalMapper final {
 public:
  /// @param map Shared with tracking; must outlive the mapper.
  /// @param params Stage switches and settings of every keyframe.
  /// @param step What runs for one keyframe; null = `processKeyFrame`.
  explicit LocalMapper(SharedMap& map, LocalMappingParams params = {}, LocalMappingStep step = {});
  ~LocalMapper() = default;  // jthread: request_stop, join

  LocalMapper(const LocalMapper&) = delete;
  LocalMapper& operator=(const LocalMapper&) = delete;
  LocalMapper(LocalMapper&&) = delete;
  LocalMapper& operator=(LocalMapper&&) = delete;

  /// Queues `keyFrame` (processed in insertion order) and aborts the BA of the keyframe being processed. Any thread.
  void insertKeyFrame(KeyFrameId keyFrame);

  /// True if the worker is idle: nothing queued and nothing being processed (the original's `AcceptKeyFrames`).
  [[nodiscard]] bool acceptKeyFrames() const;

  /// Keyframes waiting, not counting the one being processed.
  [[nodiscard]] std::size_t queueSize() const;

  /// Aborts the BA of the keyframe being processed, if any (the original's `InterruptBA`). Keeps the queue.
  void interruptBa();

  /// Blocks until the queue is empty and the worker is idle, or `stopToken` fires. True if idle.
  bool waitIdle(const std::stop_token& stopToken = {}) const;

  /// Keyframes fully processed so far (cancelled BA included).
  [[nodiscard]] std::uint64_t processed() const;

 private:
  void run(const std::stop_token& stopToken);

  SharedMap& sharedMap;
  LocalMappingParams settings;
  LocalMappingStep step;

  mutable std::mutex mutex;
  mutable std::condition_variable_any wake;  ///< Worker: queue not empty. Waiters: idle.
  std::deque<KeyFrameId> queue;
  std::stop_source currentBa;  ///< Stop source of the keyframe being processed (no state when idle).
  bool busy = false;
  std::uint64_t processedCount = 0;

  std::jthread worker;  // last: starts in the constructor, joins first in the destructor
};

}  // namespace orb

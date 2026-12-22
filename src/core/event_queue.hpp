#pragma once

#include "core/safec.hpp"

#include <mutex>
#include <utility>
#include <vector>

namespace orb {

/// Lossless hand-off of events (not "latest value": for that use SnapshotBuffer). Any thread pushes; the consumer
/// takes everything pushed so far in order. Items are moved, so no one shares them after the push.
template <class T>
class EventQueue {
 public:
  void push(T item) {
    std::scoped_lock lock(mutex_);
    items_.push_back(std::move(item));
  }

  /// Takes all queued items, oldest first. Empty if there are none.
  ORB_UNSAFE [[nodiscard]] std::vector<T> drain() {
    std::vector<T> out;
    std::scoped_lock lock(mutex_);
    out.swap(items_);
    return out;
  }

 private:
  std::mutex mutex_;
  std::vector<T> items_{};
};

}  // namespace orb

#pragma once

#include "core/safec.hpp"

#include <cstdint>
#include <memory>
#include <mutex>
#include <utility>

namespace orb {

/// Latest-value mailbox between one or more producers and readers. publish() swaps a shared_ptr under a mutex;
/// readers copy the pointer under the same mutex and then use it without holding any lock.
/// If T has a `version` member it is set to the new version on publish.
template <class T>
class SnapshotBuffer {
 public:
  /// Publishes a new snapshot and returns its version (starts at 1).
  ORB_UNSAFE std::uint64_t publish(T value) {
    auto next = std::make_shared<T>(std::move(value));
    std::shared_ptr<const T> old;  // released outside the lock
    std::uint64_t v = 0;
    {
      std::scoped_lock lock(mutex_);
      v = ++version_;
      if constexpr (requires { next->version = v; }) {
        next->version = v;
      }
      old = std::exchange(latest_, std::shared_ptr<const T>(std::move(next)));
    }
    return v;
  }

  /// Returns the newest snapshot, or null if nothing was published yet.
  ORB_UNSAFE [[nodiscard]] std::shared_ptr<const T> latest() const {
    std::scoped_lock lock(mutex_);
    return latest_;
  }

  /// Version of the newest snapshot, 0 if none.
  ORB_UNSAFE [[nodiscard]] std::uint64_t version() const {
    std::scoped_lock lock(mutex_);
    return version_;
  }

 private:
  mutable std::mutex mutex_;
  std::shared_ptr<const T> latest_;
  std::uint64_t version_ = 0;
};

}  // namespace orb

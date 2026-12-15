#pragma once

#include <chrono>
#include <thread>

namespace orb::test {

/// Polls `predicate` until it is true or `timeout` passes. Returns the last value of the predicate.
template <class Predicate>
bool waitUntil(Predicate predicate, std::chrono::milliseconds timeout = std::chrono::seconds(10)) {
  const auto deadline = std::chrono::steady_clock::now() + timeout;
  while (!predicate()) {
    if (std::chrono::steady_clock::now() >= deadline) return false;
    std::this_thread::sleep_for(std::chrono::milliseconds(1));
  }
  return true;
}

/// Time to let a thread that should stay blocked show that it is not (a negative check, so only as long as needed).
inline void settle() { std::this_thread::sleep_for(std::chrono::milliseconds(60)); }

}  // namespace orb::test

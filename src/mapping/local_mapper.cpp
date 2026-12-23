#include "mapping/local_mapper.hpp"

#include "map/keyframe.hpp"
#include "map/map.hpp"
#include "mapping/local_mapping.hpp"

#include <cstddef>
#include <cstdint>
#include <mutex>
#include <stop_token>
#include <utility>

namespace orb {

LocalMapper::LocalMapper(SharedMap& map, LocalMappingParams params, LocalMappingStep stepFunction)
    : sharedMap(map),
      settings(std::move(params)),
      step(stepFunction ? std::move(stepFunction) : LocalMappingStep(processKeyFrame)),
      worker([this](const std::stop_token& stopToken) { run(stopToken); }) {}

void LocalMapper::insertKeyFrame(KeyFrameId keyFrame) {
  {
    const std::scoped_lock lock(mutex);
    queue.push_back(keyFrame);
    currentBa.request_stop();  // no-op without a running keyframe
  }
  wake.notify_all();
}

bool LocalMapper::acceptKeyFrames() const {
  const std::scoped_lock lock(mutex);
  return queue.empty() && !busy;
}

std::size_t LocalMapper::queueSize() const {
  const std::scoped_lock lock(mutex);
  return queue.size();
}

void LocalMapper::interruptBa() {
  const std::scoped_lock lock(mutex);
  currentBa.request_stop();
}

bool LocalMapper::waitIdle(const std::stop_token& stopToken) const {
  std::unique_lock lock(mutex);
  return wake.wait(lock, stopToken, [this] { return queue.empty() && !busy; });
}

std::uint64_t LocalMapper::processed() const {
  const std::scoped_lock lock(mutex);
  return processedCount;
}

void LocalMapper::run(const std::stop_token& stopToken) {
  while (true) {
    KeyFrameId keyFrame;
    std::stop_source baStop;
    {
      std::unique_lock lock(mutex);
      // The wait also returns true when the queue is not empty and a stop was requested: shutdown drops the queue.
      if (!wake.wait(lock, stopToken, [this] { return !queue.empty(); }) || stopToken.stop_requested()) {
        return;
      }
      keyFrame = queue.front();
      queue.pop_front();
      busy = true;
      if (!queue.empty()) {
        baStop.request_stop();  // a newer keyframe is already waiting: skip this BA
      }
      currentBa = baStop;
    }
    {
      // Stopping the worker cancels the running BA too.
      const std::stop_callback propagate(stopToken, [&baStop] { baStop.request_stop(); });
      step(sharedMap, keyFrame, settings, baStop.get_token());
    }
    {
      const std::scoped_lock lock(mutex);
      busy = false;
      currentBa = std::stop_source(std::nostopstate);
      ++processedCount;
    }
    wake.notify_all();  // waitIdle
  }
}

}  // namespace orb

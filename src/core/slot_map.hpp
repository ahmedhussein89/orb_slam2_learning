/// @file
/// Generic slot map ("arena") with generational IDs (docs/architecture.md, section 4).
///
/// One array of slots per object type. An ID is {index, generation}: `index` picks the slot, `generation` counts how
/// often that slot was freed. Erasing an object frees its slot and bumps the generation, so an old ID no longer
/// matches and its lookup fails cleanly (nullptr) instead of reaching a freed or reused object. A stale ID is the
/// "bad" flag.
#pragma once

#include "core/safec.hpp"

#include <compare>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <optional>
#include <utility>
#include <vector>

namespace orb {

/// Generational ID of an object of type `T` in a `SlotMap<T>`. `T` is only a tag (it may be incomplete): IDs of
/// different object types are different types and do not convert into each other. A default-constructed ID is invalid
/// and never matches a live object.
template <class T>
struct SlotId final {
  static constexpr std::uint32_t kInvalidIndex = std::numeric_limits<std::uint32_t>::max();

  std::uint32_t index = kInvalidIndex;  ///< Slot position in the arena.
  std::uint32_t generation = 0;         ///< Value of the slot's generation when the ID was issued.

  /// True if the ID was ever issued (it may still be stale: only the slot map can tell).
  [[nodiscard]] constexpr bool valid() const { return index != kInvalidIndex; }

  /// Ordering by (index, generation): only for sorting and deduplication. It is not creation order (slots are
  /// reused); use the objects' creation serial for that.
  constexpr auto operator<=>(const SlotId&) const = default;
};

/// Owns objects of type `T` in slots addressed by `SlotId<T>`. Deterministic: freed slots are reused last-in
/// first-out, and iteration visits the live objects in slot index order. Not thread safe (the owner locks).
template <class T>
class SlotMap final {
 public:
  using Id = SlotId<T>;

  /// Stores `value` and returns its ID. Reuses the most recently freed slot, if any.
  /// @param value Object to move into the arena.
  /// @return ID of the new object. Invalidates no other ID.
  Id insert(T value) {
    if (!freeSlots.empty()) {
      const std::uint32_t index = freeSlots.back();
      freeSlots.pop_back();
      Slot& slot = slots[index];
      slot.value.emplace(std::move(value));
      ++liveCount;
      return {.index = index, .generation = slot.generation};
    }
    const auto index = static_cast<std::uint32_t>(slots.size());
    slots.push_back({.value = std::move(value), .generation = 0});
    ++liveCount;
    return {.index = index, .generation = 0};
  }

  /// Destroys the object of `slotId` and bumps the generation of its slot. Returns false (and does nothing) for a stale
  /// or invalid ID. A slot whose generation reaches `kRetired` is never reused (no ID can ever match it again).
  /// @param slotId ID of the object to destroy.
  /// @return True if an object was erased.
  bool erase(Id slotId) {
    Slot* slot = liveSlot(slotId);
    if (slot == nullptr) {
      return false;
    }
    release(slotId.index);
    return true;
  }

  /// The object of `slotId`, or nullptr if the ID is stale or invalid.
  /// @note The pointer is valid only until the next `insert`, `erase` or `clear` (the slots may be reallocated).
  ORB_UNSAFE [[nodiscard]] T* get(Id slotId) ORB_LIFETIMEBOUND {
    Slot* slot = liveSlot(slotId);
    if (slot == nullptr || !slot->value) {
      return nullptr;
    }
    return &*slot->value;
  }
  ORB_UNSAFE [[nodiscard]] const T* get(Id slotId) const ORB_LIFETIMEBOUND {
    const Slot* slot = liveSlot(slotId);
    if (slot == nullptr || !slot->value) {
      return nullptr;
    }
    return &*slot->value;
  }
  /// True if `slotId` names a live object.
  [[nodiscard]] bool contains(Id slotId) const { return liveSlot(slotId) != nullptr; }

  /// Number of live objects.
  [[nodiscard]] std::size_t size() const { return liveCount; }
  /// True if there are no live objects.
  [[nodiscard]] bool empty() const { return liveCount == 0; }

  /// Erases every object (all their IDs become stale; slots are kept so that no old ID can match again). The next
  /// inserts reuse the slots from index 0 upwards.
  void clear() {
    freeSlots.clear();
    for (std::size_t i = slots.size(); i-- > 0;) {  // descending, so that the LIFO free list hands out index 0 first
      const auto index = static_cast<std::uint32_t>(i);
      if (slots[i].value) {
        release(index);  // pushes the index too
      } else if (slots[i].generation != kRetired) {
        freeSlots.push_back(index);
      }
    }
  }

  /// Calls `func(slotId, object)` for every live object in slot index order. The callable must not insert or erase.
  /// @tparam F Callable taking `(Id, T&)` (`(Id, const T&)` in the const overload).
  template <class F>
  void forEach(F func) {
    for (std::size_t i = 0; i < slots.size(); ++i) {
      Slot& slot = slots[i];
      if (slot.value) {
        func(Id{.index = static_cast<std::uint32_t>(i), .generation = slot.generation}, *slot.value);
      }
    }
  }
  template <class F>
  void forEach(F func) const {
    for (std::size_t i = 0; i < slots.size(); ++i) {
      const Slot& slot = slots[i];
      if (slot.value) {
        func(Id{.index = static_cast<std::uint32_t>(i), .generation = slot.generation}, *slot.value);
      }
    }
  }

  /// IDs of the live objects in slot index order.
  ORB_UNSAFE [[nodiscard]] std::vector<Id> ids() const {
    std::vector<Id> out;
    out.reserve(liveCount);
    forEach([&out](Id slotId, const T&) { out.push_back(slotId); });
    return out;
  }

 private:
  /// Generation of a slot that is used up: it is never handed out again.
  static constexpr std::uint32_t kRetired = std::numeric_limits<std::uint32_t>::max();

  struct Slot {
    std::optional<T> value;
    std::uint32_t generation = 0;  ///< Always below `kRetired` while the slot holds an object.
  };

  /// Destroys the object in slot `index` (which must be live), bumps the generation and frees the slot.
  void release(std::uint32_t index) {
    Slot& slot = slots[index];
    slot.value.reset();
    --liveCount;
    if (++slot.generation != kRetired) {
      freeSlots.push_back(index);
    }
  }

  ORB_UNSAFE [[nodiscard]] Slot* liveSlot(Id slotId) ORB_LIFETIMEBOUND {
    if (slotId.index >= slots.size()) {
      return nullptr;
    }
    Slot& slot = slots[slotId.index];
    return slot.value && slot.generation == slotId.generation ? &slot : nullptr;
  }
  ORB_UNSAFE [[nodiscard]] const Slot* liveSlot(Id slotId) const ORB_LIFETIMEBOUND {
    if (slotId.index >= slots.size()) {
      return nullptr;
    }
    const Slot& slot = slots[slotId.index];
    return slot.value && slot.generation == slotId.generation ? &slot : nullptr;
  }

  std::vector<Slot> slots;
  std::vector<std::uint32_t> freeSlots;  ///< LIFO.
  std::size_t liveCount = 0;
};

}  // namespace orb

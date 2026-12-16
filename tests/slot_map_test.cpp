#include "core/slot_map.hpp"

#include <gtest/gtest.h>

#include <string>
#include <type_traits>
#include <vector>

namespace {

struct TagA;
struct TagB;
static_assert(!std::is_convertible_v<orb::SlotId<TagA>, orb::SlotId<TagB>>, "IDs of different types must not mix");

using Strings = orb::SlotMap<std::string>;

// Number of operations in the determinism test.
constexpr int kOperations = 20;

std::vector<std::string> valuesInOrder(const Strings& map) {
  std::vector<std::string> out;
  map.forEach([&out](Strings::Id, const std::string& value) { out.push_back(value); });
  return out;
}

/// Changes the value of a live ID in place; a stale ID is left alone.
void changeInPlace(Strings& map, Strings::Id slotId, const std::string& value) {
  if (std::string* current = map.get(slotId); current != nullptr) {
    *current = value;
  }
}

/// Every ID in `ids` finds a live slot.
void expectAllLive(const Strings& map, const std::vector<Strings::Id>& ids) {
  for (const Strings::Id slot : ids) {
    EXPECT_TRUE(map.contains(slot));
  }
}

/// The value of a live ID, or "<stale>".
std::string valueOf(const Strings& map, Strings::Id slotId) {
  const std::string* value = map.get(slotId);
  return value != nullptr ? *value : std::string{"<stale>"};
}

}  // namespace

TEST(SlotMap, DefaultIdIsInvalidAndFindsNothing) {
  Strings map;
  const Strings::Id none;
  EXPECT_FALSE(none.valid());
  map.insert("a");
  EXPECT_EQ(map.get(none), nullptr);
  EXPECT_FALSE(map.contains(none));
  EXPECT_FALSE(map.erase(none));
  EXPECT_EQ(map.size(), 1U);
}

TEST(SlotMap, InsertReturnsDistinctIdsThatFindTheirValues) {
  Strings map;
  EXPECT_TRUE(map.empty());
  const Strings::Id firstId = map.insert("a");
  const Strings::Id secondId = map.insert("b");
  EXPECT_TRUE(firstId.valid());
  EXPECT_NE(firstId, secondId);
  EXPECT_EQ(valueOf(map, firstId), "a");
  EXPECT_EQ(valueOf(map, secondId), "b");
  EXPECT_EQ(map.size(), 2U);

  changeInPlace(map, firstId, "changed");
  EXPECT_EQ(valueOf(map, firstId), "changed");
}

TEST(SlotMap, EraseMakesTheIdStaleAndTheReusedSlotGetsANewGeneration) {
  Strings map;
  const Strings::Id firstId = map.insert("a");
  const Strings::Id secondId = map.insert("b");
  EXPECT_TRUE(map.erase(firstId));
  EXPECT_EQ(map.get(firstId), nullptr);
  EXPECT_FALSE(map.contains(firstId));
  EXPECT_FALSE(map.erase(firstId));  // twice: nothing left to erase
  EXPECT_EQ(map.size(), 1U);

  const Strings::Id thirdId = map.insert("c");
  EXPECT_EQ(thirdId.index, firstId.index);            // the slot is reused ...
  EXPECT_NE(thirdId.generation, firstId.generation);  // ... under a new generation
  EXPECT_EQ(map.get(firstId), nullptr);               // so the old ID still finds nothing
  EXPECT_EQ(valueOf(map, thirdId), "c");
  EXPECT_EQ(valueOf(map, secondId), "b");
}

TEST(SlotMap, FreedSlotsAreReusedLastInFirstOut) {
  Strings map;
  const Strings::Id firstId = map.insert("a");
  map.insert("b");
  const Strings::Id thirdId = map.insert("c");
  map.erase(firstId);
  map.erase(thirdId);
  EXPECT_EQ(map.insert("d").index, thirdId.index);
  EXPECT_EQ(map.insert("e").index, firstId.index);
  EXPECT_EQ(map.insert("f").index, 3U);  // no free slot left: append
}

TEST(SlotMap, IterationFollowsTheSlotIndexNotTheInsertionOrder) {
  Strings map;
  map.insert("a");
  const Strings::Id secondId = map.insert("b");
  map.insert("c");
  map.erase(secondId);
  map.insert("d");  // takes b's slot (index 1)
  EXPECT_EQ(valuesInOrder(map), (std::vector<std::string>{"a", "d", "c"}));

  const std::vector<Strings::Id> ids = map.ids();
  ASSERT_EQ(ids.size(), 3U);
  EXPECT_EQ(ids[0].index, 0U);
  EXPECT_EQ(ids[1].index, 1U);
  EXPECT_EQ(ids[2].index, 2U);
  expectAllLive(map, ids);
}

TEST(SlotMap, ForEachCanModifyTheValues) {
  Strings map;
  map.insert("a");
  map.insert("b");
  map.forEach([](Strings::Id, std::string& value) { value += "!"; });
  EXPECT_EQ(valuesInOrder(map), (std::vector<std::string>{"a!", "b!"}));
}

TEST(SlotMap, ClearMakesEveryIdStaleAndRefillsFromIndexZero) {
  Strings map;
  const Strings::Id firstId = map.insert("a");
  const Strings::Id secondId = map.insert("b");
  const Strings::Id thirdId = map.insert("c");
  map.erase(secondId);
  map.clear();
  EXPECT_TRUE(map.empty());
  EXPECT_EQ(map.get(firstId), nullptr);
  EXPECT_EQ(map.get(secondId), nullptr);
  EXPECT_EQ(map.get(thirdId), nullptr);

  const Strings::Id refilledId = map.insert("x");
  EXPECT_EQ(refilledId.index, 0U);
  EXPECT_NE(refilledId, firstId);
  EXPECT_EQ(map.insert("y").index, 1U);
  EXPECT_EQ(map.insert("z").index, 2U);
  EXPECT_EQ(map.get(firstId), nullptr);
  EXPECT_EQ(valuesInOrder(map), (std::vector<std::string>{"x", "y", "z"}));
}

TEST(SlotMap, SameOperationsGiveTheSameIds) {
  // Determinism: the IDs depend only on the sequence of operations.
  const auto run = [] {
    Strings map;
    std::vector<Strings::Id> ids;
    for (int i = 0; i < kOperations; ++i) {
      ids.push_back(map.insert(std::to_string(i)));
      if (i % 3 == 2) {
        map.erase(ids[static_cast<std::size_t>(i) / 2]);
      }
    }
    return ids;
  };
  EXPECT_EQ(run(), run());
}

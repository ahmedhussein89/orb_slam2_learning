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

std::vector<std::string> valuesInOrder(const Strings& map) {
  std::vector<std::string> out;
  map.forEach([&out](Strings::Id, const std::string& value) { out.push_back(value); });
  return out;
}

/// The value of a live ID, or "<stale>".
std::string valueOf(const Strings& map, Strings::Id id) {
  const std::string* value = map.get(id);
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
  const Strings::Id a = map.insert("a");
  const Strings::Id b = map.insert("b");
  EXPECT_TRUE(a.valid());
  EXPECT_NE(a, b);
  EXPECT_EQ(valueOf(map, a), "a");
  EXPECT_EQ(valueOf(map, b), "b");
  EXPECT_EQ(map.size(), 2U);

  if (std::string* value = map.get(a); value != nullptr) *value = "changed";
  EXPECT_EQ(valueOf(map, a), "changed");
}

TEST(SlotMap, EraseMakesTheIdStaleAndTheReusedSlotGetsANewGeneration) {
  Strings map;
  const Strings::Id a = map.insert("a");
  const Strings::Id b = map.insert("b");
  EXPECT_TRUE(map.erase(a));
  EXPECT_EQ(map.get(a), nullptr);
  EXPECT_FALSE(map.contains(a));
  EXPECT_FALSE(map.erase(a));  // twice: nothing left to erase
  EXPECT_EQ(map.size(), 1U);

  const Strings::Id c = map.insert("c");
  EXPECT_EQ(c.index, a.index);            // the slot is reused ...
  EXPECT_NE(c.generation, a.generation);  // ... under a new generation
  EXPECT_EQ(map.get(a), nullptr);         // so the old ID still finds nothing
  EXPECT_EQ(valueOf(map, c), "c");
  EXPECT_EQ(valueOf(map, b), "b");
}

TEST(SlotMap, FreedSlotsAreReusedLastInFirstOut) {
  Strings map;
  const Strings::Id a = map.insert("a");
  map.insert("b");
  const Strings::Id c = map.insert("c");
  map.erase(a);
  map.erase(c);
  EXPECT_EQ(map.insert("d").index, c.index);
  EXPECT_EQ(map.insert("e").index, a.index);
  EXPECT_EQ(map.insert("f").index, 3U);  // no free slot left: append
}

TEST(SlotMap, IterationFollowsTheSlotIndexNotTheInsertionOrder) {
  Strings map;
  map.insert("a");
  const Strings::Id b = map.insert("b");
  map.insert("c");
  map.erase(b);
  map.insert("d");  // takes b's slot (index 1)
  EXPECT_EQ(valuesInOrder(map), (std::vector<std::string>{"a", "d", "c"}));

  const std::vector<Strings::Id> ids = map.ids();
  ASSERT_EQ(ids.size(), 3U);
  EXPECT_EQ(ids[0].index, 0U);
  EXPECT_EQ(ids[1].index, 1U);
  EXPECT_EQ(ids[2].index, 2U);
  for (const Strings::Id id : ids) EXPECT_TRUE(map.contains(id));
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
  const Strings::Id a = map.insert("a");
  const Strings::Id b = map.insert("b");
  const Strings::Id c = map.insert("c");
  map.erase(b);
  map.clear();
  EXPECT_TRUE(map.empty());
  EXPECT_EQ(map.get(a), nullptr);
  EXPECT_EQ(map.get(b), nullptr);
  EXPECT_EQ(map.get(c), nullptr);

  const Strings::Id first = map.insert("x");
  EXPECT_EQ(first.index, 0U);
  EXPECT_NE(first, a);
  EXPECT_EQ(map.insert("y").index, 1U);
  EXPECT_EQ(map.insert("z").index, 2U);
  EXPECT_EQ(map.get(a), nullptr);
  EXPECT_EQ(valuesInOrder(map), (std::vector<std::string>{"x", "y", "z"}));
}

TEST(SlotMap, SameOperationsGiveTheSameIds) {
  // Determinism: the IDs depend only on the sequence of operations.
  const auto run = [] {
    Strings map;
    std::vector<Strings::Id> ids;
    for (int i = 0; i < 20; ++i) {
      ids.push_back(map.insert(std::to_string(i)));
      if (i % 3 == 2) map.erase(ids[static_cast<std::size_t>(i) / 2]);
    }
    return ids;
  };
  EXPECT_EQ(run(), run());
}

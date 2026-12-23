#pragma once

#include <algorithm>
#include <concepts>
#include <cstddef>
#include <set>
#include <span>
#include <utility>
#include <vector>

namespace orb::loop {

/// One loop candidate: its id and the ids of its covisibility group (the caller passes the candidate's covisible
/// neighbors; the candidate itself is added automatically).
template <std::totally_ordered Id>
struct LoopCandidate final {
  Id id{};
  std::vector<Id> group;
};

/// The 3-keyframe consistency check of loop detection. A candidate is only accepted when its covisibility group
/// overlaps (shares at least one id with) a group of the previous query, which overlapped a group of the query before
/// that, and so on for `threshold` successive queries. Works on any ordered id type (`KeyFrameId`, `int`, ...).
/// Not thread-safe; owned by the loop-closing step.
template <std::totally_ordered Id>
class LoopConsistency final {
 public:
  explicit LoopConsistency(int minConsistency = 3) : threshold(minConsistency) {}

  /// Process the candidates of one loop query and return the ids with enough consistency (in input order). An empty
  /// candidate list resets the history, like the original. A group that is consistent with several previous groups is
  /// accepted at most once per candidate; a previous group continues at most one current group.
  std::vector<Id> update(std::span<const LoopCandidate<Id>> candidates) {
    std::vector<Id> accepted;
    if (candidates.empty()) {
      groups.clear();
      return accepted;
    }
    std::vector<Group> current;
    std::vector<bool> usedPrevious(groups.size(), false);
    for (const auto& candidate : candidates) {
      std::set<Id> candidateGroup(candidate.group.begin(), candidate.group.end());
      candidateGroup.insert(candidate.id);
      bool consistentForSome = false;
      bool enough = false;
      for (std::size_t i = 0; i < groups.size(); ++i) {
        if (!overlaps(candidateGroup, groups.at(i).ids)) {
          continue;
        }
        consistentForSome = true;
        const int consistency = groups.at(i).consistency + 1;
        if (!usedPrevious.at(i)) {
          current.push_back({candidateGroup, consistency});
          usedPrevious.at(i) = true;
        }
        if (consistency >= threshold && !enough) {
          accepted.push_back(candidate.id);
          enough = true;
        }
      }
      if (!consistentForSome) {
        current.push_back({std::move(candidateGroup), 0});
      }
    }
    groups = std::move(current);
    return accepted;
  }

  /// Forget all history.
  void clear() { groups.clear(); }

  [[nodiscard]] std::size_t numGroups() const noexcept { return groups.size(); }

 private:
  struct Group final {
    std::set<Id> ids;
    int consistency = 0;
  };

  static bool overlaps(const std::set<Id>& lhs, const std::set<Id>& rhs) {
    return std::ranges::any_of(lhs, [&rhs](const Id& element) { return rhs.contains(element); });
  }

  int threshold;
  std::vector<Group> groups;
};

}  // namespace orb::loop

#include "map/keyframe_database.hpp"

#include "bow/vocabulary.hpp"
#include "map/map.hpp"

#include <algorithm>

namespace orb {

void KeyFrameDatabase::add(KeyFrameId keyFrame, const BowVector& bow) {
  erase(keyFrame);
  std::vector<WordId>& words = wordsOf[keyFrame];
  words.reserve(bow.size());
  for (const auto& entry : bow) {
    index[entry.first].push_back(keyFrame);
    words.push_back(entry.first);
  }
}

bool KeyFrameDatabase::erase(KeyFrameId keyFrame) {
  const auto found = wordsOf.find(keyFrame);
  if (found == wordsOf.end()) {
    return false;
  }
  for (const WordId word : found->second) {
    const auto list = index.find(word);
    if (list == index.end()) {
      continue;
    }
    std::erase(list->second, keyFrame);
    if (list->second.empty()) {
      index.erase(list);
    }
  }
  wordsOf.erase(found);
  return true;
}

void KeyFrameDatabase::clear() {
  index.clear();
  wordsOf.clear();
}

std::span<const KeyFrameId> KeyFrameDatabase::keyFramesWithWord(WordId word) const {
  const auto list = index.find(word);
  return list == index.end() ? std::span<const KeyFrameId>{} : std::span<const KeyFrameId>(list->second);
}

std::vector<KeyFrameId> KeyFrameDatabase::indexedKeyFrames() const {
  std::vector<KeyFrameId> out;
  out.reserve(wordsOf.size());
  for (const auto& entry : wordsOf) {
    out.push_back(entry.first);
  }
  return out;
}

std::vector<KeyFrameId> KeyFrameDatabase::detectRelocalizationCandidates(const Map& map, const BowVector& bow,
                                                                         const CandidateParams& params) const {
  return detect(map, bow, 0.0, {}, params, /*bestFirst=*/true);
}

std::vector<KeyFrameId> KeyFrameDatabase::detectLoopCandidates(const Map& map, KeyFrameId query, double minScore,
                                                               const std::set<KeyFrameId>& connected,
                                                               const CandidateParams& params) const {
  const KeyFrame* queryFrame = map.keyFrame(query);
  if (queryFrame == nullptr) {
    return {};
  }
  std::set<KeyFrameId> excluded = connected;
  excluded.insert(query);
  return detect(map, queryFrame->bow, minScore, excluded, params, /*bestFirst=*/false);
}

std::vector<KeyFrameId> KeyFrameDatabase::detect(const Map& map, const BowVector& bow, double minScore,
                                                 const std::set<KeyFrameId>& excluded, const CandidateParams& params,
                                                 bool bestFirst) const {
  // 1. Shared words per keyframe.
  std::map<KeyFrameId, int> commonWords;
  for (const auto& entry : bow) {
    for (const KeyFrameId id : keyFramesWithWord(entry.first)) {
      if (!excluded.contains(id) && map.keyFrame(id) != nullptr) {
        ++commonWords[id];
      }
    }
  }
  if (commonWords.empty()) {
    return {};
  }
  int maxCommon = 0;
  for (const auto& entry : commonWords) {
    maxCommon = std::max(maxCommon, entry.second);
  }
  const int minCommon = static_cast<int>(params.commonWordsRatio * static_cast<double>(maxCommon));

  // 2. Score the keyframes that share enough words.
  std::map<KeyFrameId, double> scores;
  for (const auto& [id, count] : commonWords) {
    if (count <= minCommon) {
      continue;
    }
    const double score = Vocabulary::score(bow, map.keyFrame(id)->bow);
    if (score >= minScore) {
      scores.emplace(id, score);
    }
  }

  // 3. Groups: each scored keyframe with its scored covisible neighbors.
  struct Group final {
    double accumulated = 0.0;
    KeyFrameId best;
    std::uint64_t seedSerial = 0;  ///< creation serial of the keyframe the group was built around
  };
  std::vector<Group> groups;
  for (const auto& [id, score] : scores) {
    const KeyFrame* seed = map.keyFrame(id);
    Group group{.accumulated = score, .best = id, .seedSerial = seed != nullptr ? seed->serial : 0};
    double bestScore = score;
    for (const KeyFrameId neighbor : map.bestCovisibleKeyFrames(id, params.groupSize)) {
      const auto found = scores.find(neighbor);
      if (found == scores.end()) {
        continue;
      }
      group.accumulated += found->second;
      if (found->second > bestScore) {
        bestScore = found->second;
        group.best = neighbor;
      }
    }
    groups.push_back(group);
  }
  if (groups.empty()) {
    return {};
  }
  double bestAccumulated = 0.0;
  for (const Group& group : groups) {
    bestAccumulated = std::max(bestAccumulated, group.accumulated);
  }
  if (bestFirst) {
    std::ranges::sort(groups, [](const Group& lhs, const Group& rhs) {
      return lhs.accumulated != rhs.accumulated ? lhs.accumulated > rhs.accumulated : lhs.best < rhs.best;
    });
  } else {
    // The original's loop query keeps its scan order (not sorted by score): the order of the seed keyframes by age.
    std::ranges::sort(groups, [](const Group& lhs, const Group& rhs) { return lhs.seedSerial < rhs.seedSerial; });
  }

  // 4. The groups close to the best one, one representative each.
  const double minAccumulated = params.retainRatio * bestAccumulated;
  std::vector<KeyFrameId> out;
  for (const Group& group : groups) {
    if (group.accumulated > minAccumulated && std::ranges::find(out, group.best) == out.end()) {
      out.push_back(group.best);
    }
  }
  return out;
}

}  // namespace orb

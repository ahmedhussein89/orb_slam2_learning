/// @file
/// `KeyFrameDatabase`: inverted index (visual word -> keyframes) and the place recognition queries built on it
/// (relocalization candidates now, loop closing candidates in Phase 9).
#pragma once

#include "core/bow_types.hpp"
#include "map/keyframe.hpp"

#include <cstddef>
#include <map>
#include <set>
#include <span>
#include <unordered_map>
#include <vector>

namespace orb {

class Map;

inline constexpr double kCommonWordsRatio = 0.8;
inline constexpr std::size_t kCandidateGroupSize = 10;
inline constexpr double kRetainRatio = 0.75;

/// Settings of the candidate queries. Defaults are the original ORB-SLAM2 values.
struct CandidateParams final {
  /// A keyframe is scored only if it shares MORE than this fraction of the best shared word count (0.8).
  double commonWordsRatio = kCommonWordsRatio;
  std::size_t groupSize = kCandidateGroupSize;  ///< Covisible neighbors added to a keyframe's group.
  /// Groups are kept if their accumulated score is MORE than this fraction of the best group's (0.75).
  double retainRatio = kRetainRatio;
};

/// Word -> keyframes index over `KeyFrame::bow`. Part of the `Map` (`Map::keyFrameDatabase`, filled by
/// `Map::setKeyFrameBow`, cleaned when a keyframe is erased), so it is protected by the map's mutex like the rest.
/// Queries take the `Map` to read keyframe scores and covisibility; they ignore stale IDs. Deterministic: ordered
/// containers, ties broken by ID.
class KeyFrameDatabase final {
 public:
  /// Indexes `id` under every word of `bow` (replaces an earlier entry of the same keyframe).
  void add(KeyFrameId keyFrame, const BowVector& bow);
  /// Removes `id` from the index. Returns false if it was not indexed.
  bool erase(KeyFrameId keyFrame);
  /// Removes everything.
  void clear();

  /// Number of indexed keyframes.
  [[nodiscard]] std::size_t size() const { return wordsOf.size(); }
  /// True if `id` is indexed.
  [[nodiscard]] bool contains(KeyFrameId keyFrame) const { return wordsOf.contains(keyFrame); }
  /// Keyframes that contain `word`, in the order they were added (empty if none).
  [[nodiscard]] std::span<const KeyFrameId> keyFramesWithWord(WordId word) const;
  /// All indexed keyframes in ID order.
  [[nodiscard]] std::vector<KeyFrameId> indexedKeyFrames() const;

  /// Candidates to relocalize a frame with bag of words `bow`, best first.
  ///
  /// 1. Count the words each keyframe shares with `bow`; keep those with more than `commonWordsRatio` times the best
  ///    count.
  /// 2. Score them (`Vocabulary::score`). Group each with its `groupSize` best covisible neighbors that also passed
  ///    step 1; the group's score is the sum of the scores, its representative the best-scoring member.
  /// 3. Keep the groups scoring more than `retainRatio` times the best group; return their representatives (once
  ///    each), best group first.
  /// @param map Map the keyframes live in (read side).
  /// @param bow Bag of words of the frame.
  [[nodiscard]] std::vector<KeyFrameId> detectRelocalizationCandidates(const Map& map, const BowVector& bow,
                                                                       const CandidateParams& params = {}) const;

  /// Candidates for a loop with keyframe `query`, best first: as `detectRelocalizationCandidates` with the bag of words
  /// of `query`, but `query` and the keyframes in `connected` (its covisibility neighbors) are excluded and a
  /// keyframe needs a score of at least `minScore` (the lowest score of `query` against its own neighbors). Empty for
  /// a stale `query`. Unlike the relocalization query the result is not sorted by score: like the original's loop
  /// query it follows the scan order of the groups (the order of their seed keyframes).
  [[nodiscard]] std::vector<KeyFrameId> detectLoopCandidates(const Map& map, KeyFrameId query, double minScore,
                                                             const std::set<KeyFrameId>& connected,
                                                             const CandidateParams& params = {}) const;

 private:
  [[nodiscard]] std::vector<KeyFrameId> detect(const Map& map, const BowVector& bow, double minScore,
                                               const std::set<KeyFrameId>& excluded, const CandidateParams& params,
                                               bool bestFirst) const;

  std::unordered_map<WordId, std::vector<KeyFrameId>> index;  ///< Looked up by word only, never iterated.
  std::map<KeyFrameId, std::vector<WordId>> wordsOf;          ///< Per indexed keyframe: its words (to erase it).
};

}  // namespace orb

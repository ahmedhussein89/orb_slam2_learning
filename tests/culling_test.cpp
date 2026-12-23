// Map point culling and keyframe culling (src/mapping/culling.*), plus the Map functions they rely on.
#include "mapping/culling.hpp"

#include "features/brief_pattern.hpp"
#include "map/keyframe.hpp"
#include "map/map.hpp"
#include "map/map_point.hpp"

#include <gtest/gtest.h>
#include <opencv2/core/hal/interface.h>
#include <opencv2/core/mat.hpp>
#include <opencv2/core/types.hpp>
#include <sophus/se3.hpp>

#include <Eigen/Core>
#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <map>
#include <utility>
#include <vector>

namespace orb {
namespace {

constexpr std::uint32_t kKeypoints = 64;
constexpr std::uint32_t kShared = 20;  // above Map::kMinCovisibilityWeight
constexpr float kNearDepth = 10.0F;
constexpr float kFarDepth = 50.0F;
constexpr float kScaleStep = 1.2F;
constexpr float kThDepth = 35.0F;
constexpr float kStereoRight = 5.0F;
constexpr double kPointZ = 10.0;
constexpr double kKeyFrameSpacing = 0.3;
constexpr double kBaselineFocal = 47.9;
constexpr double kFocal = 435.0;
constexpr int kMonoThreshold = 2;
constexpr int kCoarseOctave = 2;
constexpr int kBadFoundVisible = 10;
constexpr std::uint32_t kNearPoints = 10;
constexpr int kNumKeyFrames = 5;

// A keyframe with `kKeypoints` keypoints, all of one pyramid level, all with a stereo match at `kNearDepth`.
KeyFrame makeKeyFrame(int index, int octave, bool stereo = true) {
  KeyFrame keyFrame;
  keyFrame.tcw = Sophus::SE3d(Sophus::SO3d(), Eigen::Vector3d(-kKeyFrameSpacing * index, 0.0, 0.0));
  keyFrame.camera = {.fx = kFocal, .fy = kFocal, .cx = 0.0, .cy = 0.0, .bf = kBaselineFocal};
  keyFrame.thDepth = static_cast<double>(kThDepth);
  keyFrame.scaleFactors = {1.0F, kScaleStep, kScaleStep * kScaleStep, kScaleStep * kScaleStep * kScaleStep};
  keyFrame.descriptors = cv::Mat::zeros(static_cast<int>(kKeypoints), static_cast<int>(kDescriptorBytes), CV_8UC1);
  keyFrame.keypoints.resize(kKeypoints);
  for (cv::KeyPoint& keypoint : keyFrame.keypoints) {
    keypoint.octave = octave;
  }
  keyFrame.uRight.assign(kKeypoints, stereo ? kStereoRight : -1.0F);
  keyFrame.depth.assign(kKeypoints, stereo ? kNearDepth : -1.0F);
  return keyFrame;
}

// A map under construction: hands out the next free keypoint of each keyframe.
struct Scene final {
  Map map;
  std::vector<KeyFrameId> keyFrames;
  std::map<KeyFrameId, std::uint32_t> nextKeypoint;

  KeyFrameId add(KeyFrame keyFrame) {
    const KeyFrameId handle = map.addKeyFrame(std::move(keyFrame));
    keyFrames.push_back(handle);
    nextKeypoint[handle] = 0;
    return handle;
  }
  KeyFrameId add(int octave = 0, bool stereo = true) {
    return add(makeKeyFrame(static_cast<int>(keyFrames.size()), octave, stereo));
  }

  // New point created by `creator` on its next free keypoint.
  MapPointId createPoint(KeyFrameId creator) {
    return map.addMapPoint(Eigen::Vector3d(0.0, 0.0, kPointZ), creator, nextKeypoint[creator]++);
  }
  void observe(MapPointId point, KeyFrameId observer) {
    ASSERT_TRUE(map.addObservation(point, observer, nextKeypoint[observer]++));
  }
  // `count` points created by `creator`, each observed by all of `observers`; derived data and covisibility refreshed.
  std::vector<MapPointId> createShared(KeyFrameId creator, const std::vector<KeyFrameId>& observers,
                                       std::uint32_t count = kShared) {
    std::vector<MapPointId> points;
    for (std::uint32_t i = 0; i < count; ++i) {
      const MapPointId point = createPoint(creator);
      for (const KeyFrameId observer : observers) {
        observe(point, observer);
      }
      map.updateMapPoint(point);
      points.push_back(point);
    }
    return points;
  }
  void updateAllCovisibility() {
    for (const KeyFrameId handle : keyFrames) {
      map.updateCovisibility(handle);
    }
  }
};

// Null-safe copies for the assertions (a stale ID gives a default object).
MapPoint pointOf(const Map& map, MapPointId handle) {
  const MapPoint* point = map.mapPoint(handle);
  return point != nullptr ? *point : MapPoint{};
}
std::vector<CovisibilityEdge> edgesOf(const Map& map, KeyFrameId handle) {
  const KeyFrame* keyFrame = map.keyFrame(handle);
  return keyFrame != nullptr ? keyFrame->covisibility : std::vector<CovisibilityEdge>{};
}

bool contains(const std::vector<MapPointId>& ids, MapPointId candidate) {
  return std::ranges::find(ids, candidate) != ids.end();
}

// ---- Map functions -------------------------------------------------------------------------------------------------

TEST(MapSearchCounts, StartAtOneAndAdd) {
  Scene scene;
  const KeyFrameId first = scene.add();
  const MapPointId point = scene.createPoint(first);
  EXPECT_EQ(pointOf(scene.map, point).visible, 1);
  EXPECT_EQ(pointOf(scene.map, point).found, 1);
  EXPECT_TRUE(scene.map.addPointSearchCounts(point, 4, 2));
  EXPECT_EQ(pointOf(scene.map, point).visible, 5);
  EXPECT_EQ(pointOf(scene.map, point).found, 3);
  ASSERT_TRUE(scene.map.eraseMapPoint(point));
  EXPECT_FALSE(scene.map.addPointSearchCounts(point, 1, 1));
}

// A keyframe that is erased leaves its pose relative to its best neighbor: a pose given relative to it (a frame that
// was tracked against it) still resolves to the world through the neighbor.
TEST(MapEraseKeyFrame, ErasedReferenceResolvesThroughTheNeighbor) {
  Scene scene;
  const KeyFrameId first = scene.add();
  const KeyFrameId middle = scene.add();
  const KeyFrameId last = scene.add();
  scene.createShared(first, {middle});
  scene.createShared(middle, {last}, kShared + 5);  // the stronger neighbor of `middle` is `last`
  scene.updateAllCovisibility();
  const KeyFrame* middleFrame = scene.map.keyFrame(middle);
  ASSERT_NE(middleFrame, nullptr);
  const Sophus::SE3d tcwMiddle = middleFrame != nullptr ? middleFrame->tcw : Sophus::SE3d();
  const Sophus::SE3d relative(Sophus::SO3d::exp(Eigen::Vector3d(0.0, 0.1, 0.0)), Eigen::Vector3d(0.02, 0.0, 0.01));

  const auto alive = scene.map.resolveReference(middle);
  ASSERT_TRUE(alive.has_value());
  EXPECT_EQ(alive->alive, middle);

  ASSERT_TRUE(scene.map.eraseKeyFrame(middle));
  const auto resolved = scene.map.resolveReference(middle);
  ASSERT_TRUE(resolved.has_value());
  EXPECT_EQ(resolved->alive, last);
  // The neighbor moves (as in a loop correction): the frame follows it.
  const Sophus::SE3d shift(Sophus::SO3d(), Eigen::Vector3d(0.3, -0.2, 0.1));
  const KeyFrame* lastFrame = scene.map.keyFrame(last);
  ASSERT_NE(lastFrame, nullptr);
  ASSERT_TRUE(scene.map.setKeyFramePose(last, (lastFrame != nullptr ? lastFrame->tcw : Sophus::SE3d()) * shift));
  const Sophus::SE3d expected = relative * tcwMiddle * shift;  // tcwMiddle = tcp * tcwLast, so shifting last shifts it
  lastFrame = scene.map.keyFrame(last);
  ASSERT_NE(lastFrame, nullptr);
  const Sophus::SE3d got = relative * resolved->trelative * (lastFrame != nullptr ? lastFrame->tcw : Sophus::SE3d());
  EXPECT_LT((got * expected.inverse()).log().norm(), 1e-9);

  // A chain that ends in a keyframe erased without any neighbor cannot be resolved.
  ASSERT_TRUE(scene.map.eraseKeyFrame(last));
  EXPECT_FALSE(scene.map.resolveReference(middle).has_value());
  EXPECT_FALSE(scene.map.resolveReference(KeyFrameId{}).has_value());
}

// NOLINTNEXTLINE(readability-function-cognitive-complexity): gtest macros inflate TestBody complexity
TEST(MapEraseKeyFrame, UnlinksPointsAndEdges) {
  Scene scene;
  const KeyFrameId first = scene.add();
  const KeyFrameId middle = scene.add();
  const KeyFrameId last = scene.add();
  const std::vector<MapPointId> shared01 = scene.createShared(first, {middle});
  const std::vector<MapPointId> shared12 = scene.createShared(middle, {last});
  const std::vector<MapPointId> onlyMiddle = scene.createShared(middle, {}, 5);
  scene.updateAllCovisibility();
  ASSERT_EQ(edgesOf(scene.map, first).size(), 1U);

  EXPECT_TRUE(scene.map.eraseKeyFrame(middle));
  EXPECT_FALSE(scene.map.eraseKeyFrame(middle));
  EXPECT_EQ(scene.map.keyFrame(middle), nullptr);
  for (const MapPointId point : onlyMiddle) {
    EXPECT_EQ(scene.map.mapPoint(point), nullptr);
  }
  ASSERT_NE(scene.map.mapPoint(shared01.front()), nullptr);
  EXPECT_EQ(pointOf(scene.map, shared01.front()).observations.size(), 1U);
  EXPECT_EQ(pointOf(scene.map, shared01.front()).referenceKeyFrame, first);
  ASSERT_NE(scene.map.mapPoint(shared12.front()), nullptr);
  EXPECT_EQ(pointOf(scene.map, shared12.front()).referenceKeyFrame, last);
  EXPECT_TRUE(edgesOf(scene.map, first).empty());
  EXPECT_TRUE(edgesOf(scene.map, last).empty());
  EXPECT_TRUE(scene.map.invariantViolations().empty());
}

// ---- Map point culling ---------------------------------------------------------------------------------------------

// NOLINTNEXTLINE(readability-function-cognitive-complexity): gtest macros inflate TestBody complexity
TEST(MapPointCulling, RulesByAgeAndRatio) {
  Scene scene;
  const KeyFrameId kf0 = scene.add();
  const MapPointId age3 = scene.createPoint(kf0);  // one observation, but old enough to be kept
  const KeyFrameId kf1 = scene.add();
  const MapPointId age2Single = scene.createPoint(kf1);  // stereo observation weighs 2 <= 3: culled
  const MapPointId age2Seen = scene.createPoint(kf1);    // seen by kf1 and kf2: weight 4 > 3: kept
  const KeyFrameId kf2 = scene.add();
  scene.observe(age2Seen, kf2);
  const MapPointId age1 = scene.createPoint(kf2);  // too young for the observation rule
  const KeyFrameId kf3 = scene.add();
  const MapPointId age0Lost = scene.createPoint(kf3);  // rarely found: culled at any age
  scene.map.addPointSearchCounts(age0Lost, kBadFoundVisible, 0);
  const MapPointId age0Good = scene.createPoint(kf3);

  const std::vector<MapPointId> candidates = findCullableMapPoints(scene.map, kf3);
  EXPECT_EQ(candidates.size(), 2U);
  EXPECT_TRUE(contains(candidates, age2Single));
  EXPECT_TRUE(contains(candidates, age0Lost));

  EXPECT_EQ(cullMapPoints(scene.map, candidates), 2);
  EXPECT_EQ(scene.map.mapPoint(age2Single), nullptr);
  EXPECT_EQ(scene.map.mapPoint(age0Lost), nullptr);
  for (const MapPointId kept : {age3, age2Seen, age1, age0Good}) {
    EXPECT_NE(scene.map.mapPoint(kept), nullptr);
  }
  EXPECT_TRUE(scene.map.invariantViolations().empty());
  EXPECT_EQ(cullMapPoints(scene.map, candidates), 0);  // stale IDs are skipped
}

TEST(MapPointCulling, StereoPlusMonoObservationWeighsThreeAndIsCulled) {
  // One stereo observation (2) + one mono observation (1) = 3 <= 3: culled at age 2. Two stereo ones (4) survive.
  Scene scene;
  const KeyFrameId kf0 = scene.add();
  const MapPointId stereoMono = scene.createPoint(kf0);
  const MapPointId stereoStereo = scene.createPoint(kf0);
  const KeyFrameId kf1 = scene.add();
  scene.observe(stereoStereo, kf1);
  const KeyFrameId kf2 = scene.add(0, false);  // a keyframe without stereo matches
  scene.observe(stereoMono, kf2);
  const std::vector<MapPointId> candidates = findCullableMapPoints(scene.map, kf2);
  ASSERT_EQ(candidates.size(), 1U);
  EXPECT_EQ(candidates.front(), stereoMono);
}

TEST(MapPointCulling, MonoCountsObservationsPlainly) {
  Scene scene;
  const KeyFrameId kf0 = scene.add(0, false);
  const MapPointId twoViews = scene.createPoint(kf0);
  const MapPointId threeViews = scene.createPoint(kf0);
  const KeyFrameId kf1 = scene.add(0, false);
  scene.observe(twoViews, kf1);
  scene.observe(threeViews, kf1);
  const KeyFrameId kf2 = scene.add(0, false);
  scene.observe(threeViews, kf2);

  const MapPointCullingParams mono{.maxWeightedObservations = kMonoThreshold};
  const std::vector<MapPointId> candidates = findCullableMapPoints(scene.map, kf2, mono);
  ASSERT_EQ(candidates.size(), 1U);
  EXPECT_EQ(candidates.front(), twoViews);
}

TEST(MapPointCulling, StaleCurrentGivesNothing) {
  Scene scene;
  const KeyFrameId kf0 = scene.add();
  scene.createPoint(kf0);
  scene.map.clear();
  EXPECT_TRUE(findCullableMapPoints(scene.map, kf0).empty());
}

// NOLINTNEXTLINE(readability-function-cognitive-complexity): gtest macros inflate TestBody complexity
TEST(MapPointCulling, UpdatesCovisibility) {
  Scene scene;
  const KeyFrameId kf0 = scene.add();
  const KeyFrameId kf1 = scene.add();
  const std::vector<MapPointId> points = scene.createShared(kf0, {kf1});
  scene.updateAllCovisibility();
  const std::vector<CovisibilityEdge> edges = edgesOf(scene.map, kf0);
  ASSERT_EQ(edges.size(), 1U);
  EXPECT_EQ(edges.at(0).weight, static_cast<int>(kShared));

  for (const MapPointId point : points) {
    scene.map.addPointSearchCounts(point, kBadFoundVisible, 0);
  }
  const std::vector<MapPointId> candidates = findCullableMapPoints(scene.map, kf1);
  EXPECT_EQ(candidates.size(), points.size());
  EXPECT_EQ(cullMapPoints(scene.map, candidates), static_cast<int>(kShared));
  EXPECT_TRUE(scene.map.mapPoints().empty());
  EXPECT_TRUE(edgesOf(scene.map, kf0).empty());
  EXPECT_TRUE(edgesOf(scene.map, kf1).empty());
  EXPECT_TRUE(scene.map.invariantViolations().empty());
}

// ---- Keyframe culling ----------------------------------------------------------------------------------------------

// Keyframes 0..4 all see the same `kShared` points.
Scene allSeeEverything() {
  Scene scene;
  for (int i = 0; i < kNumKeyFrames; ++i) {
    scene.add();
  }
  scene.createShared(scene.keyFrames.front(), {scene.keyFrames.begin() + 1, scene.keyFrames.end()});
  scene.updateAllCovisibility();
  return scene;
}

// NOLINTNEXTLINE(readability-function-cognitive-complexity): gtest macros inflate TestBody complexity
TEST(KeyFrameCulling, RedundantKeyFramesGoButTheOriginAndTheLastNeededStay) {
  Scene scene = allSeeEverything();
  const std::vector<KeyFrameId> ids = scene.keyFrames;
  EXPECT_FALSE(isKeyFrameRedundant(scene.map, ids.at(0)));
  EXPECT_TRUE(isKeyFrameRedundant(scene.map, ids.at(1)));

  const std::vector<KeyFrameId> candidates = findRedundantKeyFrames(scene.map, ids.at(4));
  EXPECT_EQ(candidates, (std::vector<KeyFrameId>{ids.at(1), ids.at(2), ids.at(3)}));

  // Erasing ids[1] and ids[2] leaves ids[3] with only two other observers: it is no longer redundant.
  EXPECT_EQ(cullKeyFrames(scene.map, candidates), 2);
  EXPECT_NE(scene.map.keyFrame(ids.at(0)), nullptr);
  EXPECT_EQ(scene.map.keyFrame(ids.at(1)), nullptr);
  EXPECT_EQ(scene.map.keyFrame(ids.at(2)), nullptr);
  EXPECT_NE(scene.map.keyFrame(ids.at(3)), nullptr);
  EXPECT_NE(scene.map.keyFrame(ids.at(4)), nullptr);
  EXPECT_EQ(scene.map.mapPoints().size(), static_cast<std::size_t>(kShared));
  EXPECT_TRUE(scene.map.invariantViolations().empty());
  ASSERT_EQ(edgesOf(scene.map, ids.at(3)).size(), 2U);
  for (const CovisibilityEdge& edge : edgesOf(scene.map, ids.at(3))) {
    EXPECT_EQ(edge.weight, static_cast<int>(kShared));
  }
  EXPECT_EQ(cullKeyFrames(scene.map, candidates), 0);  // stale or no longer redundant
}

TEST(KeyFrameCulling, StaleIdIsNotRedundant) {
  Scene scene = allSeeEverything();
  const KeyFrameId handle = scene.keyFrames.at(1);
  scene.map.eraseKeyFrame(handle);
  EXPECT_FALSE(isKeyFrameRedundant(scene.map, handle));
  EXPECT_TRUE(findRedundantKeyFrames(scene.map, handle).empty());
}

// Keyframe 1 has `kNearPoints` points seen by all others, plus `kNearPoints` points only it sees, at `ownDepth`.
Scene oneKeyFrameWithOwnPoints(float ownDepth) {
  Scene scene;
  scene.add();
  KeyFrame second = makeKeyFrame(1, 0);
  std::fill(second.depth.begin() + kNearPoints, second.depth.end(), ownDepth);
  scene.add(std::move(second));
  for (int i = 2; i < kNumKeyFrames; ++i) {
    scene.add();
  }
  const std::vector<KeyFrameId>& ids = scene.keyFrames;
  scene.createShared(ids.at(0), {ids.begin() + 1, ids.end()}, kNearPoints);
  scene.createShared(ids.at(1), {}, kNearPoints);
  return scene;
}

TEST(KeyFrameCulling, FarPointsDoNotCount) {
  const Scene farOwn = oneKeyFrameWithOwnPoints(kFarDepth);
  EXPECT_TRUE(isKeyFrameRedundant(farOwn.map, farOwn.keyFrames.at(1)));
  const Scene nearOwn = oneKeyFrameWithOwnPoints(kNearDepth);
  EXPECT_FALSE(isKeyFrameRedundant(nearOwn.map, nearOwn.keyFrames.at(1)));
}

TEST(KeyFrameCulling, ScaleLevelOfTheOtherObserversMatters) {
  Scene scene;
  scene.add(kCoarseOctave);  // the origin and the other observers see the points at a coarse level
  scene.add(0);              // the keyframe under test sees them at the finest level
  for (int i = 2; i < kNumKeyFrames; ++i) {
    scene.add(kCoarseOctave);
  }
  scene.createShared(scene.keyFrames.at(0), {scene.keyFrames.begin() + 1, scene.keyFrames.end()});

  const KeyFrameId tested = scene.keyFrames.at(1);
  EXPECT_FALSE(isKeyFrameRedundant(scene.map, tested, {.scaleLevelSlack = 0}));
  EXPECT_FALSE(isKeyFrameRedundant(scene.map, tested, {.scaleLevelSlack = 1}));
  EXPECT_TRUE(isKeyFrameRedundant(scene.map, tested, {.scaleLevelSlack = kCoarseOctave}));
}

TEST(KeyFrameCulling, TooFewOtherObserversKeepsTheKeyFrame) {
  Scene scene;
  for (int i = 0; i < 3; ++i) {
    scene.add();
  }
  scene.createShared(scene.keyFrames.at(0), {scene.keyFrames.at(1), scene.keyFrames.at(2)});
  EXPECT_FALSE(isKeyFrameRedundant(scene.map, scene.keyFrames.at(1)));  // two other observers < 3
  EXPECT_TRUE(isKeyFrameRedundant(scene.map, scene.keyFrames.at(1), {.minOtherObservers = 2}));
}

}  // namespace
}  // namespace orb

#include "map/map.hpp"

#include "features/brief_pattern.hpp"
#include "map/keyframe.hpp"
#include "map/map_point.hpp"

#include <gtest/gtest.h>
#include <opencv2/core/hal/interface.h>
#include <opencv2/core/types.hpp>
#include <sophus/se3.hpp>

#include <Eigen/Core>
#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

// Test data and assertions: fixture numbers, indices from loops over containers of known size (a wrong one fails the
// test), and gtest macros that inflate the complexity of every TestBody.
// NOLINTBEGIN(cppcoreguidelines-avoid-magic-numbers,readability-magic-numbers,cppcoreguidelines-pro-bounds-avoid-unchecked-container-access,readability-function-cognitive-complexity)

namespace {

constexpr std::size_t kScaleLevels = 8;
constexpr float kScaleStep = 1.2F;
constexpr float kKeypointSpacing = 10.0F;  // x distance between neighbouring keypoints of a hand-made keyframe
constexpr float kKeypointRow = 20.0F;      // y of every keypoint of a hand-made keyframe
constexpr std::uint8_t kFullByte = 0xFF;   // all eight bits set

// Random edit test: the LCG parameters, the number of steps and the operation picks (see the test).
constexpr std::uint32_t kLcgSeed = 42U;
constexpr std::uint32_t kLcgMultiplier = 1664525U;
constexpr std::uint32_t kLcgIncrement = 1013904223U;
constexpr unsigned kLcgOutputShift = 8U;
constexpr int kRandomSteps = 2000;
constexpr int kCheckInterval = 100;
constexpr int kKeypointsPerKeyFrame = 20;
constexpr double kCameraStep = 0.1;
constexpr int kOpAddPoint = 3;        // ops 1..3 add a map point
constexpr int kOpAddObservation = 6;  // ops 4..6 add an observation
constexpr int kOpEraseObservation = 7;
constexpr int kOpEraseMapPoint = 8;

// Covisibility test: points shared by each pair of keyframes, and where their keypoint ranges start.
constexpr std::uint32_t kSharedBy01 = 20;
constexpr std::uint32_t kSharedBy02 = 16;
constexpr std::uint32_t kSharedBy12 = 5;
constexpr std::uint32_t kSharedBy23 = 3;
constexpr std::uint32_t kFirstKeypointBy02 = 20;
constexpr std::uint32_t kFirstKeypointBy12 = 40;
constexpr std::uint32_t kFirstKeypointBy23 = 50;
constexpr std::size_t kCovisibilityKeypoints = 60;

std::vector<float> scaleFactors() {
  std::vector<float> scales(kScaleLevels, 1.0F);
  for (std::size_t i = 1; i < scales.size(); ++i) {
    scales[i] = scales[i - 1] * kScaleStep;
  }
  return scales;
}

/// A keyframe with `count` keypoints at (10 i, 20), octave i % 3, descriptor row i filled with byte i, at pose `tcw`.
orb::KeyFrame handMadeKeyFrame(int count, const Sophus::SE3d& tcw = {}) {
  orb::KeyFrame keyFrame;
  keyFrame.tcw = tcw;
  keyFrame.scaleFactors = scaleFactors();
  keyFrame.descriptors = cv::Mat(count, orb::kDescriptorBytes, CV_8UC1);
  for (int i = 0; i < count; ++i) {
    cv::KeyPoint keypoint;
    keypoint.pt = {kKeypointSpacing * static_cast<float>(i), kKeypointRow};
    keypoint.octave = i % 3;
    keyFrame.keypoints.push_back(keypoint);
    keyFrame.uRight.push_back(-1.0F);
    keyFrame.depth.push_back(-1.0F);
    keyFrame.descriptors.row(i).setTo(cv::Scalar(static_cast<double>(i)));
  }
  return keyFrame;
}

Sophus::SE3d cameraAt(double offset) { return {Sophus::SO3d(), Eigen::Vector3d(-offset, 0.0, 0.0)}; }

/// The object of a live ID; throws (a test failure) for a stale one, so the tests never dereference null.
const orb::KeyFrame& keyFrameOf(const orb::Map& map, orb::KeyFrameId keyFrameId) {
  const orb::KeyFrame* keyFrame = map.keyFrame(keyFrameId);
  if (keyFrame == nullptr) {
    throw std::runtime_error("stale keyframe ID");
  }
  return *keyFrame;
}

const orb::MapPoint& pointOf(const orb::Map& map, orb::MapPointId pointId) {
  const orb::MapPoint* point = map.mapPoint(pointId);
  if (point == nullptr) {
    throw std::runtime_error("stale map point ID");
  }
  return *point;
}

void expectConsistent(const orb::Map& map) {
  const std::vector<std::string> violations = map.invariantViolations();
  EXPECT_TRUE(violations.empty()) << (violations.empty() ? std::string{} : violations.front());
}

/// Adds `count` points seen by `from` and also by `to`, on keypoints `first`, `first + 1`, ...
void addSharedPoints(orb::Map& map, orb::KeyFrameId from, orb::KeyFrameId other, std::uint32_t first,
                     std::uint32_t count) {
  for (std::uint32_t keypoint = first; keypoint < first + count; ++keypoint) {
    const orb::MapPointId pointId = map.addMapPoint(Eigen::Vector3d(0, 0, 2), from, keypoint);
    ASSERT_TRUE(pointId.valid());
    ASSERT_TRUE(map.addObservation(pointId, other, keypoint));
  }
}

/// Four keyframes with the shared points of the covisibility test; returns their IDs in order.
std::array<orb::KeyFrameId, 4> buildCovisibleKeyFrames(orb::Map& map) {
  std::array<orb::KeyFrameId, 4> keyFrames{};
  for (orb::KeyFrameId& keyFrame : keyFrames) {
    keyFrame = map.addKeyFrame(handMadeKeyFrame(kCovisibilityKeypoints));
  }
  addSharedPoints(map, keyFrames[0], keyFrames[1], 0, kSharedBy01);
  addSharedPoints(map, keyFrames[0], keyFrames[2], kFirstKeypointBy02, kSharedBy02);
  addSharedPoints(map, keyFrames[1], keyFrames[2], kFirstKeypointBy12, kSharedBy12);
  addSharedPoints(map, keyFrames[2], keyFrames[3], kFirstKeypointBy23, kSharedBy23);
  return keyFrames;
}

/// The strongest edges of keyFrame0 and keyFrame1 after the four keyframes were updated.
void expectStrongestCovisibility(orb::Map& map, orb::KeyFrameId keyFrame0, orb::KeyFrameId keyFrame1,
                                 orb::KeyFrameId keyFrame2) {
  EXPECT_EQ(map.bestCovisibleKeyFrames(keyFrame0, 5), (std::vector<orb::KeyFrameId>{keyFrame1, keyFrame2}));
  EXPECT_EQ(map.bestCovisibleKeyFrames(keyFrame0, 1), (std::vector<orb::KeyFrameId>{keyFrame1}));
  EXPECT_EQ(keyFrameOf(map, keyFrame0).covisibility[0].weight, 20);
  EXPECT_EQ(keyFrameOf(map, keyFrame0).covisibility[1].weight, 16);
  EXPECT_EQ(map.bestCovisibleKeyFrames(keyFrame1, 5), (std::vector<orb::KeyFrameId>{keyFrame0}));
}

/// The weak edge between keyFrame2 and keyFrame3, and the edges that the updates mirrored or dropped.
void expectWeakCovisibility(orb::Map& map, orb::KeyFrameId keyFrame0, orb::KeyFrameId keyFrame2,
                            orb::KeyFrameId keyFrame3) {
  EXPECT_EQ(map.bestCovisibleKeyFrames(keyFrame3, 5), (std::vector<orb::KeyFrameId>{keyFrame2}));
  EXPECT_EQ(keyFrameOf(map, keyFrame3).covisibility[0].weight, 3);
  // keyFrame2's own update dropped the weak edge to keyFrame1 but kept keyFrame0, and keyFrame3's update mirrored its
  // weak edge into keyFrame2.
  EXPECT_EQ(map.bestCovisibleKeyFrames(keyFrame2, 5), (std::vector<orb::KeyFrameId>{keyFrame0, keyFrame3}));
  EXPECT_TRUE(map.bestCovisibleKeyFrames(orb::KeyFrameId{}, 5).empty());
  expectConsistent(map);
}

/// Everything expectStrongestCovisibility and expectWeakCovisibility check, in one place.
void expectInitialCovisibility(orb::Map& map, orb::KeyFrameId keyFrame0, orb::KeyFrameId keyFrame1,
                               orb::KeyFrameId keyFrame2, orb::KeyFrameId keyFrame3) {
  expectStrongestCovisibility(map, keyFrame0, keyFrame1, keyFrame2);
  expectWeakCovisibility(map, keyFrame0, keyFrame2, keyFrame3);
}

/// Removes the points keyFrame0 shares with keyFrame2.
void eraseSharedWithKeyFrame2(orb::Map& map, orb::KeyFrameId keyFrame0) {
  for (std::uint32_t keypoint = kFirstKeypointBy02; keypoint < kFirstKeypointBy02 + kSharedBy02; ++keypoint) {
    ASSERT_TRUE(map.eraseMapPoint(keyFrameOf(map, keyFrame0).points[keypoint]));
  }
}

}  // namespace

// ---- Pure map point helpers ------------------------------------------------------------------------------------

TEST(MapPointHelpers, RepresentativeDescriptorHasTheSmallestMedianDistance) {
  // Bytes 0x00 (0 bits), 0x01 (1 bit per byte), 0x03 (2 bits), 0xFF (8 bits). Distances in bits (x32 bytes), with
  // the lower median of the sorted row: a=0x00: {0, 32, 64, 256} -> 32;  b=0x01: {32, 0, 32, 224} -> 32;
  // c=0x03: {64, 32, 0, 192} -> 32;  d=0xFF: {256, 224, 192, 0} -> 192. a, b and c tie: the lowest index wins.
  std::array<std::array<std::uint8_t, orb::kDescriptorBytes>, 4> descriptors{};
  descriptors[0].fill(0x00);
  descriptors[1].fill(0x01);
  descriptors[2].fill(0x03);
  descriptors[3].fill(kFullByte);
  const std::array<const std::uint8_t*, 4> all{descriptors[0].data(), descriptors[1].data(), descriptors[2].data(),
                                               descriptors[3].data()};
  EXPECT_EQ(orb::representativeDescriptorIndex(all), 0U);

  // Without a: b {0, 32, 224} -> 32, c {32, 0, 192} -> 32 (tie, b first), d {224, 192, 0} -> 192.
  const std::array<const std::uint8_t*, 3> withoutA{descriptors[1].data(), descriptors[2].data(),
                                                    descriptors[3].data()};
  EXPECT_EQ(orb::representativeDescriptorIndex(withoutA), 0U);
  // Majority 0xFF: the 0xFF descriptors win over the single 0x00.
  const std::array<const std::uint8_t*, 3> majority{descriptors[0].data(), descriptors[3].data(),
                                                    descriptors[3].data()};
  EXPECT_EQ(orb::representativeDescriptorIndex(majority), 1U);
  EXPECT_EQ(orb::representativeDescriptorIndex({}), 0U);
}

TEST(MapPointHelpers, MeanViewingDirectionIsTheUnitMeanOfTheRays) {
  const Eigen::Vector3d point(0.0, 0.0, 2.0);
  const std::array<Eigen::Vector3d, 2> centers{Eigen::Vector3d(-2.0, 0.0, 0.0), Eigen::Vector3d(2.0, 0.0, 0.0)};
  const Eigen::Vector3d normal = orb::meanViewingDirection(point, centers);
  EXPECT_NEAR(normal.x(), 0.0, 1e-12);
  EXPECT_NEAR(normal.z(), 1.0, 1e-12);
  EXPECT_EQ(orb::meanViewingDirection(point, {}), Eigen::Vector3d::Zero());
}

TEST(MapPointHelpers, DistanceRangeAndPredictedOctaveAreScaleInvariant) {
  const std::vector<float> scales = scaleFactors();
  // Seen at 2 m on level 2: level 0 from 2 * 1.44 = 2.88 m, the coarsest level (1.2^7) from 2.88 / 3.583 m.
  const orb::DistanceRange range = orb::scaleInvariantDistances(2.0, 2, scales);
  EXPECT_NEAR(range.maxDistance, 2.0 * 1.44, 1e-5);
  EXPECT_NEAR(range.minDistance, 2.0 * 1.44 / std::pow(1.2, 7), 1e-5);

  // A bit farther than where it was seen: log(2.88 / 2.1) / log(1.2) = 1.73, rounded up to level 2.
  EXPECT_EQ(orb::predictOctave(range.maxDistance, 2.1, scales), 2);
  EXPECT_EQ(orb::predictOctave(range.maxDistance, range.maxDistance, scales), 0);
  EXPECT_EQ(orb::predictOctave(range.maxDistance, 10.0, scales), 0);  // farther than maxDistance: clamped
  EXPECT_EQ(orb::predictOctave(range.maxDistance, 0.01, scales), 7);  // nearer than minDistance: clamped
}

// ---- Map: two-way observation sync ----------------------------------------------------------------------------

TEST(Map, KeyFramesAndPointsGetIncreasingSerials) {
  orb::Map map;
  const orb::KeyFrameId keyFrame0 = map.addKeyFrame(handMadeKeyFrame(4));
  const orb::MapPointId point0 = map.addMapPoint(Eigen::Vector3d(0, 0, 1), keyFrame0, 0);
  const orb::KeyFrameId keyFrame1 = map.addKeyFrame(handMadeKeyFrame(4));
  ASSERT_NE(map.keyFrame(keyFrame0), nullptr);
  ASSERT_NE(map.keyFrame(keyFrame1), nullptr);
  ASSERT_NE(map.mapPoint(point0), nullptr);
  EXPECT_LT(keyFrameOf(map, keyFrame0).serial, pointOf(map, point0).serial);
  EXPECT_LT(pointOf(map, point0).serial, keyFrameOf(map, keyFrame1).serial);
  EXPECT_EQ(keyFrameOf(map, keyFrame1).points.size(), 4U);  // one (invalid) point slot per keypoint
  expectConsistent(map);
}

TEST(Map, AddMapPointLinksBothSidesAndComputesTheDerivedData) {
  orb::Map map;
  const orb::KeyFrameId keyFrame = map.addKeyFrame(handMadeKeyFrame(4, cameraAt(1.0)));
  const orb::MapPointId pointId = map.addMapPoint(Eigen::Vector3d(1.0, 0.0, 2.0), keyFrame, 2);
  ASSERT_TRUE(pointId.valid());
  const orb::MapPoint& point = pointOf(map, pointId);
  ASSERT_EQ(point.observations.size(), 1U);
  EXPECT_EQ(point.observations[0], (orb::MapObservation{.keyFrame = keyFrame, .keypoint = 2}));
  EXPECT_EQ(point.referenceKeyFrame, keyFrame);
  EXPECT_EQ(keyFrameOf(map, keyFrame).points[2], pointId);
  EXPECT_EQ(point.descriptor[0], 2);                                          // keypoint 2's descriptor
  EXPECT_NEAR((point.normal - Eigen::Vector3d::UnitZ()).norm(), 0.0, 1e-12);  // camera at x = 1, point straight ahead
  EXPECT_NEAR(point.maxDistance, 2.0 * 1.44, 1e-5);                           // keypoint 2 is on level 2
  expectConsistent(map);

  // A keypoint holds at most one point; stale keyframes and missing keypoints are refused.
  EXPECT_FALSE(map.addMapPoint(Eigen::Vector3d(0, 0, 1), keyFrame, 2).valid());
  EXPECT_FALSE(map.addMapPoint(Eigen::Vector3d(0, 0, 1), keyFrame, 4).valid());
  EXPECT_FALSE(map.addMapPoint(Eigen::Vector3d(0, 0, 1), orb::KeyFrameId{}, 0).valid());
  EXPECT_EQ(map.mapPoints().size(), 1U);
}

TEST(Map, WeightedObservationsCountAStereoObservationTwice) {
  orb::Map map;
  orb::KeyFrame stereoFrame = handMadeKeyFrame(4);
  stereoFrame.uRight[1] = 10.0F;  // keypoint 1 has a stereo match, the others none
  orb::KeyFrame monoFrame = handMadeKeyFrame(4);
  const orb::KeyFrameId stereo = map.addKeyFrame(std::move(stereoFrame));
  const orb::KeyFrameId mono = map.addKeyFrame(std::move(monoFrame));
  const orb::MapPointId point = map.addMapPoint(Eigen::Vector3d(0, 0, 1), stereo, 1);
  ASSERT_TRUE(point.valid());
  EXPECT_EQ(map.weightedObservations(point), 2);  // one stereo observation
  EXPECT_EQ(map.weightedObservations(point, 3), 3);
  ASSERT_TRUE(map.addObservation(point, mono, 1));
  EXPECT_EQ(map.weightedObservations(point), 3);  // + one mono observation
  map.eraseMapPoint(point);
  EXPECT_EQ(map.weightedObservations(point), 0);  // stale ID
}

TEST(Map, AddObservationRefusesDuplicatesAndTakenKeypoints) {
  orb::Map map;
  const orb::KeyFrameId keyFrame0 = map.addKeyFrame(handMadeKeyFrame(4));
  const orb::KeyFrameId keyFrame1 = map.addKeyFrame(handMadeKeyFrame(4, cameraAt(0.5)));
  const orb::MapPointId pointId = map.addMapPoint(Eigen::Vector3d(0, 0, 2), keyFrame0, 0);
  const orb::MapPointId otherPointId = map.addMapPoint(Eigen::Vector3d(1, 0, 2), keyFrame0, 1);

  EXPECT_TRUE(map.addObservation(pointId, keyFrame1, 3));
  EXPECT_FALSE(map.addObservation(pointId, keyFrame1, 2));       // keyFrame1 already observes the point
  EXPECT_FALSE(map.addObservation(otherPointId, keyFrame1, 3));  // keypoint 3 of keyFrame1 is taken
  EXPECT_FALSE(map.addObservation(otherPointId, keyFrame1, 9));  // no such keypoint
  EXPECT_FALSE(map.addObservation(orb::MapPointId{}, keyFrame1, 2));
  EXPECT_EQ(pointOf(map, pointId).observations.size(), 2U);
  EXPECT_EQ(keyFrameOf(map, keyFrame1).points[3], pointId);
  EXPECT_TRUE(map.updateMapPoint(pointId));
  expectConsistent(map);
}

TEST(Map, EraseObservationUnlinksBothSidesAndHandsTheReferenceOver) {
  orb::Map map;
  const orb::KeyFrameId keyFrame0 = map.addKeyFrame(handMadeKeyFrame(4));
  const orb::KeyFrameId keyFrame1 = map.addKeyFrame(handMadeKeyFrame(4, cameraAt(0.5)));
  const orb::KeyFrameId keyFrame2 = map.addKeyFrame(handMadeKeyFrame(4, cameraAt(1.0)));
  const orb::MapPointId pointId = map.addMapPoint(Eigen::Vector3d(0, 0, 2), keyFrame0, 0);
  ASSERT_TRUE(map.addObservation(pointId, keyFrame2, 1));
  ASSERT_TRUE(map.addObservation(pointId, keyFrame1, 2));

  EXPECT_TRUE(map.eraseObservation(pointId, keyFrame0));
  EXPECT_FALSE(keyFrameOf(map, keyFrame0).points[0].valid());
  EXPECT_EQ(pointOf(map, pointId).observations.size(), 2U);
  EXPECT_EQ(pointOf(map, pointId).referenceKeyFrame,
            keyFrame1);                                    // oldest remaining observer, not the first in the list
  EXPECT_FALSE(map.eraseObservation(pointId, keyFrame0));  // gone already
  expectConsistent(map);

  // The last observation takes the point with it.
  EXPECT_TRUE(map.eraseObservation(pointId, keyFrame1));
  EXPECT_TRUE(map.eraseObservation(pointId, keyFrame2));
  EXPECT_EQ(map.mapPoint(pointId), nullptr);
  EXPECT_FALSE(keyFrameOf(map, keyFrame2).points[1].valid());
  EXPECT_TRUE(map.mapPoints().empty());
  expectConsistent(map);
}

TEST(Map, EraseMapPointClearsEveryObserverAndTheIdGoesStale) {
  orb::Map map;
  const orb::KeyFrameId keyFrame0 = map.addKeyFrame(handMadeKeyFrame(4));
  const orb::KeyFrameId keyFrame1 = map.addKeyFrame(handMadeKeyFrame(4));
  const orb::MapPointId pointId = map.addMapPoint(Eigen::Vector3d(0, 0, 2), keyFrame0, 1);
  ASSERT_TRUE(map.addObservation(pointId, keyFrame1, 3));

  EXPECT_TRUE(map.eraseMapPoint(pointId));
  EXPECT_EQ(map.mapPoint(pointId), nullptr);
  EXPECT_FALSE(keyFrameOf(map, keyFrame0).points[1].valid());
  EXPECT_FALSE(keyFrameOf(map, keyFrame1).points[3].valid());
  EXPECT_FALSE(map.eraseMapPoint(pointId));
  EXPECT_FALSE(map.addObservation(pointId, keyFrame0, 1));
  expectConsistent(map);

  // A new point may take the same slot; the old ID must not reach it.
  const orb::MapPointId newPointId = map.addMapPoint(Eigen::Vector3d(0, 0, 3), keyFrame0, 1);
  EXPECT_EQ(newPointId.index, pointId.index);
  EXPECT_EQ(map.mapPoint(pointId), nullptr);
  EXPECT_NE(map.mapPoint(newPointId), nullptr);
}

TEST(Map, RandomEditsKeepBothSidesInStep) {
  orb::Map map;
  // A small linear congruential generator with a fixed start: the same edit sequence on every run and platform.
  std::uint32_t state = kLcgSeed;
  const auto pick = [&state](std::size_t n) {
    state = (state * kLcgMultiplier) + kLcgIncrement;
    return static_cast<std::size_t>(state >> kLcgOutputShift) % n;
  };
  std::vector<orb::KeyFrameId> keyFrames;
  std::vector<orb::MapPointId> points;
  for (int step = 0; step < kRandomSteps; ++step) {
    const auto operation = static_cast<int>(pick(10));
    if (keyFrames.empty() || operation == 0) {
      keyFrames.push_back(
          map.addKeyFrame(handMadeKeyFrame(kKeypointsPerKeyFrame, cameraAt(kCameraStep * static_cast<double>(step)))));
    } else if (operation <= kOpAddPoint) {
      const auto keypoint = static_cast<std::uint32_t>(pick(kKeypointsPerKeyFrame));
      const orb::MapPointId pointId =
          map.addMapPoint(Eigen::Vector3d(0.0, 0.0, 5.0), keyFrames[pick(keyFrames.size())], keypoint);
      if (pointId.valid()) {
        points.push_back(pointId);
      }
    } else if (points.empty()) {
      continue;
    } else if (operation <= kOpAddObservation) {
      map.addObservation(points[pick(points.size())], keyFrames[pick(keyFrames.size())],
                         static_cast<std::uint32_t>(pick(kKeypointsPerKeyFrame)));
    } else if (operation == kOpEraseObservation) {
      map.eraseObservation(points[pick(points.size())], keyFrames[pick(keyFrames.size())]);
    } else if (operation == kOpEraseMapPoint) {
      map.eraseMapPoint(points[pick(points.size())]);
    } else {
      map.updateCovisibility(keyFrames[pick(keyFrames.size())]);
    }
    if (step % kCheckInterval == 0) {
      expectConsistent(map);
    }
  }
  expectConsistent(map);
}

TEST(Map, ClearMakesAllIdsStaleAndSerialsKeepCounting) {
  orb::Map map;
  const orb::KeyFrameId keyFrame = map.addKeyFrame(handMadeKeyFrame(2));
  const orb::MapPointId pointId = map.addMapPoint(Eigen::Vector3d(0, 0, 1), keyFrame, 0);
  const std::uint64_t lastSerial = pointOf(map, pointId).serial;
  const std::uint64_t revision = map.revision();
  map.clear();
  EXPECT_GT(map.revision(), revision);
  EXPECT_EQ(map.keyFrame(keyFrame), nullptr);
  EXPECT_EQ(map.mapPoint(pointId), nullptr);
  EXPECT_TRUE(map.keyFrames().empty());
  const orb::KeyFrameId again = map.addKeyFrame(handMadeKeyFrame(2));
  EXPECT_GT(keyFrameOf(map, again).serial, lastSerial);
  EXPECT_EQ(map.keyFrame(keyFrame), nullptr);
}

// ---- Covisibility ------------------------------------------------------------------------------------------------

TEST(Map, CovisibilityWeightsAreSharedPointsMirroredAndSorted) {
  // keyFrame0 shares 20 points with keyFrame1 and 16 with keyFrame2; keyFrame1 and keyFrame2 share 5 (below the
  // threshold of 15); keyFrame3 shares 3 with keyFrame2 only (keeps its single strongest edge).
  orb::Map map;
  const auto [keyFrame0, keyFrame1, keyFrame2, keyFrame3] = buildCovisibleKeyFrames(map);
  for (const orb::KeyFrameId keyFrame : {keyFrame0, keyFrame1, keyFrame2, keyFrame3}) {
    ASSERT_TRUE(map.updateCovisibility(keyFrame));
  }
  expectInitialCovisibility(map, keyFrame0, keyFrame1, keyFrame2, keyFrame3);

  // Removing shared points and updating again removes the edge on both sides.
  eraseSharedWithKeyFrame2(map, keyFrame0);
  ASSERT_TRUE(map.updateCovisibility(keyFrame0));
  EXPECT_EQ(map.bestCovisibleKeyFrames(keyFrame0, 5), (std::vector<orb::KeyFrameId>{keyFrame1}));
  EXPECT_EQ(map.bestCovisibleKeyFrames(keyFrame2, 5), (std::vector<orb::KeyFrameId>{keyFrame3}));
  expectConsistent(map);
}

// ---- Spanning tree -----------------------------------------------------------------------------------------------

TEST(Map, SpanningTreeRootIsTheFirstKeyFrameAndParentsAreTheStrongestNeighborAtTheFirstUpdate) {
  orb::Map map;
  const auto [keyFrame0, keyFrame1, keyFrame2, keyFrame3] = buildCovisibleKeyFrames(map);
  EXPECT_EQ(map.spanningTreeRoot(), keyFrame0);
  EXPECT_FALSE(keyFrameOf(map, keyFrame1).parent.valid());  // no covisibility yet
  for (const orb::KeyFrameId keyFrame : {keyFrame0, keyFrame1, keyFrame2, keyFrame3}) {
    ASSERT_TRUE(map.updateCovisibility(keyFrame));
  }
  EXPECT_FALSE(keyFrameOf(map, keyFrame0).parent.valid());
  EXPECT_EQ(keyFrameOf(map, keyFrame1).parent, keyFrame0);
  EXPECT_EQ(keyFrameOf(map, keyFrame2).parent, keyFrame0);
  EXPECT_EQ(keyFrameOf(map, keyFrame3).parent, keyFrame2);
  EXPECT_EQ(keyFrameOf(map, keyFrame0).children, (std::vector<orb::KeyFrameId>{keyFrame1, keyFrame2}));
  EXPECT_EQ(keyFrameOf(map, keyFrame2).children, (std::vector<orb::KeyFrameId>{keyFrame3}));
  EXPECT_TRUE(keyFrameOf(map, keyFrame3).children.empty());

  // The parent is kept when the covisibility changes later.
  eraseSharedWithKeyFrame2(map, keyFrame0);
  ASSERT_TRUE(map.updateCovisibility(keyFrame2));
  EXPECT_EQ(keyFrameOf(map, keyFrame2).parent, keyFrame0);
  expectConsistent(map);
}

TEST(Map, ErasingAKeyFrameHandsItsChildrenToTheBestSurvivor) {
  orb::Map map;
  const auto [keyFrame0, keyFrame1, keyFrame2, keyFrame3] = buildCovisibleKeyFrames(map);
  for (const orb::KeyFrameId keyFrame : {keyFrame0, keyFrame1, keyFrame2, keyFrame3}) {
    ASSERT_TRUE(map.updateCovisibility(keyFrame));
  }
  // keyFrame2 goes: its child keyFrame3 is covisible only with keyFrame2, so it falls back to keyFrame2's parent.
  ASSERT_TRUE(map.eraseKeyFrame(keyFrame2));
  EXPECT_EQ(keyFrameOf(map, keyFrame3).parent, keyFrame0);
  EXPECT_EQ(keyFrameOf(map, keyFrame0).children, (std::vector<orb::KeyFrameId>{keyFrame1, keyFrame3}));
  expectConsistent(map);

  // The root goes: its oldest child becomes the root and keeps the tree connected.
  ASSERT_TRUE(map.eraseKeyFrame(keyFrame0));
  EXPECT_EQ(map.spanningTreeRoot(), keyFrame1);
  EXPECT_FALSE(keyFrameOf(map, keyFrame1).parent.valid());
  EXPECT_EQ(keyFrameOf(map, keyFrame3).parent, keyFrame1);
  expectConsistent(map);
  EXPECT_FALSE(map.eraseKeyFrame(keyFrame0));  // stale

  map.clear();
  EXPECT_FALSE(map.spanningTreeRoot().valid());
}

TEST(Map, OrphanedChildrenAttachGreedilyToTheCandidateTheyShareTheMostPointsWith) {
  // Keyframe 1 is the parent of 2 and 3 (20 shared points each). 3 also shares 16 with 0 and 2 shares 15 with 3.
  constexpr int kKeypoints = 100;
  constexpr std::uint32_t kStrong = 20;
  constexpr std::uint32_t kBy03 = 16;
  constexpr std::uint32_t kBy23 = 15;
  orb::Map map;
  std::array<orb::KeyFrameId, 4> keyFrames{};
  for (orb::KeyFrameId& keyFrame : keyFrames) {
    keyFrame = map.addKeyFrame(handMadeKeyFrame(kKeypoints));
  }
  addSharedPoints(map, keyFrames[0], keyFrames[1], 0, kStrong);
  addSharedPoints(map, keyFrames[1], keyFrames[2], kStrong, kStrong);
  addSharedPoints(map, keyFrames[1], keyFrames[3], 2 * kStrong, kStrong);
  addSharedPoints(map, keyFrames[0], keyFrames[3], 3 * kStrong, kBy03);
  addSharedPoints(map, keyFrames[2], keyFrames[3], (3 * kStrong) + kBy03, kBy23);
  for (const orb::KeyFrameId keyFrame : keyFrames) {
    ASSERT_TRUE(map.updateCovisibility(keyFrame));
  }
  ASSERT_EQ(keyFrameOf(map, keyFrames[2]).parent, keyFrames[1]);
  ASSERT_EQ(keyFrameOf(map, keyFrames[3]).parent, keyFrames[1]);

  ASSERT_TRUE(map.eraseKeyFrame(keyFrames[1]));
  // Candidates start as {0}: keyFrame3 (16 points) joins it first, then keyFrame2 joins keyFrame3 (15 points).
  EXPECT_EQ(keyFrameOf(map, keyFrames[3]).parent, keyFrames[0]);
  EXPECT_EQ(keyFrameOf(map, keyFrames[2]).parent, keyFrames[3]);
  expectConsistent(map);
}

// The erased keyframe has no parent (it shares nothing with the root), so its child has nowhere to go: it stays
// parentless (no dangling or invalid parent, no crash) until its own covisibility is updated, like a new keyframe.
TEST(Map, OrphanWithoutAFallbackParentStaysParentlessUntilItsNextCovisibilityUpdate) {
  constexpr int kKeypoints = 100;
  constexpr std::uint32_t kShared = 20;
  orb::Map map;
  const orb::KeyFrameId root = map.addKeyFrame(handMadeKeyFrame(kKeypoints));
  const orb::KeyFrameId island = map.addKeyFrame(handMadeKeyFrame(kKeypoints));
  const orb::KeyFrameId child = map.addKeyFrame(handMadeKeyFrame(kKeypoints));
  addSharedPoints(map, island, child, 0, kShared);
  for (const orb::KeyFrameId keyFrame : {root, child, island}) {  // child first: it takes `island` as its parent
    ASSERT_TRUE(map.updateCovisibility(keyFrame));
  }
  ASSERT_EQ(keyFrameOf(map, child).parent, island);
  ASSERT_FALSE(keyFrameOf(map, island).parent.valid());
  expectConsistent(map);

  ASSERT_TRUE(map.eraseKeyFrame(island));
  EXPECT_FALSE(keyFrameOf(map, child).parent.valid());
  EXPECT_EQ(map.spanningTreeRoot(), root);
  expectConsistent(map);

  addSharedPoints(map, root, child, kShared, kShared);
  ASSERT_TRUE(map.updateCovisibility(root));  // mirrors the edge into `child`, which has no parent yet
  EXPECT_FALSE(keyFrameOf(map, child).parent.valid());
  expectConsistent(map);
  ASSERT_TRUE(map.updateCovisibility(child));
  EXPECT_EQ(keyFrameOf(map, child).parent, root);
  expectConsistent(map);
}

TEST(Map, ExtractCopiesTheKeyFramesAndTheirPointsWithOwnIdsAndDropsLinksToTheRest) {
  orb::Map map;
  const auto [keyFrame0, keyFrame1, keyFrame2, keyFrame3] = buildCovisibleKeyFrames(map);
  for (const orb::KeyFrameId keyFrame : {keyFrame0, keyFrame1, keyFrame2, keyFrame3}) {
    ASSERT_TRUE(map.updateCovisibility(keyFrame));
  }
  const std::vector<orb::KeyFrameId> wanted{keyFrame2, keyFrame0, keyFrame2, orb::KeyFrameId{}};  // dup + invalid
  orb::MapExtract extract = map.extract(wanted);

  ASSERT_EQ(extract.map.keyFrames().size(), 2U);
  const orb::KeyFrameId copy0 = extract.copyOf(keyFrame0);
  const orb::KeyFrameId copy2 = extract.copyOf(keyFrame2);
  ASSERT_TRUE(copy0.valid());
  ASSERT_TRUE(copy2.valid());
  EXPECT_FALSE(extract.copyOf(keyFrame1).valid());
  EXPECT_EQ(extract.original(copy0), keyFrame0);
  EXPECT_EQ(extract.original(copy2), keyFrame2);
  EXPECT_FALSE(extract.original(orb::KeyFrameId{.index = 99, .generation = 0}).valid());
  EXPECT_EQ(keyFrameOf(extract.map, copy0).serial, keyFrameOf(map, keyFrame0).serial);

  // Covisibility keeps only the edge between the two copied keyframes, with its weight.
  const orb::KeyFrame& original0 = keyFrameOf(map, keyFrame0);
  const auto toKeyFrame2 = std::ranges::find(original0.covisibility, keyFrame2, &orb::CovisibilityEdge::keyFrame);
  ASSERT_NE(toKeyFrame2, original0.covisibility.end());
  ASSERT_EQ(keyFrameOf(extract.map, copy0).covisibility.size(), 1U);
  EXPECT_EQ(keyFrameOf(extract.map, copy0).covisibility.front().keyFrame, copy2);
  EXPECT_EQ(keyFrameOf(extract.map, copy0).covisibility.front().weight, toKeyFrame2->weight);

  // Every point of the copied keyframes is there, observed only by the copied ones, and the copy is independent.
  extract.map.mapPoints().forEach([&](orb::MapPointId pointCopy, const orb::MapPoint& point) {
    ASSERT_TRUE(map.mapPoint(extract.original(pointCopy)) != nullptr);
    for (const orb::MapObservation& obs : point.observations) {
      EXPECT_TRUE(obs.keyFrame == copy0 || obs.keyFrame == copy2);
    }
  });
  const std::size_t pointsBefore = map.mapPoints().size();
  ASSERT_TRUE(extract.map.eraseKeyFrame(copy2));
  EXPECT_EQ(map.mapPoints().size(), pointsBefore);
  expectConsistent(map);
}

TEST(SharedMap, ReadAndWriteReturnValuesUnderTheLock) {
  orb::SharedMap shared;
  const orb::KeyFrameId keyFrame = shared.write([](orb::Map& map) { return map.addKeyFrame(handMadeKeyFrame(3)); });
  const std::size_t count = shared.read([](const orb::Map& map) { return map.keyFrames().size(); });
  EXPECT_EQ(count, 1U);
  EXPECT_TRUE(shared.read([keyFrame](const orb::Map& map) { return map.keyFrame(keyFrame) != nullptr; }));
}

// NOLINTEND(cppcoreguidelines-avoid-magic-numbers,readability-magic-numbers,cppcoreguidelines-pro-bounds-avoid-unchecked-container-access,readability-function-cognitive-complexity)

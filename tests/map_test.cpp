#include "map/map.hpp"

#include "features/brief_pattern.hpp"

#include <gtest/gtest.h>
#include <opencv2/core.hpp>
#include <sophus/se3.hpp>

#include <Eigen/Core>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

std::vector<float> scaleFactors() {
  std::vector<float> scales(8, 1.0F);
  for (std::size_t i = 1; i < scales.size(); ++i) scales[i] = scales[i - 1] * 1.2F;
  return scales;
}

/// A keyframe with `n` keypoints at (10 i, 20), octave i % 3, descriptor row i filled with byte i, at pose `tcw`.
orb::KeyFrame handMadeKeyFrame(int n, const Sophus::SE3d& tcw = {}) {
  orb::KeyFrame keyFrame;
  keyFrame.tcw = tcw;
  keyFrame.scaleFactors = scaleFactors();
  keyFrame.descriptors = cv::Mat(n, orb::kDescriptorBytes, CV_8UC1);
  for (int i = 0; i < n; ++i) {
    cv::KeyPoint kp;
    kp.pt = {10.0F * static_cast<float>(i), 20.0F};
    kp.octave = i % 3;
    keyFrame.keypoints.push_back(kp);
    keyFrame.uRight.push_back(-1.0F);
    keyFrame.depth.push_back(-1.0F);
    keyFrame.descriptors.row(i).setTo(cv::Scalar(static_cast<double>(i)));
  }
  return keyFrame;
}

Sophus::SE3d cameraAt(double x) { return {Sophus::SO3d(), Eigen::Vector3d(-x, 0.0, 0.0)}; }

/// The object of a live ID; throws (a test failure) for a stale one, so the tests never dereference null.
const orb::KeyFrame& keyFrameOf(const orb::Map& map, orb::KeyFrameId id) {
  const orb::KeyFrame* keyFrame = map.keyFrame(id);
  if (keyFrame == nullptr) throw std::runtime_error("stale keyframe ID");
  return *keyFrame;
}

const orb::MapPoint& pointOf(const orb::Map& map, orb::MapPointId id) {
  const orb::MapPoint* point = map.mapPoint(id);
  if (point == nullptr) throw std::runtime_error("stale map point ID");
  return *point;
}

void expectConsistent(const orb::Map& map) {
  const std::vector<std::string> violations = map.invariantViolations();
  EXPECT_TRUE(violations.empty()) << (violations.empty() ? std::string{} : violations.front());
}

}  // namespace

// ---- Pure map point helpers ------------------------------------------------------------------------------------

TEST(MapPointHelpers, RepresentativeDescriptorHasTheSmallestMedianDistance) {
  // Bytes 0x00 (0 bits), 0x01 (1 bit per byte), 0x03 (2 bits), 0xFF (8 bits). Distances in bits (x32 bytes), with
  // the lower median of the sorted row: a=0x00: {0, 32, 64, 256} -> 32;  b=0x01: {32, 0, 32, 224} -> 32;
  // c=0x03: {64, 32, 0, 192} -> 32;  d=0xFF: {256, 224, 192, 0} -> 192. a, b and c tie: the lowest index wins.
  std::array<std::array<std::uint8_t, orb::kDescriptorBytes>, 4> d{};
  d[0].fill(0x00);
  d[1].fill(0x01);
  d[2].fill(0x03);
  d[3].fill(0xFF);
  const std::array<const std::uint8_t*, 4> all{d[0].data(), d[1].data(), d[2].data(), d[3].data()};
  EXPECT_EQ(orb::representativeDescriptorIndex(all), 0U);

  // Without a: b {0, 32, 224} -> 32, c {32, 0, 192} -> 32 (tie, b first), d {224, 192, 0} -> 192.
  const std::array<const std::uint8_t*, 3> withoutA{d[1].data(), d[2].data(), d[3].data()};
  EXPECT_EQ(orb::representativeDescriptorIndex(withoutA), 0U);
  // Majority 0xFF: the 0xFF descriptors win over the single 0x00.
  const std::array<const std::uint8_t*, 3> majority{d[0].data(), d[3].data(), d[3].data()};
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
  const orb::KeyFrameId k0 = map.addKeyFrame(handMadeKeyFrame(4));
  const orb::MapPointId p0 = map.addMapPoint(Eigen::Vector3d(0, 0, 1), k0, 0);
  const orb::KeyFrameId k1 = map.addKeyFrame(handMadeKeyFrame(4));
  ASSERT_NE(map.keyFrame(k0), nullptr);
  ASSERT_NE(map.keyFrame(k1), nullptr);
  ASSERT_NE(map.mapPoint(p0), nullptr);
  EXPECT_LT(keyFrameOf(map, k0).serial, pointOf(map, p0).serial);
  EXPECT_LT(pointOf(map, p0).serial, keyFrameOf(map, k1).serial);
  EXPECT_EQ(keyFrameOf(map, k1).points.size(), 4U);  // one (invalid) point slot per keypoint
  expectConsistent(map);
}

TEST(Map, AddMapPointLinksBothSidesAndComputesTheDerivedData) {
  orb::Map map;
  const orb::KeyFrameId k = map.addKeyFrame(handMadeKeyFrame(4, cameraAt(1.0)));
  const orb::MapPointId p = map.addMapPoint(Eigen::Vector3d(1.0, 0.0, 2.0), k, 2);
  ASSERT_TRUE(p.valid());
  const orb::MapPoint& point = pointOf(map, p);
  ASSERT_EQ(point.observations.size(), 1U);
  EXPECT_EQ(point.observations[0], (orb::MapObservation{.keyFrame = k, .keypoint = 2}));
  EXPECT_EQ(point.referenceKeyFrame, k);
  EXPECT_EQ(keyFrameOf(map, k).points[2], p);
  EXPECT_EQ(point.descriptor[0], 2);                                          // keypoint 2's descriptor
  EXPECT_NEAR((point.normal - Eigen::Vector3d::UnitZ()).norm(), 0.0, 1e-12);  // camera at x = 1, point straight ahead
  EXPECT_NEAR(point.maxDistance, 2.0 * 1.44, 1e-5);                           // keypoint 2 is on level 2
  expectConsistent(map);

  // A keypoint holds at most one point; stale keyframes and missing keypoints are refused.
  EXPECT_FALSE(map.addMapPoint(Eigen::Vector3d(0, 0, 1), k, 2).valid());
  EXPECT_FALSE(map.addMapPoint(Eigen::Vector3d(0, 0, 1), k, 4).valid());
  EXPECT_FALSE(map.addMapPoint(Eigen::Vector3d(0, 0, 1), orb::KeyFrameId{}, 0).valid());
  EXPECT_EQ(map.mapPoints().size(), 1U);
}

TEST(Map, AddObservationRefusesDuplicatesAndTakenKeypoints) {
  orb::Map map;
  const orb::KeyFrameId k0 = map.addKeyFrame(handMadeKeyFrame(4));
  const orb::KeyFrameId k1 = map.addKeyFrame(handMadeKeyFrame(4, cameraAt(0.5)));
  const orb::MapPointId p = map.addMapPoint(Eigen::Vector3d(0, 0, 2), k0, 0);
  const orb::MapPointId q = map.addMapPoint(Eigen::Vector3d(1, 0, 2), k0, 1);

  EXPECT_TRUE(map.addObservation(p, k1, 3));
  EXPECT_FALSE(map.addObservation(p, k1, 2));  // k1 already observes p
  EXPECT_FALSE(map.addObservation(q, k1, 3));  // keypoint 3 of k1 is taken
  EXPECT_FALSE(map.addObservation(q, k1, 9));  // no such keypoint
  EXPECT_FALSE(map.addObservation(orb::MapPointId{}, k1, 2));
  EXPECT_EQ(pointOf(map, p).observations.size(), 2U);
  EXPECT_EQ(keyFrameOf(map, k1).points[3], p);
  EXPECT_TRUE(map.updateMapPoint(p));
  expectConsistent(map);
}

TEST(Map, EraseObservationUnlinksBothSidesAndHandsTheReferenceOver) {
  orb::Map map;
  const orb::KeyFrameId k0 = map.addKeyFrame(handMadeKeyFrame(4));
  const orb::KeyFrameId k1 = map.addKeyFrame(handMadeKeyFrame(4, cameraAt(0.5)));
  const orb::KeyFrameId k2 = map.addKeyFrame(handMadeKeyFrame(4, cameraAt(1.0)));
  const orb::MapPointId p = map.addMapPoint(Eigen::Vector3d(0, 0, 2), k0, 0);
  ASSERT_TRUE(map.addObservation(p, k2, 1));
  ASSERT_TRUE(map.addObservation(p, k1, 2));

  EXPECT_TRUE(map.eraseObservation(p, k0));
  EXPECT_FALSE(keyFrameOf(map, k0).points[0].valid());
  EXPECT_EQ(pointOf(map, p).observations.size(), 2U);
  EXPECT_EQ(pointOf(map, p).referenceKeyFrame, k1);  // oldest remaining observer, not the first in the list
  EXPECT_FALSE(map.eraseObservation(p, k0));         // gone already
  expectConsistent(map);

  // The last observation takes the point with it.
  EXPECT_TRUE(map.eraseObservation(p, k1));
  EXPECT_TRUE(map.eraseObservation(p, k2));
  EXPECT_EQ(map.mapPoint(p), nullptr);
  EXPECT_FALSE(keyFrameOf(map, k2).points[1].valid());
  EXPECT_TRUE(map.mapPoints().empty());
  expectConsistent(map);
}

TEST(Map, EraseMapPointClearsEveryObserverAndTheIdGoesStale) {
  orb::Map map;
  const orb::KeyFrameId k0 = map.addKeyFrame(handMadeKeyFrame(4));
  const orb::KeyFrameId k1 = map.addKeyFrame(handMadeKeyFrame(4));
  const orb::MapPointId p = map.addMapPoint(Eigen::Vector3d(0, 0, 2), k0, 1);
  ASSERT_TRUE(map.addObservation(p, k1, 3));

  EXPECT_TRUE(map.eraseMapPoint(p));
  EXPECT_EQ(map.mapPoint(p), nullptr);
  EXPECT_FALSE(keyFrameOf(map, k0).points[1].valid());
  EXPECT_FALSE(keyFrameOf(map, k1).points[3].valid());
  EXPECT_FALSE(map.eraseMapPoint(p));
  EXPECT_FALSE(map.addObservation(p, k0, 1));
  expectConsistent(map);

  // A new point may take the same slot; the old ID must not reach it.
  const orb::MapPointId q = map.addMapPoint(Eigen::Vector3d(0, 0, 3), k0, 1);
  EXPECT_EQ(q.index, p.index);
  EXPECT_EQ(map.mapPoint(p), nullptr);
  EXPECT_NE(map.mapPoint(q), nullptr);
}

TEST(Map, RandomEditsKeepBothSidesInStep) {
  orb::Map map;
  // A small linear congruential generator with a fixed start: the same edit sequence on every run and platform.
  std::uint32_t state = 42;
  const auto pick = [&state](std::size_t n) {
    state = state * 1664525U + 1013904223U;
    return static_cast<std::size_t>(state >> 8U) % n;
  };
  std::vector<orb::KeyFrameId> keyFrames;
  std::vector<orb::MapPointId> points;
  for (int step = 0; step < 2000; ++step) {
    const auto op = static_cast<int>(pick(10));
    if (keyFrames.empty() || op == 0) {
      keyFrames.push_back(map.addKeyFrame(handMadeKeyFrame(20, cameraAt(0.1 * static_cast<double>(step)))));
    } else if (op <= 3) {
      const auto keypoint = static_cast<std::uint32_t>(pick(20));
      const orb::MapPointId p =
          map.addMapPoint(Eigen::Vector3d(0.0, 0.0, 5.0), keyFrames[pick(keyFrames.size())], keypoint);
      if (p.valid()) points.push_back(p);
    } else if (points.empty()) {
      continue;
    } else if (op <= 6) {
      map.addObservation(points[pick(points.size())], keyFrames[pick(keyFrames.size())],
                         static_cast<std::uint32_t>(pick(20)));
    } else if (op == 7) {
      map.eraseObservation(points[pick(points.size())], keyFrames[pick(keyFrames.size())]);
    } else if (op == 8) {
      map.eraseMapPoint(points[pick(points.size())]);
    } else {
      map.updateCovisibility(keyFrames[pick(keyFrames.size())]);
    }
    if (step % 100 == 0) expectConsistent(map);
  }
  expectConsistent(map);
}

TEST(Map, ClearMakesAllIdsStaleAndSerialsKeepCounting) {
  orb::Map map;
  const orb::KeyFrameId k = map.addKeyFrame(handMadeKeyFrame(2));
  const orb::MapPointId p = map.addMapPoint(Eigen::Vector3d(0, 0, 1), k, 0);
  const std::uint64_t lastSerial = pointOf(map, p).serial;
  const std::uint64_t revision = map.revision();
  map.clear();
  EXPECT_GT(map.revision(), revision);
  EXPECT_EQ(map.keyFrame(k), nullptr);
  EXPECT_EQ(map.mapPoint(p), nullptr);
  EXPECT_TRUE(map.keyFrames().empty());
  const orb::KeyFrameId again = map.addKeyFrame(handMadeKeyFrame(2));
  EXPECT_GT(keyFrameOf(map, again).serial, lastSerial);
  EXPECT_EQ(map.keyFrame(k), nullptr);
}

// ---- Covisibility ------------------------------------------------------------------------------------------------

TEST(Map, CovisibilityWeightsAreSharedPointsMirroredAndSorted) {
  // k0 shares 20 points with k1 and 16 with k2; k1 and k2 share 5 (below the threshold of 15); k3 shares 3 with k2
  // only (keeps its single strongest edge).
  orb::Map map;
  const orb::KeyFrameId k0 = map.addKeyFrame(handMadeKeyFrame(60));
  const orb::KeyFrameId k1 = map.addKeyFrame(handMadeKeyFrame(60));
  const orb::KeyFrameId k2 = map.addKeyFrame(handMadeKeyFrame(60));
  const orb::KeyFrameId k3 = map.addKeyFrame(handMadeKeyFrame(60));
  const auto shared = [&](orb::KeyFrameId a, orb::KeyFrameId b, std::uint32_t first, std::uint32_t count) {
    for (std::uint32_t i = first; i < first + count; ++i) {
      const orb::MapPointId p = map.addMapPoint(Eigen::Vector3d(0, 0, 2), a, i);
      ASSERT_TRUE(p.valid());
      ASSERT_TRUE(map.addObservation(p, b, i));
    }
  };
  shared(k0, k1, 0, 20);
  shared(k0, k2, 20, 16);
  shared(k1, k2, 40, 5);
  shared(k2, k3, 50, 3);
  for (const orb::KeyFrameId k : {k0, k1, k2, k3}) ASSERT_TRUE(map.updateCovisibility(k));
  expectConsistent(map);

  EXPECT_EQ(map.bestCovisibleKeyFrames(k0, 5), (std::vector<orb::KeyFrameId>{k1, k2}));
  EXPECT_EQ(map.bestCovisibleKeyFrames(k0, 1), (std::vector<orb::KeyFrameId>{k1}));
  EXPECT_EQ(keyFrameOf(map, k0).covisibility[0].weight, 20);
  EXPECT_EQ(keyFrameOf(map, k0).covisibility[1].weight, 16);
  EXPECT_EQ(map.bestCovisibleKeyFrames(k1, 5), (std::vector<orb::KeyFrameId>{k0}));
  EXPECT_EQ(map.bestCovisibleKeyFrames(k3, 5), (std::vector<orb::KeyFrameId>{k2}));
  EXPECT_EQ(keyFrameOf(map, k3).covisibility[0].weight, 3);
  // k2's own update dropped the weak edge to k1 but kept k0, and k3's update mirrored its weak edge into k2.
  EXPECT_EQ(map.bestCovisibleKeyFrames(k2, 5), (std::vector<orb::KeyFrameId>{k0, k3}));
  EXPECT_TRUE(map.bestCovisibleKeyFrames(orb::KeyFrameId{}, 5).empty());

  // Removing shared points and updating again removes the edge on both sides.
  for (std::uint32_t i = 20; i < 36; ++i) ASSERT_TRUE(map.eraseMapPoint(keyFrameOf(map, k0).points[i]));
  ASSERT_TRUE(map.updateCovisibility(k0));
  EXPECT_EQ(map.bestCovisibleKeyFrames(k0, 5), (std::vector<orb::KeyFrameId>{k1}));
  EXPECT_EQ(map.bestCovisibleKeyFrames(k2, 5), (std::vector<orb::KeyFrameId>{k3}));
  expectConsistent(map);
}

TEST(SharedMap, ReadAndWriteReturnValuesUnderTheLock) {
  orb::SharedMap shared;
  const orb::KeyFrameId k = shared.write([](orb::Map& map) { return map.addKeyFrame(handMadeKeyFrame(3)); });
  const std::size_t n = shared.read([](const orb::Map& map) { return map.keyFrames().size(); });
  EXPECT_EQ(n, 1U);
  EXPECT_TRUE(shared.read([k](const orb::Map& map) { return map.keyFrame(k) != nullptr; }));
}

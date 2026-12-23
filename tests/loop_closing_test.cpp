// Loop closing on a synthetic ring: keyframes on a circle look outward at landmarks on a larger circle, the estimated
// poses drift step by step, and the trajectory goes a little more than once around so that the last keyframes see the
// landmarks of the first ones again (as duplicate map points). Also the matching helpers on their own.
#include "loop/loop_closing.hpp"

#include "bow/vocabulary.hpp"
#include "bow_test_util.hpp"
#include "features/brief_pattern.hpp"
#include "loop/loop_matching.hpp"
#include "loop/sim3_solver.hpp"
#include "map/keyframe.hpp"
#include "map/map.hpp"

#include <gtest/gtest.h>
#include <opencv2/core.hpp>
#include <sophus/se3.hpp>

#include <Eigen/Core>
#include <Eigen/Geometry>
#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <numbers>
#include <random>
#include <set>
#include <stop_token>
#include <utility>
#include <vector>

namespace orb {
namespace {

constexpr double kFocal = 435.0;
constexpr double kCenterU = 367.0;
constexpr double kCenterV = 252.0;
constexpr double kBaselineFocal = 47.9;
constexpr double kImageWidth = 2.0 * kCenterU;
constexpr double kImageHeight = 2.0 * kCenterV;
constexpr double kCameraRadius = 4.0;
constexpr double kLandmarkRadiusMin = 9.0;
constexpr double kLandmarkRadiusMax = 14.0;
constexpr double kLandmarkHeight = 2.0;
constexpr int kLandmarksPerDegree = 2;
constexpr double kStepDegrees = 10.0;
constexpr double kDegrees = std::numbers::pi / 180.0;
constexpr double kMinDepth = 1.0;

struct Landmark final {
  Eigen::Vector3d position;
  bowtest::Descriptor descriptor;
};

// Error of each estimated step in the camera frame (Sophus tangent: translation, rotation): the estimated motion
// between two keyframes is the true one followed by exp(step), a constant error in the frame of the camera.
Eigen::Matrix<double, 6, 1> driftStep() {
  Eigen::Matrix<double, 6, 1> step;
  step << 0.01, -0.006, 0.003, 0.0008, -0.001, 0.004;
  return step;
}

// Camera `index` on the circle, looking outward (z = radial, x = clockwise tangent, y = down).
Sophus::SE3d trueTwc(int index) {
  const double angle = static_cast<double>(index) * kStepDegrees * kDegrees;
  const Eigen::Vector3d radial(std::cos(angle), std::sin(angle), 0.0);
  const Eigen::Vector3d down(0.0, 0.0, -1.0);
  Eigen::Matrix3d rotation;
  rotation.col(0) = down.cross(radial);
  rotation.col(1) = down;
  rotation.col(2) = radial;
  return {Sophus::SO3d(Eigen::Quaterniond(rotation)), kCameraRadius * radial};
}

// World-frame drift of keyframe `index`: Twc_estimated = drift * Twc_true. Accumulates the steps along the ring.
Sophus::SE3d drift(int index) {
  Sophus::SE3d estimated = trueTwc(0);
  for (int k = 0; k < index; ++k) {
    estimated = estimated * (trueTwc(k).inverse() * trueTwc(k + 1)) * Sophus::SE3d::exp(driftStep());
  }
  return estimated * trueTwc(index).inverse();
}

class Ring final {
 public:
  Ring() : voc(bowtest::tinyVocabulary()) {
    std::mt19937 rng(7);  // NOLINT(bugprone-random-generator-seed): deterministic test
    std::uniform_real_distribution<double> radius(kLandmarkRadiusMin, kLandmarkRadiusMax);
    std::uniform_real_distribution<double> height(-kLandmarkHeight, kLandmarkHeight);
    std::uniform_int_distribution<int> word(0, bowtest::kWords - 1);
    const int count = 360 * kLandmarksPerDegree;
    for (int i = 0; i < count; ++i) {
      const double angle = (static_cast<double>(i) / kLandmarksPerDegree) * kDegrees;
      const double r = radius(rng);
      landmarks.push_back({.position = {r * std::cos(angle), r * std::sin(angle), height(rng)},
                           .descriptor = bowtest::leafDescriptor(word(rng), rng)});
    }
    lastPoint.assign(landmarks.size(), MapPointId{});
    lastSeenBy.assign(landmarks.size(), -1);
  }

  /// Adds keyframe `index` to the map (its true pose drifted by `drift(index)`), observing every landmark it sees:
  /// the point of a landmark continues if the previous keyframe saw it, otherwise a new (duplicate) point starts.
  KeyFrameId addKeyFrame(SharedMap& shared, int index) {
    return shared.write([&](Map& map) { return addKeyFrameTo(map, index); });
  }

  [[nodiscard]] const Vocabulary& vocabulary() const { return voc; }

 private:
  KeyFrameId addKeyFrameTo(Map& map, int index) {
    const Sophus::SE3d tcwTrue = trueTwc(index).inverse();
    const Sophus::SE3d tcwEstimate = tcwTrue * drift(index).inverse();  // so that tcwEstimate * (D X) = tcwTrue * X
    KeyFrame keyFrame;
    keyFrame.tcw = tcwEstimate;
    keyFrame.camera = {.fx = kFocal, .fy = kFocal, .cx = kCenterU, .cy = kCenterV, .bf = kBaselineFocal};
    keyFrame.scaleFactors = {1.0F, 1.2F, 1.44F};
    std::vector<std::size_t> seen;
    for (std::size_t i = 0; i < landmarks.size(); ++i) {
      const Eigen::Vector3d inCamera = tcwTrue * landmarks.at(i).position;
      if (inCamera.z() < kMinDepth) {
        continue;
      }
      const Eigen::Vector2d pixel = keyFrame.camera.project(inCamera);
      if (pixel.x() < 0.0 || pixel.x() >= kImageWidth || pixel.y() < 0.0 || pixel.y() >= kImageHeight) {
        continue;
      }
      cv::KeyPoint keypoint;
      keypoint.pt = {static_cast<float>(pixel.x()), static_cast<float>(pixel.y())};
      keyFrame.keypoints.push_back(keypoint);
      keyFrame.uRight.push_back(static_cast<float>(pixel.x() - (kBaselineFocal / inCamera.z())));
      keyFrame.depth.push_back(static_cast<float>(inCamera.z()));
      seen.push_back(i);
    }
    keyFrame.descriptors = cv::Mat(static_cast<int>(seen.size()), kDescriptorBytes, CV_8UC1);
    for (std::size_t k = 0; k < seen.size(); ++k) {
      const auto& descriptor = landmarks.at(seen.at(k)).descriptor;
      std::copy(descriptor.begin(), descriptor.end(), keyFrame.descriptors.ptr<std::uint8_t>(static_cast<int>(k)));
    }
    auto bow = voc.transform({keyFrame.descriptors.ptr<std::uint8_t>(), seen.size() * kDescriptorBytes});
    const KeyFrameId id = map.addKeyFrame(std::move(keyFrame));
    map.setKeyFrameBow(id, std::move(bow.bow), std::move(bow.features));

    std::vector<MapPointId> touched;
    for (std::size_t k = 0; k < seen.size(); ++k) {
      const std::size_t landmark = seen.at(k);
      const auto keypoint = static_cast<std::uint32_t>(k);
      if (lastSeenBy.at(landmark) == index - 1 && lastPoint.at(landmark).valid()) {
        map.addObservation(lastPoint.at(landmark), id, keypoint);
      } else {
        // Created in the drifted frame of this keyframe: tcwEstimate * X_est = tcwTrue * X_true.
        lastPoint.at(landmark) = map.addMapPoint(drift(index) * landmarks.at(landmark).position, id, keypoint);
      }
      lastSeenBy.at(landmark) = index;
      touched.push_back(lastPoint.at(landmark));
    }
    for (const MapPointId point : touched) {
      map.updateMapPoint(point);
    }
    map.updateCovisibility(id);
    return id;
  }

  Vocabulary voc;
  std::vector<Landmark> landmarks;
  std::vector<MapPointId> lastPoint;  // current point of each landmark
  std::vector<int> lastSeenBy;        // last keyframe index that saw it
};

// Mean distance between the estimated and the true camera centers over the keyframes `ids` (index = position) after the
// best rigid alignment, like the ATE: the correction may move the whole map (the loop keyframe is held, not the first).
double meanCenterError(const SharedMap& shared, const std::vector<KeyFrameId>& ids) {
  return shared.read([&](const Map& map) {
    std::vector<Eigen::Vector3d> estimated;
    std::vector<Eigen::Vector3d> truth;
    for (std::size_t i = 0; i < ids.size(); ++i) {
      const KeyFrame* keyFrame = map.keyFrame(ids.at(i));
      if (keyFrame == nullptr) {
        continue;
      }
      estimated.push_back(keyFrame->cameraCenter());
      truth.push_back(trueTwc(static_cast<int>(i)).translation());
    }
    const Sophus::Sim3d align = loop::Sim3Solver::alignHorn(estimated, truth, true);
    double sum = 0.0;
    for (std::size_t i = 0; i < ids.size(); ++i) {
      sum += (align * estimated.at(i) - truth.at(i)).norm();
    }
    return sum / static_cast<double>(ids.size());
  });
}

struct RingRun final {
  std::vector<KeyFrameId> keyFrames;
  std::vector<LoopClosingStats> stats;
  int loops = 0;
  double errorBefore = 0.0;  // mean center error when the first loop closed (before the correction)
  double errorAfter = 0.0;   // at the end
};

RingRun runRing(SharedMap& shared, Ring& ring, int numKeyFrames, bool globalBa, int minTotalMatches = 40) {
  LoopClosingParams params;
  params.globalBa = globalBa;
  params.minTotalMatches = minTotalMatches;
  LoopClosing closer(params);
  RingRun run;
  for (int index = 0; index < numKeyFrames; ++index) {
    run.keyFrames.push_back(ring.addKeyFrame(shared, index));
    if (closer.loopsClosed() == 0) {
      run.errorBefore = meanCenterError(shared, run.keyFrames);
    }
    run.stats.push_back(closer.processKeyFrame(shared, run.keyFrames.back()));
  }
  run.loops = closer.loopsClosed();
  run.errorAfter = meanCenterError(shared, run.keyFrames);
  return run;
}

constexpr int kFullLoop = 40;  // 400 degrees: the last keyframes see the first ones again (the loop closes at the end)
constexpr int kOpenArc = 24;   // 240 degrees: no revisit

}  // namespace

TEST(LoopClosing, ClosesTheLoopAndRemovesDrift) {
  Ring ring;
  SharedMap shared;
  const RingRun run = runRing(shared, ring, kFullLoop, true);
  ASSERT_GE(run.loops, 1);
  const auto closedAt = std::ranges::find_if(run.stats, [](const LoopClosingStats& s) { return s.closed; });
  ASSERT_NE(closedAt, run.stats.end());
  // The loop keyframe is one of the first ones (the landmarks of the start of the ring).
  const auto loopIndex = std::ranges::find(run.keyFrames, closedAt->loopKeyFrame) - run.keyFrames.begin();
  EXPECT_LT(loopIndex, 6);
  EXPECT_GE(closedAt->sim3Inliers, 20);
  EXPECT_GE(closedAt->totalMatches, 40);
  EXPECT_TRUE(closedAt->globalBaRan);
  // The drift grows to a few decimetres; after the correction and the global BA the trajectory sits on the truth.
  EXPECT_GT(run.errorBefore, 0.05);
  EXPECT_LT(run.errorAfter, 0.05);
  shared.read([](const Map& map) { EXPECT_TRUE(map.invariantViolations().empty()); });
}

TEST(LoopClosing, EssentialGraphAloneReducesTheDrift) {
  Ring ring;
  SharedMap shared;
  const RingRun run = runRing(shared, ring, kFullLoop, false);
  ASSERT_GE(run.loops, 1);
  EXPECT_FALSE(std::ranges::any_of(run.stats, [](const LoopClosingStats& s) { return s.globalBaRan; }));
  // The pose graph spreads the loop error along the chain: better, not exact (the global BA does the rest).
  EXPECT_LT(run.errorAfter, 0.7 * run.errorBefore);
  shared.read([](const Map& map) { EXPECT_TRUE(map.invariantViolations().empty()); });
}

TEST(LoopClosing, GuidedSearchUsesTheOriginalHammingLimit) {
  EXPECT_EQ(LoopClosingParams{}.sim3MaxDescriptorDistance, 100);  // TH_HIGH of SearchBySim3
}

TEST(LoopClosing, NoLoopOnAnOpenArc) {
  Ring ring;
  SharedMap shared;
  const RingRun run = runRing(shared, ring, kOpenArc, true);
  EXPECT_EQ(run.loops, 0);
  EXPECT_FALSE(std::ranges::any_of(run.stats, [](const LoopClosingStats& s) { return s.loopFound; }));
}

// A geometrically valid Sim3 that the projection of the loop neighborhood supports with too few matches is rejected:
// the loop is detected (the candidate and the Sim3 pass) but never closed.
TEST(LoopClosing, RejectsALoopWithTooFewTotalMatches) {
  Ring ring;
  SharedMap shared;
  const RingRun run = runRing(shared, ring, kFullLoop, true, /*minTotalMatches=*/100000);
  EXPECT_EQ(run.loops, 0);
  EXPECT_FALSE(std::ranges::any_of(run.stats, [](const LoopClosingStats& s) { return s.closed; }));
  EXPECT_TRUE(std::ranges::any_of(run.stats, [](const LoopClosingStats& s) { return s.withMatches > 0; }));
  EXPECT_FALSE(std::ranges::any_of(run.stats, [](const LoopClosingStats& s) { return s.loopFound; }));
}

// A stopped essential graph leaves the loop unrecorded: not counted as closed, so a later keyframe can find it again.
TEST(LoopClosing, StoppedEssentialGraphDoesNotRecordTheLoop) {
  Ring ring;
  SharedMap shared;
  LoopClosing closer{LoopClosingParams{}};
  std::stop_source stop;
  stop.request_stop();
  std::vector<LoopClosingStats> stats;
  for (int index = 0; index < kFullLoop; ++index) {
    stats.push_back(closer.processKeyFrame(shared, ring.addKeyFrame(shared, index), stop.get_token()));
  }
  EXPECT_TRUE(std::ranges::any_of(stats, [](const LoopClosingStats& s) { return s.loopFound && s.correctionFailed; }));
  EXPECT_FALSE(std::ranges::any_of(stats, [](const LoopClosingStats& s) { return s.closed; }));
  EXPECT_EQ(closer.loopsClosed(), 0);
}

TEST(LoopMatching, BagOfWordsMatchesTheSharedLandmarksOfNeighbors) {
  Ring ring;
  SharedMap shared;
  const KeyFrameId first = ring.addKeyFrame(shared, 0);
  const KeyFrameId second = ring.addKeyFrame(shared, 1);
  const loop::KeypointPairs pairs = shared.read([&](const Map& map) { return loop::matchByBow(map, first, second); });
  EXPECT_GT(pairs.size(), 50U);
  shared.read([&](const Map& map) {
    // The same landmark has the same point: both keypoints observe the same map point.
    const KeyFrame* a = map.keyFrame(first);
    const KeyFrame* b = map.keyFrame(second);
    ASSERT_NE(a, nullptr);
    ASSERT_NE(b, nullptr);
    for (const BowMatch& pair : pairs) {
      EXPECT_EQ(a->points.at(pair.first), b->points.at(pair.second));
    }
  });
}

TEST(LoopMatching, ProjectionWithTheTruePoseFindsThePointsAndAWrongPoseDoesNot) {
  Ring ring;
  SharedMap shared;
  const KeyFrameId first = ring.addKeyFrame(shared, 0);
  const KeyFrameId second = ring.addKeyFrame(shared, 1);
  shared.read([&](const Map& map) {
    const KeyFrame* target = map.keyFrame(second);
    ASSERT_NE(target, nullptr);
    const KeyFrame* source = map.keyFrame(first);
    ASSERT_NE(source, nullptr);
    const std::vector<MapPointId> candidates = source->points;
    // The estimated pose of the target is consistent with the (drifted) points up to the step drift: a few pixels.
    std::vector<MapPointId> matched;
    const int found = loop::searchByProjectionWithPose(map, second, target->tcw, candidates, matched, 10.0F);
    EXPECT_GT(found, 50);
    EXPECT_EQ(matched.size(), target->keypoints.size());
    // Points already in `matched` are not matched again.
    EXPECT_EQ(loop::searchByProjectionWithPose(map, second, target->tcw, candidates, matched, 10.0F), 0);

    // Half a metre sideways: the points project far from their keypoints.
    const Sophus::SE3d moved = Sophus::SE3d(Sophus::SO3d(), Eigen::Vector3d(2.0, 0.0, 0.0)) * target->tcw;
    std::vector<MapPointId> wrong;
    EXPECT_LT(loop::searchByProjectionWithPose(map, second, moved, candidates, wrong, 10.0F), found / 4);
  });
}

TEST(LoopMatching, GuidedSearchFindsPairsBeyondTheGivenOnes) {
  Ring ring;
  SharedMap shared;
  const KeyFrameId first = ring.addKeyFrame(shared, 0);
  const KeyFrameId second = ring.addKeyFrame(shared, 1);
  shared.read([&](const Map& map) {
    // t12 maps camera 2 into camera 1.
    const Sophus::SE3d t12 = map.keyFrame(first)->tcw * map.keyFrame(second)->tcw.inverse();
    const loop::KeypointPairs all = loop::matchByBow(map, first, second);
    ASSERT_GT(all.size(), 20U);
    const loop::KeypointPairs few(all.begin(), all.begin() + 10);
    const loop::KeypointPairs more = loop::searchBySim3(map, first, second, t12, few);
    EXPECT_GT(more.size(), few.size());
    std::set<std::uint32_t> taken;
    for (const BowMatch& pair : few) {
      taken.insert(pair.first);
    }
    for (const BowMatch& pair : more) {
      EXPECT_FALSE(taken.contains(pair.first));
    }
  });
}

// A target keypoint that an existing pair already holds is not hidden from the search: the source point matches it (its
// best match), and the pair is then rejected because that keypoint is taken. With the keypoint hidden the point would
// fall back to its second-best neighbor and form a pair with it.
TEST(LoopMatching, GuidedSearchDoesNotFallBackToTheNextKeypointWhenTheBestIsTaken) {
  using bowtest::Descriptor;
  const auto makeKeyFrame = [](const std::vector<Eigen::Vector2d>& pixels, const std::vector<Descriptor>& descriptors) {
    KeyFrame keyFrame;
    keyFrame.tcw = Sophus::SE3d();
    keyFrame.camera = {.fx = kFocal, .fy = kFocal, .cx = kCenterU, .cy = kCenterV, .bf = kBaselineFocal};
    keyFrame.scaleFactors = {1.0F, 1.2F, 1.44F};
    keyFrame.descriptors = cv::Mat(static_cast<int>(pixels.size()), kDescriptorBytes, CV_8UC1);
    for (std::size_t i = 0; i < pixels.size(); ++i) {
      cv::KeyPoint keypoint;
      keypoint.pt = {static_cast<float>(pixels.at(i).x()), static_cast<float>(pixels.at(i).y())};
      keyFrame.keypoints.push_back(keypoint);
      keyFrame.uRight.push_back(-1.0F);
      keyFrame.depth.push_back(-1.0F);
      std::ranges::copy(descriptors.at(i), keyFrame.descriptors.ptr<std::uint8_t>(static_cast<int>(i)));
    }
    return keyFrame;
  };
  std::mt19937 rng(11);  // NOLINT(bugprone-random-generator-seed): deterministic test
  const Descriptor shared = bowtest::leafDescriptor(1, rng);
  Descriptor nearby = shared;
  nearby[0] ^= 1U;  // one bit away: the second-best match of `shared`
  const Descriptor other = bowtest::leafDescriptor(20, rng);
  const Eigen::Vector3d pointShared(0.0, 0.0, 5.0);
  const Eigen::Vector2d pixel(kCenterU + (kFocal * pointShared.x() / pointShared.z()),
                              kCenterV + (kFocal * pointShared.y() / pointShared.z()));

  SharedMap map;
  KeyFrameId first;
  KeyFrameId second;
  map.write([&](Map& writable) {
    // Keyframe 1: keypoint 0 sees the shared point, keypoint 1 a point far away from everything in keyframe 2.
    first = writable.addKeyFrame(makeKeyFrame({pixel, {50.0, 50.0}}, {shared, other}));
    // Keyframe 2: keypoint 0 (best match, taken below) and keypoint 1 (one pixel away, second best) both at the shared
    // point's projection; keypoint 1 observes the same point, keypoint 0 a point that projects far from keyframe 1's.
    second = writable.addKeyFrame(makeKeyFrame({pixel, pixel + Eigen::Vector2d(1.0, 0.0)}, {shared, nearby}));
    const MapPointId shared0 = writable.addMapPoint(pointShared, first, 0);
    const MapPointId far1 = writable.addMapPoint(Eigen::Vector3d(-3.0, -2.0, 5.0), first, 1);
    const MapPointId decoy = writable.addMapPoint(Eigen::Vector3d(3.0, 2.0, 5.0), second, 0);
    writable.addObservation(shared0, second, 1);
    for (const MapPointId id : {shared0, far1, decoy}) {
      writable.updateMapPoint(id);
    }
  });
  map.read([&](const Map& readable) {
    const loop::KeypointPairs existing = {{.first = 1, .second = 0, .distance = 0}};  // holds keypoint 0 of keyframe 2
    const loop::KeypointPairs more = loop::searchBySim3(readable, first, second, Sophus::SE3d(), existing);
    EXPECT_TRUE(more.empty());
  });
}

}  // namespace orb

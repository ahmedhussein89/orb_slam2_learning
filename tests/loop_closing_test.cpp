// Loop closing on a synthetic ring: keyframes on a circle look outward at landmarks on a larger circle, the estimated
// poses drift step by step, and the trajectory goes a little more than once around so that the last keyframes see the
// landmarks of the first ones again (as duplicate map points). Also the matching helpers on their own.
#include "loop/loop_closing.hpp"

#include "bow/vocabulary.hpp"
#include "bow_test_util.hpp"
#include "features/bow_matching.hpp"
#include "features/brief_pattern.hpp"
#include "loop/loop_matching.hpp"
#include "loop/sim3_solver.hpp"
#include "map/keyframe.hpp"
#include "map/map.hpp"
#include "map/map_point.hpp"

#include <gtest/gtest.h>
#include <opencv2/core/hal/interface.h>
#include <opencv2/core/mat.hpp>
#include <opencv2/core/types.hpp>
#include <sophus/se3.hpp>
#include <sophus/sim3.hpp>
#include <sophus/so3.hpp>

#include <Eigen/Core>
#include <Eigen/Geometry>
#include <algorithm>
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
constexpr unsigned kRingSeed = 7;
constexpr unsigned kMatchingSeed = 11;
constexpr float kScaleLevel1 = 1.2F;
constexpr float kScaleLevel2 = 1.44F;
constexpr double kFarPixel = 50.0;
constexpr int kTangentSize = 6;
// Per-step drift: translation (x, y, z), then rotation (x, y, z).
constexpr double kDriftTx = 0.01;
constexpr double kDriftTy = -0.006;
constexpr double kDriftTz = 0.003;
constexpr double kDriftRx = 0.0008;
constexpr double kDriftRy = -0.001;
constexpr double kDriftRz = 0.004;

struct Landmark final {
  Eigen::Vector3d position;
  bowtest::Descriptor descriptor;
};

// Error of each estimated step in the camera frame (Sophus tangent: translation, rotation): the estimated motion
// between two keyframes is the true one followed by exp(step), a constant error in the frame of the camera.
Eigen::Matrix<double, kTangentSize, 1> driftStep() {
  Eigen::Matrix<double, kTangentSize, 1> step;
  step << kDriftTx, kDriftTy, kDriftTz, kDriftRx, kDriftRy, kDriftRz;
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
    std::mt19937 rng(kRingSeed);  // NOLINT(bugprone-random-generator-seed): deterministic test
    std::uniform_real_distribution<double> radius(kLandmarkRadiusMin, kLandmarkRadiusMax);
    std::uniform_real_distribution<double> height(-kLandmarkHeight, kLandmarkHeight);
    std::uniform_int_distribution<int> word(0, bowtest::kWords - 1);
    const int count = 360 * kLandmarksPerDegree;
    for (int i = 0; i < count; ++i) {
      const double angle = (static_cast<double>(i) / kLandmarksPerDegree) * kDegrees;
      const double landmarkRadius = radius(rng);
      landmarks.push_back(
          {.position = {landmarkRadius * std::cos(angle), landmarkRadius * std::sin(angle), height(rng)},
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
    keyFrame.scaleFactors = {1.0F, kScaleLevel1, kScaleLevel2};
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
      std::ranges::copy(descriptor, keyFrame.descriptors.ptr<std::uint8_t>(static_cast<int>(k)));
    }
    auto bow = voc.transform({keyFrame.descriptors.ptr<std::uint8_t>(), seen.size() * kDescriptorBytes});
    const KeyFrameId keyFrameId = map.addKeyFrame(std::move(keyFrame));
    map.setKeyFrameBow(keyFrameId, std::move(bow.bow), std::move(bow.features));

    std::vector<MapPointId> touched;
    for (std::size_t k = 0; k < seen.size(); ++k) {
      const std::size_t landmark = seen.at(k);
      const auto keypoint = static_cast<std::uint32_t>(k);
      if (lastSeenBy.at(landmark) == index - 1 && lastPoint.at(landmark).valid()) {
        map.addObservation(lastPoint.at(landmark), keyFrameId, keypoint);
      } else {
        // Created in the drifted frame of this keyframe: tcwEstimate * X_est = tcwTrue * X_true.
        lastPoint.at(landmark) = map.addMapPoint(drift(index) * landmarks.at(landmark).position, keyFrameId, keypoint);
      }
      lastSeenBy.at(landmark) = index;
      touched.push_back(lastPoint.at(landmark));
    }
    for (const MapPointId point : touched) {
      map.updateMapPoint(point);
    }
    map.updateCovisibility(keyFrameId);
    return keyFrameId;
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
constexpr std::ptrdiff_t kMaxLoopKeyFrameIndex = 6;
constexpr int kMinSim3Inliers = 20;
constexpr int kMinTotalMatches = 40;
constexpr double kMinDrift = 0.05;
constexpr double kMaxResidual = 0.05;
constexpr double kPoseGraphGain = 0.7;
constexpr int kNeverEnoughMatches = 100000;

}  // namespace

namespace {

void expectMapConsistent(const SharedMap& shared) {
  shared.read([](const Map& map) { EXPECT_TRUE(map.invariantViolations().empty()); });
}

// The loop keyframe is one of the first ones (the landmarks of the start of the ring), with a confirmed Sim3.
void expectLoopToTheStartOfTheRing(const RingRun& run) {
  const auto closedAt = std::ranges::find_if(run.stats, [](const LoopClosingStats& stat) { return stat.closed; });
  ASSERT_NE(closedAt, run.stats.end());
  const auto loopIndex = std::ranges::find(run.keyFrames, closedAt->loopKeyFrame) - run.keyFrames.begin();
  EXPECT_LT(loopIndex, kMaxLoopKeyFrameIndex);
  EXPECT_GE(closedAt->sim3Inliers, kMinSim3Inliers);
  EXPECT_GE(closedAt->totalMatches, kMinTotalMatches);
  EXPECT_TRUE(closedAt->globalBaRan);
}

}  // namespace

TEST(LoopClosing, ClosesTheLoopAndRemovesDrift) {
  Ring ring;
  SharedMap shared;
  const RingRun run = runRing(shared, ring, kFullLoop, true);
  ASSERT_GE(run.loops, 1);
  expectLoopToTheStartOfTheRing(run);
  // The drift grows to a few decimetres; after the correction and the global BA the trajectory sits on the truth.
  EXPECT_GT(run.errorBefore, kMinDrift);
  EXPECT_LT(run.errorAfter, kMaxResidual);
  expectMapConsistent(shared);
}

TEST(LoopClosing, EssentialGraphAloneReducesTheDrift) {
  Ring ring;
  SharedMap shared;
  const RingRun run = runRing(shared, ring, kFullLoop, false);
  ASSERT_GE(run.loops, 1);
  EXPECT_FALSE(std::ranges::any_of(run.stats, [](const LoopClosingStats& stat) { return stat.globalBaRan; }));
  // The pose graph spreads the loop error along the chain: better, not exact (the global BA does the rest).
  EXPECT_LT(run.errorAfter, kPoseGraphGain * run.errorBefore);
  expectMapConsistent(shared);
}

TEST(LoopClosing, GuidedSearchUsesTheOriginalHammingLimit) {
  EXPECT_EQ(LoopClosingParams{}.sim3MaxDescriptorDistance, 100);  // TH_HIGH of SearchBySim3
}

TEST(LoopClosing, NoLoopOnAnOpenArc) {
  Ring ring;
  SharedMap shared;
  const RingRun run = runRing(shared, ring, kOpenArc, true);
  EXPECT_EQ(run.loops, 0);
  EXPECT_FALSE(std::ranges::any_of(run.stats, [](const LoopClosingStats& stat) { return stat.loopFound; }));
}

// A geometrically valid Sim3 that the projection of the loop neighborhood supports with too few matches is rejected:
// the loop is detected (the candidate and the Sim3 pass) but never closed.
TEST(LoopClosing, RejectsALoopWithTooFewTotalMatches) {
  Ring ring;
  SharedMap shared;
  const RingRun run = runRing(shared, ring, kFullLoop, true, /*minTotalMatches=*/kNeverEnoughMatches);
  EXPECT_EQ(run.loops, 0);
  EXPECT_FALSE(std::ranges::any_of(run.stats, [](const LoopClosingStats& stat) { return stat.closed; }));
  EXPECT_TRUE(std::ranges::any_of(run.stats, [](const LoopClosingStats& stat) { return stat.withMatches > 0; }));
  EXPECT_FALSE(std::ranges::any_of(run.stats, [](const LoopClosingStats& stat) { return stat.loopFound; }));
}

// A stopped essential graph leaves the loop unrecorded: not counted as closed, so a later keyframe can find it again.
TEST(LoopClosing, StoppedEssentialGraphDoesNotRecordTheLoop) {
  Ring ring;
  SharedMap shared;
  LoopClosing closer{LoopClosingParams{}};
  const std::stop_source stop;
  stop.request_stop();
  std::vector<LoopClosingStats> stats;
  stats.reserve(kFullLoop);
  for (int index = 0; index < kFullLoop; ++index) {
    stats.push_back(closer.processKeyFrame(shared, ring.addKeyFrame(shared, index), stop.get_token()));
  }
  EXPECT_TRUE(
      std::ranges::any_of(stats, [](const LoopClosingStats& stat) { return stat.loopFound && stat.correctionFailed; }));
  EXPECT_FALSE(std::ranges::any_of(stats, [](const LoopClosingStats& stat) { return stat.closed; }));
  EXPECT_EQ(closer.loopsClosed(), 0);
}

// ---- Global BA on its own thread (LoopClosingParams::threadedGlobalBa) ----

namespace {

LoopClosingParams threadedParams() {
  LoopClosingParams params;
  params.threadedGlobalBa = true;
  return params;
}

// Feeds the ring to `closer` until a loop closes (the global BA thread starts then). Returns false if none closed.
bool runUntilLoopCloses(SharedMap& shared, Ring& ring, LoopClosing& closer, std::vector<KeyFrameId>& ids,
                        LoopClosingStats& closing) {
  for (int index = 0; index < kFullLoop; ++index) {
    ids.push_back(ring.addKeyFrame(shared, index));
    const LoopClosingStats stats = closer.processKeyFrame(shared, ids.back());
    if (stats.closed) {
      closing = stats;
      return true;
    }
  }
  return false;
}

// A keyframe 5 cm to the side of `source` that sees the same points (the keypoints of `source` are reused), except for
// its last 10 keypoints, which start new points of its own 5 m in front of it. Stands for a keyframe that local mapping
// adds while the global BA runs.
constexpr double kFollowerShift = 0.05;
constexpr double kOwnPointSpacing = 0.1;
constexpr double kOwnPointDepth = 5.0;
constexpr double kMaxCenterError = 0.05;
constexpr double kPoseTolerance = 1e-9;

KeyFrameId addFollower(SharedMap& shared, KeyFrameId source) {
  return shared.write([&](Map& map) {
    const KeyFrame* from = map.keyFrame(source);
    if (from == nullptr) {
      ADD_FAILURE() << "source keyframe is missing";
      return KeyFrameId{};
    }
    KeyFrame keyFrame = *from;
    keyFrame.points.clear();
    keyFrame.covisibility.clear();
    keyFrame.children.clear();
    keyFrame.parent = KeyFrameId{};
    keyFrame.tcw = Sophus::SE3d(Sophus::SO3d(), Eigen::Vector3d(-kFollowerShift, 0.0, 0.0)) * from->tcw;
    const std::vector<MapPointId> sharedPoints = from->points;
    const Sophus::SE3d twc = keyFrame.tcw.inverse();
    const KeyFrameId followerId = map.addKeyFrame(std::move(keyFrame));
    const std::size_t count = sharedPoints.size();
    constexpr std::size_t kOwn = 10;
    EXPECT_GT(count, kOwn);
    std::vector<MapPointId> touched;
    for (std::size_t k = 0; k < count; ++k) {
      const auto keypoint = static_cast<std::uint32_t>(k);
      if (k + kOwn < count) {
        const MapPointId pointId = sharedPoints.at(k);
        if (map.mapPoint(pointId) != nullptr) {
          map.addObservation(pointId, followerId, keypoint);
          touched.push_back(pointId);
        }
      } else {
        const Eigen::Vector3d own(kOwnPointSpacing * static_cast<double>(k), 0.0, kOwnPointDepth);
        touched.push_back(map.addMapPoint(twc * own, followerId, keypoint));
      }
    }
    for (const MapPointId point : touched) {
      map.updateMapPoint(point);
    }
    map.updateCovisibility(followerId);
    return followerId;
  });
}

}  // namespace

TEST(LoopClosingThreadedBa, IsOffByDefaultAndTheDefaultRunIsSynchronous) {
  EXPECT_FALSE(LoopClosingParams{}.threadedGlobalBa);
  Ring ring;
  SharedMap shared;
  LoopClosing closer{LoopClosingParams{}};
  std::vector<KeyFrameId> ids;
  LoopClosingStats closing;
  ASSERT_TRUE(runUntilLoopCloses(shared, ring, closer, ids, closing));
  EXPECT_TRUE(closing.globalBaRan);
  EXPECT_FALSE(closing.globalBaStarted);
  EXPECT_FALSE(closer.globalBaRunning());
  EXPECT_FALSE(closer.lastGlobalBa().has_value());
}

namespace {

// Waits for the BA thread and returns its outcome (an empty one, with a failure recorded, if none was stored).
GlobalBaOutcome waitForOutcome(LoopClosing& closer) {
  closer.waitForGlobalBa();
  const auto outcome = closer.lastGlobalBa();
  EXPECT_TRUE(outcome.has_value());
  return outcome.value_or(GlobalBaOutcome{});
}

}  // namespace

TEST(LoopClosingThreadedBa, MergesTheResultAndRemovesTheDrift) {
  Ring ring;
  SharedMap shared;
  LoopClosing closer{threadedParams()};
  std::vector<KeyFrameId> ids;
  LoopClosingStats closing;
  ASSERT_TRUE(runUntilLoopCloses(shared, ring, closer, ids, closing));
  EXPECT_TRUE(closing.globalBaStarted);
  EXPECT_FALSE(closing.globalBaRan);
  const GlobalBaOutcome result = waitForOutcome(closer);
  EXPECT_FALSE(closer.globalBaRunning());
  EXPECT_TRUE(result.merged);
  EXPECT_FALSE(result.stopped);
  EXPECT_EQ(closer.globalBaMerges(), 1);
  EXPECT_EQ(result.keyFramesUpdated, static_cast<int>(ids.size()));
  EXPECT_EQ(result.keyFramesPropagated, 0);
  EXPECT_LT(meanCenterError(shared, ids), kMaxCenterError);
  expectMapConsistent(shared);
}

namespace {

// What a follower looked like before the merge: its pose, its parent's pose and the points it created (in its camera).
struct FollowerBefore final {
  KeyFrameId id;
  KeyFrameId parent;
  Sophus::SE3d tcw;
  Sophus::SE3d parentTcw;
  std::vector<std::pair<MapPointId, Eigen::Vector3d>> ownPoints;
};

std::vector<FollowerBefore> captureFollowers(SharedMap& shared, const std::vector<KeyFrameId>& followers) {
  std::vector<FollowerBefore> before;
  shared.read([&](const Map& map) {
    for (const KeyFrameId followerId : followers) {
      const KeyFrame* keyFrame = map.keyFrame(followerId);
      const KeyFrame* parent = keyFrame != nullptr ? map.keyFrame(keyFrame->parent) : nullptr;
      if (keyFrame == nullptr || parent == nullptr) {
        ADD_FAILURE() << "follower or parent is missing";
        continue;
      }
      FollowerBefore entry{.id = followerId,
                           .parent = keyFrame->parent,
                           .tcw = keyFrame->tcw,
                           .parentTcw = parent->tcw,
                           .ownPoints = {}};
      map.mapPoints().forEach([&](MapPointId pointId, const MapPoint& point) {
        if (point.referenceKeyFrame == followerId) {
          entry.ownPoints.emplace_back(pointId, keyFrame->tcw * point.positionW);
        }
      });
      before.push_back(std::move(entry));
    }
  });
  return before;
}

// Number of own points of `entry` that survived, after checking that they kept their place in the follower's camera.
std::size_t checkOwnPoints(const Map& map, const FollowerBefore& entry, const KeyFrame& keyFrame) {
  std::size_t kept = 0;
  for (const auto& [pointId, inCamera] : entry.ownPoints) {
    const MapPoint* point = map.mapPoint(pointId);
    if (point != nullptr) {
      EXPECT_LT((keyFrame.tcw * point->positionW - inCamera).norm(), kPoseTolerance);
      ++kept;
    }
  }
  return kept;
}

// Checks one follower and returns the number of its own points that survived.
std::size_t checkFollower(const Map& map, const FollowerBefore& entry) {
  const KeyFrame* keyFrame = map.keyFrame(entry.id);
  const KeyFrame* parent = map.keyFrame(entry.parent);
  if (keyFrame == nullptr || parent == nullptr) {
    ADD_FAILURE() << "follower or parent is missing";
    return 0;
  }
  // The pose relative to the parent is what it was: Tchild,parent(old) * Tparent(corrected).
  const Sophus::SE3d relativeBefore = entry.tcw * entry.parentTcw.inverse();
  const Sophus::SE3d relativeAfter = keyFrame->tcw * parent->tcw.inverse();
  EXPECT_LT((relativeBefore.inverse() * relativeAfter).log().norm(), kPoseTolerance);
  return checkOwnPoints(map, entry, *keyFrame);
}

void expectFollowersKeptTheirPlace(SharedMap& shared, const std::vector<FollowerBefore>& before) {
  shared.read([&](const Map& map) {
    std::size_t propagatedPoints = 0;
    for (const FollowerBefore& entry : before) {
      propagatedPoints += checkFollower(map, entry);
    }
    EXPECT_GT(propagatedPoints, 0U);
    EXPECT_TRUE(map.invariantViolations().empty());
  });
}

}  // namespace

// The merge is held back (the caller holds the mapping lock, as a local mapping step does) while two more keyframes
// arrive: they were not in the BA problem, so they follow their parent in the spanning tree, and so do their points.
TEST(LoopClosingThreadedBa, KeyFramesAddedWhileTheBaRunsFollowTheirParents) {
  Ring ring;
  SharedMap shared;
  LoopClosing closer{threadedParams()};
  auto hold = closer.holdMapping();
  std::vector<KeyFrameId> ids;
  LoopClosingStats closing;
  ASSERT_TRUE(runUntilLoopCloses(shared, ring, closer, ids, closing));
  const std::size_t inProblem = ids.size();
  ids.push_back(addFollower(shared, ids.back()));
  ids.push_back(addFollower(shared, ids.back()));

  const std::vector<KeyFrameId> followers(ids.begin() + static_cast<std::ptrdiff_t>(inProblem), ids.end());
  const std::vector<FollowerBefore> before = captureFollowers(shared, followers);
  ASSERT_FALSE(before.empty());
  const std::vector<KeyFrameId> onRing(ids.begin(), ids.begin() + static_cast<std::ptrdiff_t>(inProblem));
  const double errorBefore = meanCenterError(shared, onRing);

  hold.unlock();  // let the merge go
  const GlobalBaOutcome result = waitForOutcome(closer);
  EXPECT_TRUE(result.merged);
  EXPECT_EQ(result.keyFramesUpdated, static_cast<int>(inProblem));
  EXPECT_EQ(result.keyFramesPropagated, 2);
  EXPECT_GT(result.pointsPropagated, 0);
  EXPECT_GT(result.revisionsBehind, 0U);  // the map changed while the BA ran

  expectFollowersKeptTheirPlace(shared, before);
  EXPECT_LT(meanCenterError(shared, onRing), kMaxCenterError);  // the followers are not on the ring: judged by parents
  EXPECT_LT(meanCenterError(shared, onRing), errorBefore);
}

// A stop request (what a new loop does before it corrects the map) ends a global BA that waits to merge: nothing is
// merged, the map is untouched.
TEST(LoopClosingThreadedBa, StopRequestDiscardsTheResult) {
  Ring ring;
  SharedMap shared;
  LoopClosing closer{threadedParams()};
  auto hold = closer.holdMapping();  // the BA computes, then waits for this lock
  std::vector<KeyFrameId> ids;
  LoopClosingStats closing;
  ASSERT_TRUE(runUntilLoopCloses(shared, ring, closer, ids, closing));
  const std::uint64_t revision = shared.read([](const Map& map) { return map.revision(); });
  closer.stopGlobalBa();  // returns although `hold` is still held: the wait is stop-aware
  EXPECT_FALSE(closer.globalBaRunning());
  const GlobalBaOutcome result = waitForOutcome(closer);
  EXPECT_TRUE(result.stopped);
  EXPECT_FALSE(result.merged);
  EXPECT_EQ(closer.globalBaMerges(), 0);
  EXPECT_EQ(shared.read([](const Map& map) { return map.revision(); }), revision);
}

// The destructor stops and joins a BA that is still running; the map stays consistent and usable.
TEST(LoopClosingThreadedBa, DestructionJoinsTheThread) {
  Ring ring;
  SharedMap shared;
  std::vector<KeyFrameId> ids;
  {
    LoopClosing closer{threadedParams()};
    LoopClosingStats closing;
    ASSERT_TRUE(runUntilLoopCloses(shared, ring, closer, ids, closing));
    EXPECT_TRUE(closing.globalBaStarted);
  }
  shared.write([&](Map& map) { map.setKeyFramePose(ids.back(), Sophus::SE3d()); });  // no thread touches it any more
  expectMapConsistent(shared);
}

// Moving a LoopClosing (the tracker re-creates it when the map is dropped) keeps a running thread valid.
TEST(LoopClosingThreadedBa, SurvivesAMove) {
  Ring ring;
  SharedMap shared;
  LoopClosing first{threadedParams()};
  std::vector<KeyFrameId> ids;
  LoopClosingStats closing;
  ASSERT_TRUE(runUntilLoopCloses(shared, ring, first, ids, closing));
  LoopClosing second{std::move(first)};
  EXPECT_TRUE(waitForOutcome(second).merged);
  second = LoopClosing{threadedParams()};  // assigning over the old one joins it (nothing running here)
  EXPECT_EQ(second.loopsClosed(), 0);
}

namespace {

// The same landmark has the same point: both keypoints observe the same map point.
void expectPairsShareMapPoints(const Map& map, KeyFrameId first, KeyFrameId second, const loop::KeypointPairs& pairs) {
  const KeyFrame* firstFrame = map.keyFrame(first);
  const KeyFrame* secondFrame = map.keyFrame(second);
  ASSERT_NE(firstFrame, nullptr);
  ASSERT_NE(secondFrame, nullptr);
  for (const BowMatch& pair : pairs) {
    EXPECT_EQ(firstFrame->points.at(pair.first), secondFrame->points.at(pair.second));
  }
}

void expectProjectionFindsPoints(const Map& map, KeyFrameId first, KeyFrameId second) {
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
}

}  // namespace

TEST(LoopMatching, BagOfWordsMatchesTheSharedLandmarksOfNeighbors) {
  Ring ring;
  SharedMap shared;
  const KeyFrameId first = ring.addKeyFrame(shared, 0);
  const KeyFrameId second = ring.addKeyFrame(shared, 1);
  const loop::KeypointPairs pairs = shared.read([&](const Map& map) { return loop::matchByBow(map, first, second); });
  EXPECT_GT(pairs.size(), 50U);
  shared.read([&](const Map& map) { expectPairsShareMapPoints(map, first, second, pairs); });
}

TEST(LoopMatching, ProjectionWithTheTruePoseFindsThePointsAndAWrongPoseDoesNot) {
  Ring ring;
  SharedMap shared;
  const KeyFrameId first = ring.addKeyFrame(shared, 0);
  const KeyFrameId second = ring.addKeyFrame(shared, 1);
  shared.read([&](const Map& map) { expectProjectionFindsPoints(map, first, second); });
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
    keyFrame.scaleFactors = {1.0F, kScaleLevel1, kScaleLevel2};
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
  std::mt19937 rng(kMatchingSeed);  // NOLINT(bugprone-random-generator-seed): deterministic test
  const Descriptor shared = bowtest::leafDescriptor(1, rng);
  Descriptor nearby = shared;
  nearby.at(0) ^= 1U;  // one bit away: the second-best match of `shared`
  const Descriptor other = bowtest::leafDescriptor(20, rng);
  const Eigen::Vector3d pointShared(0.0, 0.0, 5.0);
  const Eigen::Vector2d pixel(kCenterU + (kFocal * pointShared.x() / pointShared.z()),
                              kCenterV + (kFocal * pointShared.y() / pointShared.z()));

  const Eigen::Vector2d farPixel(kFarPixel, kFarPixel);

  SharedMap map;
  KeyFrameId first;
  KeyFrameId second;
  map.write([&](Map& writable) {
    // Keyframe 1: keypoint 0 sees the shared point, keypoint 1 a point far away from everything in keyframe 2.
    first = writable.addKeyFrame(makeKeyFrame({pixel, farPixel}, {shared, other}));
    // Keyframe 2: keypoint 0 (best match, taken below) and keypoint 1 (one pixel away, second best) both at the shared
    // point's projection; keypoint 1 observes the same point, keypoint 0 a point that projects far from keyframe 1's.
    second = writable.addKeyFrame(makeKeyFrame({pixel, pixel + Eigen::Vector2d(1.0, 0.0)}, {shared, nearby}));
    const MapPointId shared0 = writable.addMapPoint(pointShared, first, 0);
    const MapPointId far1 = writable.addMapPoint(Eigen::Vector3d(-3.0, -2.0, 5.0), first, 1);
    const MapPointId decoy = writable.addMapPoint(Eigen::Vector3d(3.0, 2.0, 5.0), second, 0);
    writable.addObservation(shared0, second, 1);
    for (const MapPointId pointId : {shared0, far1, decoy}) {
      writable.updateMapPoint(pointId);
    }
  });
  map.read([&](const Map& readable) {
    const loop::KeypointPairs existing = {{.first = 1, .second = 0, .distance = 0}};  // holds keypoint 0 of keyframe 2
    const loop::KeypointPairs more = loop::searchBySim3(readable, first, second, Sophus::SE3d(), existing);
    EXPECT_TRUE(more.empty());
  });
}

}  // namespace orb

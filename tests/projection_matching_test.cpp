#include "features/projection_matching.hpp"

#include <gtest/gtest.h>
#include <opencv2/core.hpp>
#include <sophus/se3.hpp>

#include <Eigen/Core>
#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <vector>

namespace {

constexpr int kWidth = 752;
constexpr int kHeight = 480;
constexpr int kBytes = orb::kDescriptorBytes;

orb::StereoCamera euroc() { return {.fx = 435.2047, .fy = 435.2047, .cx = 367.4517, .cy = 252.2009, .bf = 47.9064}; }

using Descriptor = std::array<std::uint8_t, kBytes>;

Descriptor randomDescriptor(cv::RNG& rng) {
  Descriptor d{};
  for (auto& byte : d) byte = static_cast<std::uint8_t>(rng.uniform(0, 256));
  return d;
}

/// `descriptor` with its first `nBits` bits flipped: Hamming distance exactly nBits.
Descriptor flipBits(Descriptor descriptor, int nBits) {
  for (int bit = 0; bit < nBits; ++bit) {
    descriptor[static_cast<std::size_t>(bit / 8)] ^= static_cast<std::uint8_t>(1U << (bit % 8));
  }
  return descriptor;
}

/// A synthetic scene: the target frame's keypoints (with descriptors, grid, right-u) and candidates (3D points in the
/// world frame with descriptors, levels and angles), seen through the pose `tcw`.
struct Scene {
  std::vector<float> scales;
  Sophus::SE3d tcw;
  std::vector<cv::KeyPoint> keypoints;
  std::vector<Descriptor> keypointDescriptors;
  std::vector<float> uRight;
  std::vector<Eigen::Vector3d> pointsW;
  std::vector<Descriptor> pointDescriptors;
  std::vector<int> levels;
  std::vector<float> angles;
  std::vector<Eigen::Vector3d> normals;

  Scene() {
    for (int level = 0; level < 8; ++level) scales.push_back(static_cast<float>(std::pow(1.2, level)));
    // A pose that is not the identity: small rotation and translation.
    tcw = Sophus::SE3d(Sophus::SO3d::exp(Eigen::Vector3d(0.02, -0.03, 0.01)), Eigen::Vector3d(0.1, -0.05, 0.2));
  }

  /// Adds a point at pixel (u, v) of the target frame and depth z, and a keypoint at (u + du, v + dv) with the same
  /// descriptor, on pyramid level `level` (both). Returns the point index.
  std::size_t add(double u, double v, double z, const Descriptor& descriptor, int level = 0, double du = 0.0,
                  double dv = 0.0) {
    const orb::StereoCamera camera = euroc();
    const Eigen::Vector3d pointCam = camera.unproject(u, v, z);
    pointsW.push_back(tcw.inverse() * pointCam);
    pointDescriptors.push_back(descriptor);
    levels.push_back(level);
    angles.push_back(0.0F);
    normals.push_back((tcw.inverse().translation() - pointsW.back()).normalized());  // seen head-on

    cv::KeyPoint kp;
    kp.pt = {static_cast<float>(u + du), static_cast<float>(v + dv)};
    kp.octave = level;
    kp.angle = 0.0F;
    keypoints.push_back(kp);
    keypointDescriptors.push_back(descriptor);
    uRight.push_back(static_cast<float>(u + du - camera.bf / z));
    return pointsW.size() - 1;
  }

  /// A random scene of `n` points spread over the image (kept apart, so that neighbours do not interfere), all on level
  /// 0.
  void fillRandom(int n, std::uint64_t seed) {
    cv::RNG rng(seed);
    for (int i = 0; i < n; ++i) {
      add(rng.uniform(40.0, kWidth - 40.0), rng.uniform(40.0, kHeight - 40.0), rng.uniform(1.0, 8.0),
          randomDescriptor(rng));
    }
  }

  // The views below are rebuilt on demand: tests modify the vectors between calls.
  struct Built {
    cv::Mat descriptors;
    std::vector<std::uint8_t> candidateDescriptors;
    orb::KeypointGrid grid;
  };

  [[nodiscard]] Built build() const {
    Built b;
    b.descriptors = cv::Mat(static_cast<int>(keypoints.size()), kBytes, CV_8UC1);
    for (std::size_t i = 0; i < keypoints.size(); ++i) {
      std::copy(keypointDescriptors[i].begin(), keypointDescriptors[i].end(),
                b.descriptors.ptr<std::uint8_t>(static_cast<int>(i)));
    }
    for (const Descriptor& d : pointDescriptors) {
      b.candidateDescriptors.insert(b.candidateDescriptors.end(), d.begin(), d.end());
    }
    b.grid = orb::buildKeypointGrid(
        keypoints,
        {.minX = 0.0F, .maxX = static_cast<float>(kWidth), .minY = 0.0F, .maxY = static_cast<float>(kHeight)});
    return b;
  }

  [[nodiscard]] std::vector<orb::ProjectionMatch> search(const orb::ProjectionMatchParams& params = {},
                                                         bool withNormals = false, bool withRight = true) const {
    const Built b = build();
    const orb::ProjectionCandidates candidates{
        .pointsW = pointsW,
        .descriptors = b.candidateDescriptors,
        .levels = levels,
        .angles = angles,
        .normals = withNormals ? std::span<const Eigen::Vector3d>(normals) : std::span<const Eigen::Vector3d>()};
    const orb::ProjectionTarget target{.keypoints = keypoints,
                                       .descriptors = b.descriptors,
                                       .grid = b.grid,
                                       .uRight = withRight ? std::span<const float>(uRight) : std::span<const float>(),
                                       .scaleFactors = scales,
                                       .camera = euroc(),
                                       .tcw = tcw};
    return orb::searchByProjection(candidates, target, params);
  }
};

bool containsMatch(const std::vector<orb::ProjectionMatch>& matches, std::uint32_t candidate, std::uint32_t keypoint) {
  return std::ranges::any_of(
      matches, [&](const orb::ProjectionMatch& m) { return m.candidate == candidate && m.keypoint == keypoint; });
}

}  // namespace

TEST(SearchByProjection, FindsEveryProjectedPointWithItsOwnKeypoint) {
  Scene scene;
  scene.fillRandom(300, 1);
  const auto matches = scene.search();
  ASSERT_EQ(matches.size(), 300U);
  for (std::size_t i = 0; i < matches.size(); ++i) {
    EXPECT_EQ(matches[i].candidate, i);  // ordered by candidate
    EXPECT_EQ(matches[i].keypoint, i);
    EXPECT_EQ(matches[i].distance, 0);
  }
}

TEST(SearchByProjection, IsDeterministic) {
  Scene scene;
  scene.fillRandom(200, 2);
  const auto a = scene.search();
  const auto b = scene.search();
  ASSERT_EQ(a.size(), b.size());
  for (std::size_t i = 0; i < a.size(); ++i) {
    EXPECT_EQ(a[i].candidate, b[i].candidate);
    EXPECT_EQ(a[i].keypoint, b[i].keypoint);
  }
}

TEST(SearchByProjection, EmptyInputsGiveNoMatches) {
  Scene scene;
  EXPECT_TRUE(scene.search().empty());  // no points and no keypoints
  scene.fillRandom(10, 3);
  scene.keypoints.clear();
  scene.keypointDescriptors.clear();
  scene.uRight.clear();
  EXPECT_TRUE(scene.search().empty());  // points but no keypoints
}

TEST(SearchByProjection, RejectsWrongDescriptors) {
  Scene scene;
  scene.fillRandom(100, 4);
  // Every candidate gets the complement of its keypoint's descriptor: distance 256.
  for (Descriptor& d : scene.pointDescriptors) d = flipBits(d, 256);
  EXPECT_TRUE(scene.search().empty());
}

TEST(SearchByProjection, DescriptorDistanceLimitIsInclusive) {
  cv::RNG rng(5);
  Scene scene;
  const Descriptor base = randomDescriptor(rng);
  scene.add(300.0, 200.0, 3.0, flipBits(base, 100));  // keypoint has base, the point is 100 bits away
  scene.keypointDescriptors[0] = base;
  EXPECT_EQ(scene.search().size(), 1U);  // limit 100: accepted (<=)
  scene.pointDescriptors[0] = flipBits(base, 101);
  EXPECT_TRUE(scene.search().empty());
  orb::ProjectionMatchParams loose;
  loose.maxDescriptorDistance = 120;
  EXPECT_EQ(scene.search(loose).size(), 1U);
  EXPECT_EQ(scene.search(loose)[0].distance, 101);
}

TEST(SearchByProjection, RadiusLimitsTheSearchWindow) {
  cv::RNG rng(6);
  Scene scene;
  scene.add(300.0, 200.0, 3.0, randomDescriptor(rng), 0, 5.0, 0.0);   // keypoint 5 px right of the projection
  scene.add(500.0, 300.0, 3.0, randomDescriptor(rng), 0, 0.0, -6.5);  // 6.5 px above
  orb::ProjectionMatchParams params;
  params.radius = 7.0F;
  EXPECT_EQ(scene.search(params, false, false).size(), 2U);
  params.radius = 6.0F;
  const auto matches = scene.search(params, false, false);
  ASSERT_EQ(matches.size(), 1U);
  EXPECT_EQ(matches[0].candidate, 0U);
  params.radius = 4.0F;
  EXPECT_TRUE(scene.search(params, false, false).empty());
}

TEST(SearchByProjection, RadiusScalesWithThePyramidLevel) {
  cv::RNG rng(7);
  Scene scene;
  // Level 3: scale 1.2^3 = 1.728, window = 7 * 1.728 = 12.1 px. The keypoint is 10 px away: found. On level 0 it
  // would be outside the 7 px window.
  scene.add(300.0, 200.0, 3.0, randomDescriptor(rng), 3, 10.0, 0.0);
  orb::ProjectionMatchParams params;
  EXPECT_EQ(scene.search(params, false, false).size(), 1U);
  scene.levels[0] = 2;  // window 7 * 1.44 = 10.08: still inside (10 < 10.08), the keypoint's level 3 is within +1
  EXPECT_EQ(scene.search(params, false, false).size(), 1U);
  scene.levels[0] = 1;  // window 8.4 and the level range 0..2 does not include level 3
  EXPECT_TRUE(scene.search(params, false, false).empty());
}

TEST(SearchByProjection, OnlyKeypointsOfNearbyLevelsAreCompared) {
  cv::RNG rng(8);
  Scene scene;
  // Keypoint on level 4 (same position, same descriptor); the candidate is predicted on level 2.
  scene.add(300.0, 200.0, 3.0, randomDescriptor(rng), 4);
  scene.levels[0] = 2;
  orb::ProjectionMatchParams params;  // default: levels 1..3
  EXPECT_TRUE(scene.search(params).empty());
  params.levelsAbove = 2;  // levels 1..4
  EXPECT_EQ(scene.search(params).size(), 1U);
  scene.levels[0] = 5;  // levels 4..6
  params.levelsAbove = 1;
  EXPECT_EQ(scene.search(params).size(), 1U);
  params.levelsBelow = 0;  // levels 5..6
  EXPECT_TRUE(scene.search(params).empty());
}

TEST(SearchByProjection, StereoRightUMustAgreeWithTheProjection) {
  cv::RNG rng(9);
  Scene scene;
  scene.add(300.0, 200.0, 3.0, randomDescriptor(rng));  // right-u consistent
  scene.add(500.0, 300.0, 3.0, randomDescriptor(rng));  // right-u off by 20 px
  scene.add(600.0, 100.0, 3.0, randomDescriptor(rng));  // right-u off by 20 px, but the keypoint has no stereo match
  scene.uRight[1] += 20.0F;
  scene.uRight[2] = -1.0F;
  const auto matches = scene.search();
  ASSERT_EQ(matches.size(), 2U);
  EXPECT_TRUE(containsMatch(matches, 0, 0));
  EXPECT_FALSE(containsMatch(matches, 1, 1));
  EXPECT_TRUE(containsMatch(matches, 2, 2));
  // Without the right-u information the wrong one is accepted.
  EXPECT_EQ(scene.search({}, false, false).size(), 3U);
  // A small disagreement (within the radius) is fine.
  scene.uRight[1] -= 15.0F;
  EXPECT_TRUE(containsMatch(scene.search(), 1, 1));
}

TEST(SearchByProjection, SkipsPointsBehindTheCameraAndOutsideTheImage) {
  cv::RNG rng(10);
  Scene scene;
  scene.add(300.0, 200.0, 3.0, randomDescriptor(rng));
  // A point behind the camera, and one that projects to the right of the image.
  scene.add(300.0, 200.0, 3.0, randomDescriptor(rng));
  scene.pointsW[1] = scene.tcw.inverse() * Eigen::Vector3d(0.0, 0.0, -2.0);
  scene.add(300.0, 200.0, 3.0, randomDescriptor(rng));
  scene.pointsW[2] = scene.tcw.inverse() * Eigen::Vector3d(5.0, 0.0, 2.0);  // u = 435 * 2.5 + 367 > 752
  // A keypoint exists for each of them (at the original pixel); they must still not match.
  const auto matches = scene.search();
  ASSERT_EQ(matches.size(), 1U);
  EXPECT_EQ(matches[0].candidate, 0U);
}

TEST(SearchByProjection, ViewingAngleLimitRemovesObliquelySeenPoints) {
  cv::RNG rng(11);
  Scene scene;
  scene.add(300.0, 200.0, 3.0, randomDescriptor(rng));
  scene.add(500.0, 300.0, 3.0, randomDescriptor(rng));
  // Point 1: its mean viewing direction is 70 degrees away from the current one (cos = 0.34 < 0.5).
  const Eigen::Vector3d toCamera = (scene.tcw.inverse().translation() - scene.pointsW[1]).normalized();
  const Eigen::Vector3d axis = toCamera.unitOrthogonal();
  scene.normals[1] = std::cos(1.2217) * toCamera + std::sin(1.2217) * axis;
  EXPECT_EQ(scene.search({}, false).size(), 2U);  // normals not given: no check
  const auto matches = scene.search({}, true);
  ASSERT_EQ(matches.size(), 1U);
  EXPECT_EQ(matches[0].candidate, 0U);
  orb::ProjectionMatchParams lenient;
  lenient.minViewCos = 0.2F;
  EXPECT_EQ(scene.search(lenient, true).size(), 2U);
}

TEST(SearchByProjection, RatioTestRejectsAmbiguousMatchesOnTheSameLevel) {
  cv::RNG rng(12);
  Scene scene;
  const Descriptor base = randomDescriptor(rng);
  // Keypoint 0 (with the point): descriptor `base`. The point's descriptor is 8 bits from it.
  scene.add(300.0, 200.0, 3.0, flipBits(base, 8));
  scene.keypointDescriptors[0] = base;
  // Keypoint 1 next to it, 12 bits from the point (bits 8..19 differ).
  scene.keypoints.push_back(scene.keypoints[0]);
  scene.keypoints[1].pt.x += 3.0F;
  Descriptor other = flipBits(base, 8);
  for (int bit = 8; bit < 20; ++bit)
    other[static_cast<std::size_t>(bit / 8)] ^= static_cast<std::uint8_t>(1U << (bit % 8));
  scene.keypointDescriptors.push_back(other);
  scene.uRight.push_back(-1.0F);

  const auto plain = scene.search({}, false, false);
  ASSERT_EQ(plain.size(), 1U);
  EXPECT_EQ(plain[0].keypoint, 0U);
  EXPECT_EQ(plain[0].distance, 8);

  orb::ProjectionMatchParams ratio;
  ratio.nnRatio = 0.8F;  // 8 > 0.8 * 12 = 9.6 is false: unambiguous, accepted
  EXPECT_EQ(scene.search(ratio, false, false).size(), 1U);
  ratio.nnRatio = 0.6F;  // 8 > 0.6 * 12 = 7.2: ambiguous, rejected
  EXPECT_TRUE(scene.search(ratio, false, false).empty());
  // The competing keypoint on another level does not count.
  scene.keypoints[1].octave = 1;
  EXPECT_EQ(scene.search(ratio, false, false).size(), 1U);
}

TEST(SearchByProjection, KeypointIsMatchedOnceTheCloserCandidateWins) {
  cv::RNG rng(13);
  Scene scene;
  const Descriptor base = randomDescriptor(rng);
  scene.add(300.0, 200.0, 3.0, flipBits(base, 30));  // candidate 0: 30 bits from the keypoint
  scene.keypointDescriptors[0] = base;
  scene.add(300.0, 200.0, 3.0, flipBits(base, 10));  // candidate 1: same projection, 10 bits
  scene.keypoints.pop_back();                        // only one keypoint
  scene.keypointDescriptors.pop_back();
  scene.uRight.pop_back();
  const auto matches = scene.search({}, false, false);
  ASSERT_EQ(matches.size(), 1U);
  EXPECT_EQ(matches[0].candidate, 1U);
  EXPECT_EQ(matches[0].keypoint, 0U);
  EXPECT_EQ(matches[0].distance, 10);
}

TEST(SearchByProjection, OrientationHistogramDropsInconsistentRotations) {
  Scene scene;
  scene.fillRandom(40, 14);
  // All keypoints are rotated by 20 degrees against the candidates, except three that are rotated by 150 degrees.
  for (std::size_t i = 0; i < scene.keypoints.size(); ++i) {
    scene.keypoints[i].angle = scene.angles[i] - (i < 37 ? 20.0F : 150.0F);
  }
  orb::ProjectionMatchParams params;
  EXPECT_EQ(scene.search(params).size(), 40U);  // check off
  params.checkOrientation = true;
  const auto matches = scene.search(params);
  EXPECT_EQ(matches.size(), 37U);
  for (const auto& m : matches) EXPECT_LT(m.keypoint, 37U);
}

TEST(SearchByProjection, OrientationHistogramKeepsASecondPeakAndHandlesWrapAround) {
  Scene scene;
  scene.fillRandom(40, 15);
  // Half of the keypoints are rotated by +20 degrees against the candidates, half by -20: two equally full bins, both
  // kept (a second bin counts when it holds at least 10 % of the fullest).
  for (std::size_t i = 0; i < scene.keypoints.size(); ++i) {
    scene.angles[i] = 180.0F;
    scene.keypoints[i].angle = i < 20 ? 160.0F : 200.0F;
  }
  orb::ProjectionMatchParams params;
  params.checkOrientation = true;
  EXPECT_EQ(scene.search(params).size(), 40U);

  // Rotations of +2 and -2 degrees (= 358) around the 0/360 wrap fall in the same bin.
  for (std::size_t i = 0; i < scene.keypoints.size(); ++i) {
    scene.angles[i] = i < 20 ? 359.0F : 0.0F;
    scene.keypoints[i].angle = i < 20 ? 1.0F : 358.0F;
  }
  EXPECT_EQ(scene.search(params).size(), 40U);
}

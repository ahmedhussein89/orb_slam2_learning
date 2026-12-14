#include "features/stereo_matching.hpp"

#include "features/brief_pattern.hpp"
#include "features/hamming.hpp"
#include "features/orb_extractor.hpp"
#include "map/frame.hpp"
#include "test_images.hpp"

#include <gtest/gtest.h>
#include <opencv2/core.hpp>
#include <opencv2/imgproc.hpp>

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <vector>

namespace {

constexpr int kRows = 480;
constexpr int kCols = 752;

// Rectified EuRoC intrinsics (baseline 0.11 m).
orb::StereoCamera euroc() { return {.fx = 435.2047, .fy = 435.2047, .cx = 367.4517, .cy = 252.2009, .bf = 47.9064}; }

cv::Mat sceneImage(std::uint64_t seed) { return orbtest::smoothScene(kRows, kCols, seed); }

orb::Frame makeFrame(double disparity, std::uint64_t seed = 42) {
  const cv::Mat left = sceneImage(seed);
  const cv::Mat right = orbtest::shiftedRight(left, disparity);
  const orb::OrbExtractor extractor;
  return orb::buildFrame(left, right, 0, euroc(), extractor);
}

std::size_t countMatches(const std::vector<float>& depth) {
  return static_cast<std::size_t>(std::count_if(depth.begin(), depth.end(), [](float d) { return d > 0.0F; }));
}

/// Errors |recovered disparity - true disparity| of all matched keypoints.
std::vector<double> disparityErrors(const orb::Frame& frame, double trueDisparity) {
  std::vector<double> errors;
  for (std::size_t i = 0; i < frame.keypoints.size(); ++i) {
    if (frame.depth[i] <= 0.0F) continue;
    const double disparity = static_cast<double>(frame.keypoints[i].pt.x) - static_cast<double>(frame.uRight[i]);
    errors.push_back(std::abs(disparity - trueDisparity));
  }
  return errors;
}

// ---------------------------------------------------------------------------------------------------------------------
// Unit tests of computeStereoMatches on hand-built features: controlled descriptor bytes, keypoint positions and
// levels, real (small, synthetic) pyramids. One left keypoint per probe unless stated otherwise.
// ---------------------------------------------------------------------------------------------------------------------

/// Owning storage of the features of one image; `view()` is what computeStereoMatches takes.
struct Features final {
  std::vector<cv::KeyPoint> keypoints;
  cv::Mat descriptors;
  std::vector<cv::Mat> pyramid;

  /// Adds a keypoint whose descriptor has its first `bits` bits set (all other bits 0). Two descriptors made with 0 and
  /// n bits are exactly n apart.
  void add(float x, float y, int level, int bits = 0) {
    cv::KeyPoint kp;
    kp.pt = {x, y};
    kp.octave = level;
    keypoints.push_back(kp);
    cv::Mat row = cv::Mat::zeros(1, orb::kDescriptorBytes, CV_8UC1);
    for (int b = 0; b < bits; ++b) row.at<std::uint8_t>(0, b / 8) |= static_cast<std::uint8_t>(1U << (b % 8));
    descriptors.push_back(row);
  }

  [[nodiscard]] orb::StereoSideFeatures view() const {
    return {.keypoints = keypoints, .descriptors = descriptors, .pyramid = pyramid};
  }
};

const orb::OrbExtractor& extractor() {
  static const orb::OrbExtractor instance;
  return instance;
}

/// Left image with the right image `shift` px to the left of it, and the pyramids of both.
struct Scene final {
  Features left;
  Features right;
};

Scene makeScene(double shift, std::uint64_t seed = 7) {
  const cv::Mat leftImage = sceneImage(seed);
  const cv::Mat rightImage = orbtest::shiftedRight(leftImage, shift);
  Scene scene;
  scene.left.pyramid = extractor().buildPyramid(leftImage);
  scene.right.pyramid = extractor().buildPyramid(rightImage);
  return scene;
}

orb::StereoMatches run(const Scene& scene, const orb::StereoMatchParams& params = {}) {
  return orb::computeStereoMatches(scene.left.view(), scene.right.view(), extractor().scaleFactors(), euroc(), params);
}

/// One left keypoint and one right candidate. Defaults: the true match of a scene with shift 20 at level 0.
struct Probe final {
  double shift = 20.0;
  float leftX = 300.0F;
  float leftY = 200.0F;
  int leftLevel = 0;
  float rightX = 280.0F;
  float rightY = 200.0F;
  int rightLevel = 0;
  int bits = 0;  ///< Hamming distance between the two descriptors.
};

orb::StereoMatches runProbe(const Probe& probe, const orb::StereoMatchParams& params = {}) {
  Scene scene = makeScene(probe.shift);
  scene.left.add(probe.leftX, probe.leftY, probe.leftLevel);
  scene.right.add(probe.rightX, probe.rightY, probe.rightLevel, probe.bits);
  return run(scene, params);
}

bool matched(const orb::StereoMatches& matches, std::size_t index = 0) { return matches.depth[index] > 0.0F; }

}  // namespace

TEST(StereoMatchingUnit, ControlProbeIsMatchedWithTheTrueDisparity) {
  const orb::StereoMatches matches = runProbe({});
  ASSERT_TRUE(matched(matches));
  EXPECT_NEAR(300.0F - matches.uRight[0], 20.0F, 0.3F);
  EXPECT_NEAR(matches.depth[0], static_cast<float>(euroc().bf / 20.0), 0.1F);
}

TEST(StereoMatchingUnit, DescriptorDistanceBelowTheLimitIsAcceptedAtTheLimitRejected) {
  EXPECT_TRUE(matched(runProbe({.bits = 74})));
  EXPECT_FALSE(matched(runProbe({.bits = 75})));
  EXPECT_FALSE(matched(runProbe({.bits = 120})));

  // The limit is a parameter.
  orb::StereoMatchParams strict;
  strict.maxDescriptorDistance = 10;
  EXPECT_TRUE(matched(runProbe({.bits = 9}, strict)));
  EXPECT_FALSE(matched(runProbe({.bits = 10}, strict)));
}

TEST(StereoMatchingUnit, RightLevelMayDifferByOneFromTheLeftLevel) {
  for (const int leftLevel : {0, 2}) {
    for (const int offset : {-1, 0, 1}) {
      const int rightLevel = leftLevel + offset;
      if (rightLevel < 0) continue;
      EXPECT_TRUE(matched(runProbe({.leftLevel = leftLevel, .rightLevel = rightLevel})))
          << "left level " << leftLevel << ", right level " << rightLevel;
    }
    EXPECT_FALSE(matched(runProbe({.leftLevel = leftLevel, .rightLevel = leftLevel + 2})))
        << "left level " << leftLevel << ", right level +2";
  }
  EXPECT_FALSE(matched(runProbe({.leftLevel = 3, .rightLevel = 1}))) << "level -2";
  EXPECT_FALSE(matched(runProbe({.leftLevel = 3, .rightLevel = 5}))) << "level +2";
  EXPECT_TRUE(matched(runProbe({.leftLevel = 3, .rightLevel = 2}))) << "level -1";
  EXPECT_TRUE(matched(runProbe({.leftLevel = 3, .rightLevel = 4}))) << "level +1";
}

TEST(StereoMatchingUnit, LevelToleranceIsAParameter) {
  orb::StereoMatchParams params;
  params.levelTolerance = 0;
  EXPECT_TRUE(matched(runProbe({.leftLevel = 2, .rightLevel = 2}, params)));
  EXPECT_FALSE(matched(runProbe({.leftLevel = 2, .rightLevel = 3}, params)));
  params.levelTolerance = 2;
  EXPECT_TRUE(matched(runProbe({.leftLevel = 2, .rightLevel = 4}, params)));
  EXPECT_FALSE(matched(runProbe({.leftLevel = 2, .rightLevel = 5}, params)));
}

TEST(StereoMatchingUnit, RowBandIsTwoScalesWideAtLevelZero) {
  // The right keypoint covers the integer rows [floor(y - 2), ceil(y + 2)] and the left keypoint (row 200) looks up row
  // lround(200) = 200: a right keypoint with y in (197, 203) is a candidate.
  EXPECT_TRUE(matched(runProbe({.rightY = 202.9F})));
  EXPECT_FALSE(matched(runProbe({.rightY = 203.1F})));
  EXPECT_TRUE(matched(runProbe({.rightY = 197.1F})));
  EXPECT_FALSE(matched(runProbe({.rightY = 196.9F})));
}

TEST(StereoMatchingUnit, LeftKeypointLooksUpTheNearestRow) {
  // A right keypoint at y = 203.5 covers rows 201..206. The left keypoint at y = 200.6 rounds to row 201 (found), the
  // one at 200.4 rounds to row 200 (not found). Truncating the row would get both wrong.
  EXPECT_TRUE(matched(runProbe({.leftY = 200.6F, .rightY = 203.5F})));
  EXPECT_FALSE(matched(runProbe({.leftY = 200.4F, .rightY = 203.5F})));
}

TEST(StereoMatchingUnit, RowBandGrowsWithTheLevelScale) {
  // Level 4: scale 1.2^4 = 2.0736, band 4.147 px: rows [floor(y - 4.147), ceil(y + 4.147)]. The same offsets that
  // are far outside at level 0 are inside here; just outside is still rejected.
  const Probe level4{.leftLevel = 4, .rightLevel = 4};
  Probe inside = level4;
  inside.rightY = 205.0F;
  EXPECT_TRUE(matched(runProbe(inside)));
  inside.rightY = 195.0F;
  EXPECT_TRUE(matched(runProbe(inside)));
  Probe outside = level4;
  outside.rightY = 205.3F;
  EXPECT_FALSE(matched(runProbe(outside)));
  outside.rightY = 194.7F;
  EXPECT_FALSE(matched(runProbe(outside)));
  // The band belongs to the right keypoint's own level: a level 3 right keypoint (band 3.456) at +5 is out.
  EXPECT_FALSE(matched(runProbe({.leftLevel = 4, .rightY = 205.0F, .rightLevel = 3})));
}

TEST(StereoMatchingUnit, RowBandScaleIsAParameter) {
  orb::StereoMatchParams params;
  params.rowBandScale = 5.0;
  EXPECT_TRUE(matched(runProbe({.rightY = 204.9F}, params)));
  EXPECT_FALSE(matched(runProbe({.rightY = 206.1F}, params)));
}

TEST(StereoMatchingUnit, RightKeypointMustLieLeftOfTheLeftKeypointWithinTheMaxDisparity) {
  // To the right of the left keypoint: negative disparity.
  EXPECT_FALSE(matched(runProbe({.shift = 0.0, .rightX = 300.5F})));
  // Max disparity = bf / baseline = fx = 435.2 px. The scene content really is shifted by the tested amount, so only
  // the range checks can reject the later ones.
  EXPECT_TRUE(matched(runProbe({.shift = 430.0, .leftX = 600.0F, .rightX = 170.0F})));
  EXPECT_FALSE(matched(runProbe({.shift = 436.0, .leftX = 600.0F, .rightX = 164.0F})));
}

TEST(StereoMatchingUnit, RefinedDisparityOutsideTheRangeIsRejected) {
  // The candidate filter looks at the keypoint position; the refined position can still leave the range.
  // Right keypoint inside the filter (x = 165 >= 600 - 435.2) but the content is at 600 - 437 = 163.
  EXPECT_FALSE(matched(runProbe({.shift = 437.0, .leftX = 600.0F, .rightX = 165.0F})));
  // Content 0.4 px to the right of the left keypoint (shift -0.4), right keypoint at the same x: the refined
  // disparity is about -0.4 and is rejected, not turned into 0.01.
  EXPECT_FALSE(matched(runProbe({.shift = -0.4, .rightX = 300.0F})));
}

TEST(StereoMatchingUnit, CandidateBeyondTheMaxDisparityNeverWinsOnDescriptor) {
  // A decoy at disparity 440 > 435.2 with a better descriptor must not hide the true match (disparity 20).
  Scene scene = makeScene(20.0);
  scene.left.add(500.0F, 200.0F, 0);
  scene.right.add(480.0F, 200.0F, 0, 20);
  scene.right.add(60.0F, 200.0F, 0, 5);
  EXPECT_TRUE(matched(run(scene)));
}

TEST(StereoMatchingUnit, BestDescriptorAmongTheCandidatesWins) {
  // The true match (x = 280, distance 20) competes with a wrong one (x = 265, distance 30). Order must not matter.
  for (const bool trueFirst : {true, false}) {
    Scene scene = makeScene(20.0);
    scene.left.add(300.0F, 200.0F, 0);
    if (trueFirst) {
      scene.right.add(280.0F, 200.0F, 0, 20);
      scene.right.add(265.0F, 200.0F, 0, 30);
    } else {
      scene.right.add(265.0F, 200.0F, 0, 30);
      scene.right.add(280.0F, 200.0F, 0, 20);
    }
    const orb::StereoMatches matches = run(scene);
    ASSERT_TRUE(matched(matches)) << "true match first: " << trueFirst;
    EXPECT_NEAR(300.0F - matches.uRight[0], 20.0F, 0.3F);
  }
}

TEST(StereoMatchingUnit, EqualDescriptorDistanceKeepsTheLowestIndex) {
  Scene scene = makeScene(20.0);
  scene.left.add(300.0F, 200.0F, 0);
  scene.right.add(280.0F, 200.0F, 0, 20);  // true match, index 0
  scene.right.add(265.0F, 200.0F, 0, 20);  // wrong, same distance
  EXPECT_TRUE(matched(run(scene)));
}

TEST(StereoMatchingUnit, TheBestCandidateIsNotRetriedWhenItsRefinementFails) {
  // Original behaviour: only the best-descriptor candidate is refined. A closer wrong candidate that fails the SAD
  // check makes the keypoint unmatched even though a worse candidate would have worked.
  Scene scene = makeScene(20.0);
  scene.left.add(300.0F, 200.0F, 0);
  scene.right.add(280.0F, 200.0F, 0, 30);
  scene.right.add(3.0F, 200.0F, 0, 5);  // closer descriptor, but its SAD windows reach outside the image
  EXPECT_FALSE(matched(run(scene)));
}

TEST(StereoMatchingUnit, SadSearchNeedsTheMinimumInsideTheShiftRange) {
  // Right keypoint position off by +-3 px: the minimum is inside the +-5 range. Off by 5 (the range end): no
  // neighbour on both sides, no parabola, no match.
  EXPECT_TRUE(matched(runProbe({.rightX = 283.0F})));
  EXPECT_TRUE(matched(runProbe({.rightX = 277.0F})));
  EXPECT_FALSE(matched(runProbe({.rightX = 285.0F})));
  EXPECT_FALSE(matched(runProbe({.rightX = 275.0F})));

  orb::StereoMatchParams wide;
  wide.shiftRange = 10;
  EXPECT_TRUE(matched(runProbe({.rightX = 285.0F}, wide)));
}

TEST(StereoMatchingUnit, WholeSadWindowsMustBeInsideTheImages) {
  // shift 2: right x = left x - 2. Window half 5, shift range 5: the right windows reach x - 2 - 10.
  EXPECT_TRUE(matched(runProbe({.shift = 2.0, .leftX = 12.0F, .rightX = 10.0F})));
  EXPECT_FALSE(matched(runProbe({.shift = 2.0, .leftX = 11.0F, .rightX = 9.0F})));  // right windows reach x = -1
  EXPECT_FALSE(matched(runProbe({.shift = 2.0, .leftX = 4.0F, .rightX = 2.0F})));   // left window reaches x = -1
  // Right image edge (752 columns): windows reach x + 5 (left) and x - disparity + 5 + 5 (right, shifted).
  EXPECT_TRUE(matched(runProbe({.shift = 2.0, .leftX = 741.0F, .rightX = 739.0F})));
  EXPECT_FALSE(matched(runProbe({.shift = 2.0, .leftX = 745.0F, .rightX = 743.0F})));  // right windows reach x = 752
  EXPECT_FALSE(matched(runProbe({.shift = 8.0, .leftX = 748.0F, .rightX = 740.0F})));  // left window reaches x = 753
  EXPECT_TRUE(matched(runProbe({.shift = 8.0, .leftX = 745.0F, .rightX = 737.0F})));
  // Rows: the window needs 5 rows above and below.
  EXPECT_TRUE(matched(runProbe({.leftY = 5.0F, .rightY = 5.0F})));
  EXPECT_FALSE(matched(runProbe({.leftY = 4.0F, .rightY = 4.0F})));
  EXPECT_TRUE(matched(runProbe({.leftY = static_cast<float>(kRows - 6), .rightY = static_cast<float>(kRows - 6)})));
  EXPECT_FALSE(matched(runProbe({.leftY = static_cast<float>(kRows - 5), .rightY = static_cast<float>(kRows - 5)})));
}

TEST(StereoMatchingUnit, MatchWithZeroDisparityBecomesOneHundredthOfAPixel) {
  // An image that is mirror symmetric around column 300: the SAD curve around shift 0 is symmetric, the parabola vertex
  // is exactly 0 and the disparity is exactly 0.
  constexpr int kHalfWidth = 300;
  const cv::Mat half = sceneImage(11)(cv::Rect(0, 0, kHalfWidth, kRows)).clone();
  cv::Mat mirrored;
  cv::flip(half, mirrored, 1);
  cv::Mat image;
  cv::hconcat(std::vector<cv::Mat>{half, half.col(kHalfWidth - 1).clone(), mirrored}, image);
  ASSERT_EQ(image.cols, 2 * kHalfWidth + 1);

  Scene scene;
  scene.left.pyramid = extractor().buildPyramid(image);
  scene.right.pyramid = extractor().buildPyramid(image);
  scene.left.add(300.0F, 200.0F, 0);
  scene.right.add(300.0F, 200.0F, 0);
  const orb::StereoMatches matches = run(scene);

  ASSERT_TRUE(matched(matches));
  EXPECT_NEAR(300.0F - matches.uRight[0], 0.01F, 1e-3F);  // float spacing near 300 is 3e-5
  EXPECT_NEAR(matches.depth[0], static_cast<float>(euroc().bf / 0.01), 1.0F);
}

TEST(StereoMatchingUnit, MatchWithSadFarAboveTheMedianIsDropped) {
  // Eleven keypoints on a scene with a half-pixel shift (20.5), so that every match has a small SAD > 0. The right
  // image around keypoint 5 gets strong pixel noise (say, dust on the sensor): the structure still matches best at the
  // right place, but the SAD there is several times the median.
  constexpr std::size_t kBad = 5;
  constexpr double kShift = 20.5;
  const cv::Mat leftImage = sceneImage(7);
  cv::Mat rightImage = orbtest::shiftedRight(leftImage, kShift);

  // Eleven level-0 ORB keypoints of the left image (so the texture is there), at least 45 px apart: the perturbation
  // below must not reach the windows of the others.
  std::vector<cv::KeyPoint> all;
  cv::Mat descriptors;
  extractor().extract(leftImage, all, descriptors);
  std::vector<cv::Point2f> chosen;
  for (const cv::KeyPoint& kp : all) {
    const bool inside = kp.octave == 0 && kp.pt.x > 60.0F && kp.pt.x < 700.0F && kp.pt.y > 30.0F && kp.pt.y < 450.0F;
    const bool apart = std::ranges::all_of(chosen, [&kp](const cv::Point2f& c) { return cv::norm(c - kp.pt) > 45.0; });
    if (inside && apart && chosen.size() < 11) chosen.push_back(kp.pt);
  }
  ASSERT_EQ(chosen.size(), 11U);

  Scene scene;
  for (const cv::Point2f& pt : chosen) {
    scene.left.add(pt.x, pt.y, 0);
    scene.right.add(pt.x - static_cast<float>(kShift), pt.y, 0);
  }
  const cv::Point2f bad = scene.right.keypoints[kBad].pt;
  const cv::Rect patch(static_cast<int>(bad.x) - 15, static_cast<int>(bad.y) - 15, 31, 31);
  cv::Mat noise(patch.size(), CV_16SC1);
  cv::RNG rng(5);
  rng.fill(noise, cv::RNG::NORMAL, 0.0, 25.0);
  cv::Mat noisy;
  rightImage(patch).convertTo(noisy, CV_16SC1);
  noisy += noise;
  noisy.convertTo(rightImage(patch), CV_8UC1);  // saturates
  scene.left.pyramid = extractor().buildPyramid(leftImage);
  scene.right.pyramid = extractor().buildPyramid(rightImage);

  // Without the median test every match is accepted by the refinement, the noisy one too: the rest of the test is
  // about the median alone.
  orb::StereoMatchParams noMedianTest;
  noMedianTest.outlierMedianFactor = 1e9;
  const orb::StereoMatches unfiltered = run(scene, noMedianTest);
  ASSERT_EQ(unfiltered.depth.size(), 11U);
  for (std::size_t i = 0; i < 11; ++i) ASSERT_TRUE(matched(unfiltered, i)) << "keypoint " << i;

  const orb::StereoMatches matches = run(scene);
  for (std::size_t i = 0; i < 11; ++i) {
    EXPECT_EQ(matched(matches, i), i != kBad) << "keypoint " << i;
    if (i == kBad) {
      EXPECT_LT(matches.uRight[i], 0.0F);
    } else {
      EXPECT_NEAR(scene.left.keypoints[i].pt.x - matches.uRight[i], static_cast<float>(kShift), 0.5F);
    }
  }

  // The limit is factor * median: with factor 1 about half of the matches (those above the median) are dropped.
  orb::StereoMatchParams tight;
  tight.outlierMedianFactor = 1.0;
  const orb::StereoMatches tightMatches = run(scene, tight);
  const auto nKept = std::ranges::count_if(tightMatches.depth, [](float d) { return d > 0.0F; });
  EXPECT_GE(nKept, 4);
  EXPECT_LE(nKept, 7);
}

TEST(Hamming, CountsDifferingBits) {
  std::vector<unsigned char> a(32, 0x00);
  std::vector<unsigned char> b(32, 0x00);
  EXPECT_EQ(orb::descriptorDistance(a.data(), b.data()), 0);
  b[0] = 0x01;
  b[31] = 0xFF;
  b[17] = 0x0F;
  EXPECT_EQ(orb::descriptorDistance(a.data(), b.data()), 1 + 8 + 4);
  std::ranges::fill(b, std::uint8_t{0xFF});
  EXPECT_EQ(orb::descriptorDistance(a.data(), b.data()), 256);
}

namespace {
class StereoDisparity : public ::testing::TestWithParam<double> {};
}  // namespace

TEST_P(StereoDisparity, RecoversTheShiftWithSubPixelAccuracy) {
  const double trueDisparity = GetParam();
  const orb::Frame frame = makeFrame(trueDisparity);

  const std::size_t nMatched = countMatches(frame.depth);
  ASSERT_GT(frame.keypoints.size(), 900U);
  // Not every left keypoint has a right twin: the right image selects its own keypoints, and the first
  // `disparity` columns of the left image have no counterpart.
  EXPECT_GE(static_cast<double>(nMatched), 0.45 * static_cast<double>(frame.keypoints.size()))
      << "match ratio " << nMatched << " / " << frame.keypoints.size();

  std::vector<double> errors = disparityErrors(frame, trueDisparity);
  ASSERT_FALSE(errors.empty());
  // The parabola fit on the V-shaped SAD curve is slightly biased, so about 0.2 px is the accuracy to expect. Coarse
  // pyramid levels are less precise (one of their pixels is up to 3.6 level-0 pixels wide).
  const auto fractionBelow = [&errors](double limit) {
    const auto n = std::count_if(errors.begin(), errors.end(), [limit](double e) { return e < limit; });
    return static_cast<double>(n) / static_cast<double>(errors.size());
  };
  EXPECT_GE(fractionBelow(0.3), 0.55) << "fraction of matches within 0.3 px";
  EXPECT_GE(fractionBelow(0.5), 0.8) << "fraction of matches within 0.5 px";
  EXPECT_GE(fractionBelow(1.0), 0.95) << "fraction of matches within 1 px";
  std::ranges::sort(errors);
  EXPECT_LT(errors[errors.size() / 2], 0.3) << "median disparity error";
}

TEST_P(StereoDisparity, DepthIsBfOverDisparity) {
  const double trueDisparity = GetParam();
  const orb::Frame frame = makeFrame(trueDisparity);
  const orb::StereoCamera camera = euroc();

  for (std::size_t i = 0; i < frame.keypoints.size(); ++i) {
    if (frame.depth[i] <= 0.0F) {
      EXPECT_LT(frame.uRight[i], 0.0F);
      continue;
    }
    const double disparity = static_cast<double>(frame.keypoints[i].pt.x) - static_cast<double>(frame.uRight[i]);
    EXPECT_NEAR(static_cast<double>(frame.depth[i]), camera.bf / disparity, 1e-3 * camera.bf / disparity);
  }
}

INSTANTIATE_TEST_SUITE_P(Shifts, StereoDisparity, ::testing::Values(8.0, 15.4, 25.5, 40.25, 62.8));

TEST(StereoMatching, IntegerShiftIsRecoveredExactlyEnough) {
  // SAD is 0 or tiny at an integer shift: this checks the median test does not reject everything.
  const orb::Frame frame = makeFrame(20.0);
  EXPECT_GE(countMatches(frame.depth), frame.keypoints.size() / 2);
  std::vector<double> errors = disparityErrors(frame, 20.0);
  std::ranges::sort(errors);
  EXPECT_LT(errors[errors.size() / 2], 0.25);
}

TEST(StereoMatching, UnrelatedImagesGiveFewMatches) {
  const orb::OrbExtractor extractor;
  const cv::Mat left = sceneImage(1);
  const cv::Mat right = sceneImage(2);
  const orb::Frame frame = orb::buildFrame(left, right, 0, euroc(), extractor);
  EXPECT_LT(countMatches(frame.depth), frame.keypoints.size() / 20);
}

TEST(StereoMatching, NegativeDisparityIsNotMatched) {
  // The right image content moves to the right: the point would be behind the camera.
  const orb::Frame frame = makeFrame(-20.0);
  EXPECT_LT(countMatches(frame.depth), frame.keypoints.size() / 20);
}

TEST(StereoMatching, IsDeterministic) {
  const orb::Frame a = makeFrame(17.3);
  const orb::Frame b = makeFrame(17.3);
  EXPECT_EQ(a.uRight, b.uRight);
  EXPECT_EQ(a.depth, b.depth);
}

TEST(StereoMatching, MatchesOnlyKeypointsOfTheLeftImage) {
  const orb::Frame frame = makeFrame(12.0);
  EXPECT_EQ(frame.uRight.size(), frame.keypoints.size());
  EXPECT_EQ(frame.depth.size(), frame.keypoints.size());
  EXPECT_GT(frame.keypointsRight.size(), 900U);
}

TEST(StereoMatching, EmptyInputGivesEmptyResult) {
  const orb::StereoSideFeatures empty;
  const orb::StereoMatches matches = orb::computeStereoMatches(empty, empty, {}, euroc());
  EXPECT_TRUE(matches.uRight.empty());
  EXPECT_TRUE(matches.depth.empty());
}

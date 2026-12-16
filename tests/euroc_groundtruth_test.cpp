#include "io/euroc_groundtruth.hpp"

#include <gtest/gtest.h>

#include <cmath>
#include <filesystem>
#include <fstream>
#include <numbers>
#include <sstream>
#include <string>
#include <vector>

namespace orb {
namespace {

using Sophus::SE3d;

SE3d rotZ(double angle, const Eigen::Vector3d& t) { return {Sophus::SO3d::rotZ(angle), t}; }

TEST(EurocGroundTruth, ParsesHeaderAndSamples) {
  const auto samples = parseEurocGroundTruth(
      "#timestamp, p_RS_R_x [m], ...\n"
      "1403636579763555584,4.688,-1.786,0.783,0.534,-0.153,-0.827,-0.082,0.0,0.0,0.0,-0.002,0.02,0.07,-0.025,0.13,0."
      "07\n"
      "\n"
      "1403636579768555520,1,2,3,2,0,0,0\n");
  ASSERT_TRUE(samples.has_value());
  ASSERT_EQ(samples->size(), 2U);
  EXPECT_EQ((*samples)[0].timestampNs, 1403636579763555584LL);
  EXPECT_NEAR((*samples)[0].T_W_B.translation().y(), -1.786, 1e-12);
  EXPECT_NEAR((*samples)[0].T_W_B.unit_quaternion().w(),
              0.534 / std::sqrt(0.534 * 0.534 + 0.153 * 0.153 + 0.827 * 0.827 + 0.082 * 0.082), 1e-12);
  EXPECT_NEAR((*samples)[1].T_W_B.unit_quaternion().w(), 1.0, 1e-12);  // (2,0,0,0) is normalized
}

TEST(EurocGroundTruth, MalformedLineReportsLineNumber) {
  for (const char* text : {"#h\n1,2,3,4,1,0,0,0\n5,x,3,4,1,0,0,0\n", "#h\n1,2,3\n", "1,1,2,3,0,0,0,0\n"}) {
    const auto samples = parseEurocGroundTruth(text);
    ASSERT_FALSE(samples.has_value()) << text;
    EXPECT_EQ(samples.error().code, IoErrc::Malformed);
  }
  const auto samples = parseEurocGroundTruth("#h\n1,2,3,4,1,0,0,0\n5,x,3,4,1,0,0,0\n");
  EXPECT_NE(samples.error().message.find("line 3"), std::string::npos) << samples.error().message;
}

TEST(EurocGroundTruth, RejectsNonIncreasingTimestamps) {
  for (const char* text : {"20,1,2,3,1,0,0,0\n10,1,2,3,1,0,0,0\n", "20,1,2,3,1,0,0,0\n20,1,2,3,1,0,0,0\n"}) {
    const auto samples = parseEurocGroundTruth(text);
    ASSERT_FALSE(samples.has_value()) << text;
    EXPECT_EQ(samples.error().code, IoErrc::Malformed);
    EXPECT_NE(samples.error().message.find("line 2"), std::string::npos) << samples.error().message;
  }
}

TEST(EurocGroundTruth, AcceptsCrlfAndScientificNotation) {
  const auto samples = parseEurocGroundTruth("#h\r\n10,1e-3,2,3,1,0,0,0\r\n20,4,5,6,1,0,0,0\r\n");
  ASSERT_TRUE(samples.has_value());
  ASSERT_EQ(samples->size(), 2U);
  EXPECT_NEAR((*samples)[0].T_W_B.translation().x(), 1e-3, 1e-15);
  EXPECT_EQ((*samples)[1].timestampNs, 20);
}

TEST(EurocGroundTruth, MissingFileIsNotFound) {
  const auto samples = loadEurocGroundTruth("/nonexistent/dir/data.csv");
  ASSERT_FALSE(samples.has_value());
  EXPECT_EQ(samples.error().code, IoErrc::NotFound);
}

TEST(EurocGroundTruth, LoadsFileFromDisk) {
  const auto* info = ::testing::UnitTest::GetInstance()->current_test_info();
  const auto dir = std::filesystem::temp_directory_path() /
                   (std::string("orb_slam2_gt_") + info->test_suite_name() + "_" + info->name());
  std::filesystem::remove_all(dir);
  std::filesystem::create_directories(dir);
  const auto path = dir / "data.csv";
  {
    std::ofstream out(path);
    out << "#header\n10,1,2,3,1,0,0,0\n20,4,5,6,1,0,0,0\n";
  }
  const auto samples = loadEurocGroundTruth(path);
  std::error_code removeError;
  std::filesystem::remove_all(dir, removeError);
  ASSERT_TRUE(samples.has_value());
  EXPECT_EQ(samples->size(), 2U);
}

TEST(EurocGroundTruth, CamToBodyInvertsExtrinsics) {
  const SE3d tBs = rotZ(0.5, {0.1, -0.02, 0.01});
  const SE3d tWb = rotZ(1.2, {1.0, 2.0, 3.0});
  const SE3d tWc = tWb * tBs;
  EXPECT_LT((camToBodyPose(tWc, tBs).matrix() - tWb.matrix()).norm(), 1e-12);
}

// Body trajectory in the ground-truth world and the cam0 estimate of it in another (rigidly moved) world.
struct Synthetic {
  std::vector<GroundTruthSample> gt;
  std::vector<TimedPose> est;
  SE3d tBs = rotZ(std::numbers::pi / 2, {0.1, -0.02, 0.01});
};

Synthetic makeSynthetic(int count, const std::vector<Eigen::Vector3d>& noise = {}) {
  Synthetic s;
  const SE3d slamToGt = rotZ(0.4, {1.0, 2.0, -0.5});
  for (int i = 0; i < count; ++i) {
    const std::int64_t stamp = 1'000'000'000LL + i * 50'000'000LL;
    const SE3d tWb = rotZ(0.3 * i, {2 * std::cos(0.25 * i), 1.5 * std::sin(0.25 * i), 0.05 * i});
    s.gt.push_back({.timestampNs = stamp, .T_W_B = tWb});
    SE3d tSlamC = slamToGt.inverse() * tWb * s.tBs;
    if (!noise.empty()) tSlamC.translation() += noise[static_cast<std::size_t>(i)];
    s.est.push_back({.timestamp_ns = stamp + 4'000'000LL, .pose = tSlamC});  // 4 ms off: within the 20 ms window
  }
  return s;
}

TEST(EurocGroundTruth, AteIsZeroForRigidlyMovedTrajectory) {
  const Synthetic s = makeSynthetic(40);
  const auto ate = computeAte(s.est, s.gt, s.tBs);
  ASSERT_TRUE(ate.has_value());
  const AteResult result = ate.value_or(AteResult{});
  EXPECT_EQ(result.matched, 40U);
  EXPECT_LT(result.rmse, 1e-9);
  EXPECT_LT(result.max, 1e-9);
}

TEST(EurocGroundTruth, AteMatchesHandComputedNoise) {
  // Four points on a square, the estimate of two diagonal corners lifted by +d and the other two by -d along z.
  // A rigid fit cannot absorb this alternating bump (it is orthogonal to every rigid motion of the planar square), so
  // every error is exactly d and RMSE = d.
  constexpr double d = 0.05;
  const SE3d tBs;  // identity: cam0 frame = body frame
  std::vector<GroundTruthSample> gt;
  std::vector<TimedPose> est;
  const Eigen::Vector3d corners[4] = {{0, 0, 0}, {1, 0, 0}, {1, 1, 0}, {0, 1, 0}};
  for (int i = 0; i < 4; ++i) {
    const std::int64_t stamp = 100 + i * 1000;
    gt.push_back({.timestampNs = stamp, .T_W_B = SE3d(Sophus::SO3d(), corners[i])});
    est.push_back(
        {.timestamp_ns = stamp, .pose = SE3d(Sophus::SO3d(), corners[i] + Eigen::Vector3d(0, 0, i % 2 != 0 ? -d : d))});
  }
  const auto ate = computeAte(est, gt, tBs);
  ASSERT_TRUE(ate.has_value());
  const AteResult result = ate.value_or(AteResult{});
  EXPECT_NEAR(result.rmse, d, 1e-12);
  EXPECT_NEAR(result.mean, d, 1e-12);
  EXPECT_NEAR(result.max, d, 1e-12);
}

TEST(EurocGroundTruth, AteSkipsUnmatchedAndNeedsThreePairs) {
  Synthetic s = makeSynthetic(10);
  s.est.back().timestamp_ns += 1'000'000'000LL;  // no ground truth within 20 ms
  const auto ate = computeAte(s.est, s.gt, s.tBs);
  ASSERT_TRUE(ate.has_value());
  EXPECT_EQ(ate.value_or(AteResult{}).matched, 9U);
  EXPECT_FALSE(computeAte(std::span(s.est).first(2), s.gt, s.tBs).has_value());
  EXPECT_FALSE(computeAte(s.est, std::span<const GroundTruthSample>{}, s.tBs).has_value());
}

// Fixture: 12 samples with noise (sigma 2 cm), the estimate in a rigidly moved world, estimate stamps 0/3/6 ms off the
// ground truth, T_BS = [[0,-1,0,0.1],[1,0,0,-0.02],[0,0,1,0.01]]. Expected numbers: the texts below were written to
// gt.csv / est.tum / sensor.yaml and `python3 -I tools/eval/ate.py est.tum gt.csv sensor.yaml` printed
// "ATE RMSE 0.0285 m  mean 0.0262  median 0.0246  max 0.0503"; the full precision values come from ate.summarize.
constexpr const char* kFixtureGt =
    R"GT(#timestamp, p_RS_R_x [m], p_RS_R_y [m], p_RS_R_z [m], q_RS_w [], q_RS_x [], q_RS_y [], q_RS_z []
1403636579000000000,2.000000000,0.000000000,0.000000000,1.000000000,0.0,0.0,0.000000000,0,0,0,0,0,0,0,0,0
1403636579050000000,1.937824843,0.371105939,0.050000000,0.988771078,0.0,0.0,0.149438132,0,0,0,0,0,0,0,0,0
1403636579100000000,1.755165124,0.719138308,0.100000000,0.955336489,0.0,0.0,0.295520207,0,0,0,0,0,0,0,0,0
1403636579150000000,1.463377738,1.022458140,0.150000000,0.900447102,0.0,0.0,0.434965534,0,0,0,0,0,0,0,0,0
1403636579200000000,1.080604612,1.262206477,0.200000000,0.825335615,0.0,0.0,0.564642473,0,0,0,0,0,0,0,0,0
1403636579250000000,0.630644725,1.423476929,0.250000000,0.731688869,0.0,0.0,0.681638760,0,0,0,0,0,0,0,0,0
1403636579300000000,0.141474403,1.496242480,0.300000000,0.621609968,0.0,0.0,0.783326910,0,0,0,0,0,0,0,0,0
1403636579350000000,-0.356492111,1.475978920,0.350000000,0.497571048,0.0,0.0,0.867423226,0,0,0,0,0,0,0,0,0
1403636579400000000,-0.832293673,1.363946140,0.400000000,0.362357754,0.0,0.0,0.932039086,0,0,0,0,0,0,0,0,0
1403636579450000000,-1.256347245,1.167109795,0.450000000,0.219006687,0.0,0.0,0.975723358,0,0,0,0,0,0,0,0,0
1403636579500000000,-1.602287231,0.897708216,0.500000000,0.070737202,0.0,0.0,0.997494987,0,0,0,0,0,0,0,0,0
1403636579550000000,-1.848604757,0.572491488,0.550000000,-0.079120889,0.0,0.0,0.996865028,0,0,0,0,0,0,0,0,0
)GT";
constexpr const char* kFixtureEstTum =
    R"TUM(1403636579.000000000 0.221424436 -2.278674754 0.505478077 0.000000000 0.000000000 0.707106781 0.707106781
1403636579.053000000 0.320675037 -1.914000768 0.555733961 0.000000000 0.000000000 0.804835451 0.593498017
1403636579.106000000 0.320980495 -1.465078359 0.630737582 0.000000000 0.000000000 0.884489252 0.466560568
1403636579.150000000 0.148451251 -1.042537172 0.663706533 0.000000000 0.000000000 0.944279331 0.329145173
1403636579.203000000 -0.162372025 -0.636035255 0.720127697 0.000000000 0.000000000 0.982862932 0.184337888
1403636579.256000000 -0.491547275 -0.340957671 0.725122238 0.000000000 0.000000000 0.999373550 0.035390771
1403636579.300000000 -0.968013456 -0.043883943 0.816108920 0.000000000 0.000000000 0.993440394 -0.114351146
1403636579.353000000 -1.447444780 0.157750402 0.847155305 0.000000000 0.000000000 0.965196707 -0.261524983
1403636579.406000000 -1.952599944 0.234820133 0.896777253 0.000000000 0.000000000 0.915276783 -0.402825533
1403636579.450000000 -2.419939051 0.210548553 0.983940105 0.000000000 0.000000000 0.844801716 -0.535079489
1403636579.503000000 -2.913903409 0.051998008 1.003119066 0.000000000 0.000000000 0.755354224 -0.655316714
1403636579.556000000 -3.274075984 -0.149537795 1.064968545 0.000000000 0.000000000 0.648943105 -0.760836939
)TUM";

TEST(EurocGroundTruth, AteAgreesWithAtePy) {
  const auto gt = parseEurocGroundTruth(kFixtureGt);
  ASSERT_TRUE(gt.has_value());
  std::vector<TimedPose> est;
  std::istringstream lines(kFixtureEstTum);
  std::string stampText;
  double v[7];
  while (lines >> stampText >> v[0] >> v[1] >> v[2] >> v[3] >> v[4] >> v[5] >> v[6]) {
    const auto dot = stampText.find('.');
    const std::int64_t ns =
        std::stoll(stampText.substr(0, dot)) * 1'000'000'000LL + std::stoll(stampText.substr(dot + 1));
    est.push_back(
        {.timestamp_ns = ns,
         .pose = SE3d(Eigen::Quaterniond(v[6], v[3], v[4], v[5]).normalized(), Eigen::Vector3d(v[0], v[1], v[2]))});
  }
  ASSERT_EQ(est.size(), 12U);
  const SE3d tBs(Eigen::Matrix4d{{0, -1, 0, 0.1}, {1, 0, 0, -0.02}, {0, 0, 1, 0.01}, {0, 0, 0, 1}});
  const auto ate = computeAte(est, *gt, tBs);
  ASSERT_TRUE(ate.has_value());
  const AteResult result = ate.value_or(AteResult{});
  EXPECT_EQ(result.matched, 12U);
  EXPECT_NEAR(result.rmse, 0.028450703464749597, 1e-6);
  EXPECT_NEAR(result.mean, 0.026178896601579113, 1e-6);
  EXPECT_NEAR(result.median, 0.024585503880434147, 1e-6);
  EXPECT_NEAR(result.max, 0.050340033807103106, 1e-6);
}

TEST(EurocGroundTruth, AteTieGoesToTheEarlierSample) {
  // Each estimate sits exactly between two ground-truth samples; like ate.py it pairs with the earlier one.
  const SE3d tBs;
  const Eigen::Vector3d gtPos[4] = {{0, 0, 0}, {1, 0, 0}, {1, 2, 0}, {5, 5, 3}};
  std::vector<GroundTruthSample> gt;
  gt.reserve(4);
  for (int i = 0; i < 4; ++i) gt.push_back({.timestampNs = i * 1000, .T_W_B = SE3d(Sophus::SO3d(), gtPos[i])});
  std::vector<TimedPose> est;
  est.reserve(3);
  for (int i = 0; i < 3; ++i) est.push_back({.timestamp_ns = i * 1000 + 500, .pose = SE3d(Sophus::SO3d(), gtPos[i])});
  const auto ate = computeAte(est, gt, tBs, 1000);
  ASSERT_TRUE(ate.has_value());
  const AteResult result = ate.value_or(AteResult{});
  EXPECT_EQ(result.matched, 3U);
  EXPECT_LT(result.rmse, 1e-9);
}

}  // namespace
}  // namespace orb

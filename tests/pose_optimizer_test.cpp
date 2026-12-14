// Pose optimizer tests on synthetic data: known pose, pixel noise, gross outliers.
#include "optim/pose_optimizer.hpp"

#include "optim/pose_residual.hpp"
#include "optim/spd_solve.hpp"

#include <gtest/gtest.h>
#include <sophus/se3.hpp>

#include <Eigen/Core>
#include <algorithm>
#include <cmath>
#include <limits>
#include <random>
#include <vector>

namespace orb::optim {
namespace {

constexpr PinholeStereo kCam{.fx = 435.0, .fy = 435.0, .cx = 367.0, .cy = 252.0, .bf = 47.9};

Sophus::SE3d makeTrueTcw() {
  Eigen::Matrix<double, 6, 1> xi;
  xi << 0.4, -0.2, 0.3, 0.05, -0.08, 0.1;
  return Sophus::SE3d::exp(xi);
}

// Pose error in the tangent space: |log(T_est * T_true^-1)| split into translation and rotation parts.
double translationError(const Sophus::SE3d& a, const Sophus::SE3d& b) {
  return (a.translation() - b.translation()).norm();
}
double rotationError(const Sophus::SE3d& a, const Sophus::SE3d& b) {
  return (a.so3().inverse() * b.so3()).log().norm();
}

enum class Kind { kMono, kStereo, kMixed };

// Builds `n` observations of random points seen from `tcw`, with gaussian pixel noise (sigma = noisePx) and a
// fraction `outlierRatio` of gross outliers (50-100 px offset in u and v, and in uRight for stereo).
std::vector<PoseObservation> makeObservations(const Sophus::SE3d& tcw, int n, Kind kind, double noisePx,
                                              double outlierRatio, unsigned seed,
                                              std::vector<bool>* isOutlier = nullptr) {
  std::mt19937 rng(seed);  // NOLINT(bugprone-random-generator-seed): deterministic tests
  std::uniform_real_distribution<double> ux(-3.0, 3.0);
  std::uniform_real_distribution<double> uy(-2.0, 2.0);
  std::uniform_real_distribution<double> uz(2.0, 15.0);
  std::uniform_real_distribution<double> u01(0.0, 1.0);
  std::uniform_real_distribution<double> uOff(50.0, 100.0);
  std::normal_distribution<double> unitNoise(0.0, 1.0);  // scaled by noisePx (sigma 0 is not allowed by the std)
  auto noise = [&] { return noisePx * unitNoise(rng); };
  const Sophus::SE3d twc = tcw.inverse();
  std::vector<PoseObservation> obs;
  if (isOutlier) isOutlier->clear();
  for (int i = 0; i < n; ++i) {
    const Eigen::Vector3d pc(ux(rng), uy(rng), uz(rng));
    PoseObservation o;
    o.pointW = twc * pc;
    const double u = kCam.fx * pc.x() / pc.z() + kCam.cx;
    const double v = kCam.fy * pc.y() / pc.z() + kCam.cy;
    o.uv = {u + noise(), v + noise()};
    const bool stereo = kind == Kind::kStereo || (kind == Kind::kMixed && i % 2 == 0);
    if (stereo) o.uRight = u - kCam.bf / pc.z() + noise();
    const bool outlier = u01(rng) < outlierRatio;
    if (outlier) {
      o.uv += Eigen::Vector2d(uOff(rng), -uOff(rng));
      if (stereo) o.uRight += uOff(rng);
    }
    if (isOutlier) isOutlier->push_back(outlier);
    obs.push_back(o);
  }
  return obs;
}

Sophus::SE3d perturbedInitial(const Sophus::SE3d& truth) {
  Eigen::Matrix<double, 6, 1> d;
  d << 0.15, -0.1, 0.12, 0.03, -0.02, 0.025;
  return Sophus::SE3d::exp(d) * truth;
}

// ---- Jacobian ---------------------------------------------------------------------------------------------------

class JacobianTest : public ::testing::TestWithParam<bool> {};  // param: stereo

TEST_P(JacobianTest, AnalyticMatchesNumeric) {
  const bool stereo = GetParam();
  const Sophus::SE3d tcw = makeTrueTcw();
  PoseObservation o;
  o.pointW = Eigen::Vector3d(0.7, -0.4, 6.0);
  o.uv = {400.0, 260.0};
  o.uRight = stereo ? 390.0 : -1.0;

  const detail::Linearization lin = detail::linearize(tcw, o, kCam);
  ASSERT_TRUE(lin.valid);
  ASSERT_EQ(lin.dof, stereo ? 3 : 2);

  // Central differences along each of the 6 tangent directions, with the same left perturbation as the optimizer.
  const double h = 1e-6;
  Eigen::Matrix<double, 3, 6> numeric = Eigen::Matrix<double, 3, 6>::Zero();
  for (int k = 0; k < 6; ++k) {
    Eigen::Matrix<double, 6, 1> d = Eigen::Matrix<double, 6, 1>::Zero();
    d[k] = h;
    const auto plus = detail::linearize(Sophus::SE3d::exp(d) * tcw, o, kCam).residual;
    const auto minus = detail::linearize(Sophus::SE3d::exp(-d) * tcw, o, kCam).residual;
    numeric.col(k) = (plus - minus) / (2.0 * h);
  }
  EXPECT_LT((lin.jacobian - numeric).cwiseAbs().maxCoeff(), 1e-5 * std::max(1.0, numeric.cwiseAbs().maxCoeff()));
  if (!stereo) {
    EXPECT_EQ(lin.jacobian.row(2).norm(), 0.0);
    EXPECT_EQ(lin.residual[2], 0.0);
  }
}

INSTANTIATE_TEST_SUITE_P(MonoAndStereo, JacobianTest, ::testing::Bool());

TEST(PoseResidual, ZeroAtTruthWithoutNoise) {
  const Sophus::SE3d tcw = makeTrueTcw();
  for (const auto& o : makeObservations(tcw, 50, Kind::kMixed, 0.0, 0.0, 1)) {
    const auto lin = detail::linearize(tcw, o, kCam);
    ASSERT_TRUE(lin.valid);
    EXPECT_LT(lin.residual.norm(), 1e-9);
  }
}

TEST(PoseResidual, BehindCameraIsInvalid) {
  PoseObservation o;
  o.pointW = Eigen::Vector3d(0.0, 0.0, -1.0);
  o.uv = {367.0, 252.0};
  EXPECT_FALSE(detail::linearize(Sophus::SE3d(), o, kCam).valid);
}

// ---- Optimizer --------------------------------------------------------------------------------------------------

TEST(PoseOptimizer, NoiseFreeConvergesExactly) {
  const Sophus::SE3d truth = makeTrueTcw();
  for (const Kind kind : {Kind::kMono, Kind::kStereo, Kind::kMixed}) {
    const auto obs = makeObservations(truth, 100, kind, 0.0, 0.0, 7);
    const PoseResult r = optimizePose(perturbedInitial(truth), obs, kCam);
    EXPECT_EQ(r.numInliers, 100);
    EXPECT_LT(translationError(r.tcw, truth), 1e-8);
    EXPECT_LT(rotationError(r.tcw, truth), 1e-8);
  }
}

class NoisyOutlierTest : public ::testing::TestWithParam<Kind> {};

TEST_P(NoisyOutlierTest, RecoversPoseAndFlagsOutliers) {
  const Sophus::SE3d truth = makeTrueTcw();
  std::vector<bool> isOutlier;
  const auto obs = makeObservations(truth, 300, GetParam(), 0.5, 0.2, 42, &isOutlier);
  const PoseResult r = optimizePose(perturbedInitial(truth), obs, kCam);

  EXPECT_LT(translationError(r.tcw, truth), 0.02);
  EXPECT_LT(rotationError(r.tcw, truth), 2e-3);

  ASSERT_EQ(r.isInlier.size(), obs.size());
  int outliersFlagged = 0;
  int outliers = 0;
  int goodKept = 0;
  int good = 0;
  for (std::size_t i = 0; i < obs.size(); ++i) {
    if (isOutlier[i]) {
      ++outliers;
      outliersFlagged += r.isInlier[i] ? 0 : 1;
    } else {
      ++good;
      goodKept += r.isInlier[i] ? 1 : 0;
    }
  }
  EXPECT_EQ(outliersFlagged, outliers);               // gross outliers (50+ px) are all rejected
  EXPECT_GE(goodKept, static_cast<int>(0.9 * good));  // chi2 at 95% may reject a few good ones
  EXPECT_EQ(r.numInliers, static_cast<int>(std::count(r.isInlier.begin(), r.isInlier.end(), true)));
}

INSTANTIATE_TEST_SUITE_P(Kinds, NoisyOutlierTest, ::testing::Values(Kind::kMono, Kind::kStereo, Kind::kMixed));

TEST(PoseOptimizer, IsDeterministic) {
  const Sophus::SE3d truth = makeTrueTcw();
  const auto obs = makeObservations(truth, 200, Kind::kMixed, 0.5, 0.2, 3);
  const PoseResult a = optimizePose(perturbedInitial(truth), obs, kCam);
  const PoseResult b = optimizePose(perturbedInitial(truth), obs, kCam);
  EXPECT_EQ(a.tcw.matrix(), b.tcw.matrix());
  EXPECT_EQ(a.isInlier, b.isInlier);
}

TEST(PoseOptimizer, TooFewObservationsReturnsInitialPose) {
  const Sophus::SE3d truth = makeTrueTcw();
  const Sophus::SE3d init = perturbedInitial(truth);
  const auto obs = makeObservations(truth, 2, Kind::kStereo, 0.0, 0.0, 5);
  const PoseResult r = optimizePose(init, obs, kCam);
  EXPECT_EQ(r.numInliers, 0);
  EXPECT_EQ(r.tcw.matrix(), init.matrix());
  EXPECT_EQ(r.isInlier, std::vector<bool>(2, false));

  const PoseResult empty = optimizePose(init, {}, kCam);
  EXPECT_EQ(empty.numInliers, 0);
  EXPECT_TRUE(empty.isInlier.empty());
}

TEST(PoseOptimizer, PointsBehindCameraAreOutliers) {
  const Sophus::SE3d truth = makeTrueTcw();
  auto obs = makeObservations(truth, 60, Kind::kMixed, 0.3, 0.0, 11);
  // Move three points behind the camera (negate their camera-frame depth).
  for (const int i : {0, 10, 20}) {
    Eigen::Vector3d pc = truth * obs[static_cast<std::size_t>(i)].pointW;
    pc.z() = -pc.z();
    obs[static_cast<std::size_t>(i)].pointW = truth.inverse() * pc;
  }
  const PoseResult r = optimizePose(perturbedInitial(truth), obs, kCam);
  for (const int i : {0, 10, 20}) EXPECT_FALSE(r.isInlier[static_cast<std::size_t>(i)]);
  EXPECT_EQ(r.numInliers, 57);
  EXPECT_LT(translationError(r.tcw, truth), 0.02);
  EXPECT_LT(rotationError(r.tcw, truth), 2e-3);
}

TEST(PoseOptimizer, InvSigma2DownweightsNoisyObservations) {
  // Half of the observations carry 1.5 px noise and are declared as such (invSigma2 = 1/5): they must count less.
  const Sophus::SE3d truth = makeTrueTcw();
  auto good = makeObservations(truth, 150, Kind::kStereo, 0.2, 0.0, 21);
  auto bad = makeObservations(truth, 150, Kind::kStereo, 1.5, 0.0, 22);
  std::vector<PoseObservation> weighted = good;
  std::vector<PoseObservation> unweighted = good;
  for (auto o : bad) {
    unweighted.push_back(o);
    o.invSigma2 = 1.0 / 5.0;
    weighted.push_back(o);
  }
  PoseOptimizerParams p;
  p.chi2Stereo = p.chi2Mono = 1e9;  // keep everything: isolate the weighting
  const double errW = rotationError(optimizePose(perturbedInitial(truth), weighted, kCam, p).tcw, truth);
  const double errU = rotationError(optimizePose(perturbedInitial(truth), unweighted, kCam, p).tcw, truth);
  EXPECT_LE(errW, errU * 1.5);  // not worse in a meaningful way, and typically better
  EXPECT_LT(errW, 2e-3);
}

TEST(PoseOptimizer, HuberBeatsPlainGaussNewtonWithMildOutliers) {
  // Mild outliers (6-12 px, below the chi2 gate when the pose is off) pull plain GN; Huber limits their influence.
  const Sophus::SE3d truth = makeTrueTcw();
  std::mt19937 rng(99);  // NOLINT(bugprone-random-generator-seed): fixed seed keeps the test deterministic
  auto obs = makeObservations(truth, 300, Kind::kStereo, 0.3, 0.0, 77);
  std::uniform_real_distribution<double> off(6.0, 12.0);
  for (std::size_t i = 0; i < obs.size(); i += 5) {  // 20% biased observations
    obs[i].uv += Eigen::Vector2d(off(rng), off(rng));
    obs[i].uRight += off(rng);
  }
  // One round with no outlier rejection effect (huge gate): only the kernel differs.
  PoseOptimizerParams huber;
  PoseOptimizerParams plain;
  huber.rounds = plain.rounds = 1;
  huber.iterationsPerRound = plain.iterationsPerRound = 15;
  huber.chi2Stereo = huber.chi2Mono = plain.chi2Stereo = plain.chi2Mono = 1e12;
  huber.huberRounds = 1;
  plain.huberRounds = 0;
  const Sophus::SE3d init = perturbedInitial(truth);
  const Sophus::SE3d h = optimizePose(init, obs, kCam, huber).tcw;
  const Sophus::SE3d g = optimizePose(init, obs, kCam, plain).tcw;
  EXPECT_LT(translationError(h, truth) + rotationError(h, truth), translationError(g, truth) + rotationError(g, truth));
}

TEST(PoseOptimizer, OutlierCanReturnAsInlierInLaterRound) {
  // With a poor initial pose, many good observations exceed the gate after the first round (one Gauss-Newton step is
  // not enough to converge). The next round must re-evaluate ALL observations, not only the surviving ones, so they
  // come back as inliers. Pinned through the number of rounds: round 1 alone leaves many outside, round 2 recovers
  // them.
  const Sophus::SE3d truth = makeTrueTcw();
  const auto obs = makeObservations(truth, 200, Kind::kStereo, 0.3, 0.0, 13);
  Eigen::Matrix<double, 6, 1> d;
  d << 0.3, 0.2, -0.3, 0.05, 0.04, -0.05;
  const Sophus::SE3d initial = Sophus::SE3d::exp(d) * truth;

  PoseOptimizerParams oneRound;
  oneRound.iterationsPerRound = 1;
  oneRound.rounds = 1;
  PoseOptimizerParams twoRounds = oneRound;
  twoRounds.rounds = 2;

  const PoseResult first = optimizePose(initial, obs, kCam, oneRound);
  const PoseResult second = optimizePose(initial, obs, kCam, twoRounds);
  // 136 of 200 with GCC, 131 with Clang (floating point contraction differs): the bounds keep it compiler independent.
  EXPECT_GT(first.numInliers, 100);  // a good part is rejected after one step ...
  EXPECT_LT(first.numInliers, 160);
  EXPECT_GE(second.numInliers, 195);  // ... and (nearly) all come back in the second round
  EXPECT_LT(translationError(second.tcw, truth), translationError(first.tcw, truth));

  const PoseResult full = optimizePose(initial, obs, kCam);
  EXPECT_GE(full.numInliers, 190);
  EXPECT_LT(translationError(full.tcw, truth), 0.02);
}

TEST(PoseOptimizer, DefaultsMatchTheOriginal) {
  const PoseOptimizerParams p;
  EXPECT_EQ(p.rounds, 4);
  EXPECT_EQ(p.iterationsPerRound, 10);
  EXPECT_EQ(p.huberRounds, 3);  // rounds 0-2 Huber, only the last round plain
  EXPECT_DOUBLE_EQ(p.chi2Stereo, 7.815);
  EXPECT_DOUBLE_EQ(p.chi2Mono, 5.991);
}

TEST(PoseOptimizer, HuberKernelIsStillActiveInTheThirdRoundByDefault) {
  // With the default kernel width (= the gate) Huber barely acts after round 1: the observations that are left lie
  // inside the gate by construction. A narrow kernel (0.5 sigma) makes it act on every observation with some error, so
  // the rounds in which Huber is on are visible: the default (3 rounds) must give the result of huberRounds = 3 and
  // another one than huberRounds = 2 when running 3 rounds.
  const Sophus::SE3d truth = makeTrueTcw();
  const auto obs = makeObservations(truth, 200, Kind::kStereo, 0.8, 0.0, 13);
  const Sophus::SE3d initial = perturbedInitial(truth);

  PoseOptimizerParams byDefault;
  byDefault.rounds = 3;
  byDefault.huberDeltaStereo = byDefault.huberDeltaMono = 0.5;
  PoseOptimizerParams huberTwoRounds = byDefault;
  huberTwoRounds.huberRounds = 2;
  PoseOptimizerParams huberThreeRounds = byDefault;
  huberThreeRounds.huberRounds = 3;

  const Sophus::SE3d a = optimizePose(initial, obs, kCam, byDefault).tcw;
  EXPECT_EQ(a.matrix(), optimizePose(initial, obs, kCam, huberThreeRounds).tcw.matrix());
  EXPECT_NE(a.matrix(), optimizePose(initial, obs, kCam, huberTwoRounds).tcw.matrix());
}

// ---- Classification thresholds ------------------------------------------------------------------------------------

// A pool of exact observations (they pin the pose to the truth) plus one test observation in the last slot, whose left
// pixel is moved by `errorPx` in u. Returns the optimizer result from the true pose.
PoseResult classifyOneObservation(double errorPx, bool stereo, double invSigma2, const PoseOptimizerParams& params,
                                  double* chi2 = nullptr) {
  const Sophus::SE3d truth = makeTrueTcw();
  auto obs = makeObservations(truth, 150, Kind::kStereo, 0.0, 0.0, 31);
  PoseObservation test = obs.front();
  test.uv.x() += errorPx;
  if (!stereo) test.uRight = -1.0;
  test.invSigma2 = invSigma2;
  obs.push_back(test);
  const PoseResult result = optimizePose(truth, obs, kCam, params);
  if (chi2) {
    const detail::Linearization lin = detail::linearize(result.tcw, test, kCam);
    *chi2 = invSigma2 * lin.residual.squaredNorm();
  }
  return result;
}

TEST(PoseOptimizer, InvSigma2ScalesTheOutlierDecision) {
  // The same 2.8 px error is an outlier for a level-0 keypoint (invSigma2 = 1: chi2 ~ 7.6 > 5.991) and an inlier for a
  // keypoint of level 4, whose sigma^2 is 1.2^8 = 4.3 times larger (invSigma2 = 1 / 2.07 here: chi2 ~ 3.7).
  double chi2Fine = 0.0;
  double chi2Coarse = 0.0;
  const PoseResult fine = classifyOneObservation(2.8, false, 1.0, {}, &chi2Fine);
  const PoseResult coarse = classifyOneObservation(2.8, false, 1.0 / 2.07, {}, &chi2Coarse);
  EXPECT_GT(chi2Fine, 5.991);
  EXPECT_LT(chi2Coarse, 5.991);
  EXPECT_FALSE(fine.isInlier.back());
  EXPECT_TRUE(coarse.isInlier.back());
  EXPECT_EQ(fine.numInliers, 150);
  EXPECT_EQ(coarse.numInliers, 151);
}

TEST(PoseOptimizer, StereoAndMonoUseTheirOwnChiSquareThreshold) {
  // Weighted error between 5.991 (2 DOF gate) and 7.815 (3 DOF gate): inlier as stereo, outlier as mono. Swapping the
  // two thresholds flips both answers.
  double chi2Stereo = 0.0;
  double chi2Mono = 0.0;
  const PoseResult stereo = classifyOneObservation(2.6, true, 1.0, {}, &chi2Stereo);
  const PoseResult mono = classifyOneObservation(2.6, false, 1.0, {}, &chi2Mono);
  EXPECT_GT(chi2Stereo, 5.991);
  EXPECT_LE(chi2Stereo, 7.815);
  EXPECT_GT(chi2Mono, 5.991);
  EXPECT_LE(chi2Mono, 7.815);
  EXPECT_TRUE(stereo.isInlier.back());
  EXPECT_FALSE(mono.isInlier.back());
}

// ---- Normal equations solver ------------------------------------------------------------------------------------

detail::Matrix6d randomSpd(unsigned seed, double scale = 1.0) {
  std::mt19937 rng(seed);  // NOLINT(bugprone-random-generator-seed): deterministic tests
  std::normal_distribution<double> n(0.0, 1.0);
  detail::Matrix6d m;
  for (int r = 0; r < 6; ++r) {
    for (int c = 0; c < 6; ++c) m(r, c) = n(rng);
  }
  return scale * (m * m.transpose() + 0.1 * detail::Matrix6d::Identity());
}

// The solution, or NaN when the solver reports failure: the checks below then fail without an unchecked optional.
detail::Vector6d solveOrNan(const detail::Matrix6d& a, const detail::Vector6d& b) {
  return detail::solveSpd6(a, b).value_or(detail::Vector6d::Constant(std::numeric_limits<double>::quiet_NaN()));
}

TEST(SolveSpd6, RecoversTheKnownSolutionOfRandomSpdSystems) {
  // Reference: b = A * x0 for a random x0 (Eigen's dense solvers are avoided on purpose: GCC 15 -O3 reports a false
  // -Wnull-dereference in their inlined code, see solveSpd6).
  std::mt19937 rng(8);  // NOLINT(bugprone-random-generator-seed): deterministic tests
  std::normal_distribution<double> n(0.0, 1.0);
  for (unsigned seed = 1; seed <= 20; ++seed) {
    const detail::Matrix6d a = randomSpd(seed);
    detail::Vector6d x0;
    for (int i = 0; i < 6; ++i) x0[i] = n(rng);
    const detail::Vector6d b = a * x0;
    const detail::Vector6d x = solveOrNan(a, b);
    EXPECT_LT((x - x0).norm(), 1e-9 * std::max(1.0, x0.norm())) << "seed " << seed;
  }
}

TEST(SolveSpd6, ReadsOnlyTheLowerTriangle) {
  detail::Matrix6d a = randomSpd(3);
  const detail::Vector6d b = detail::Vector6d::Ones();
  const detail::Vector6d expected = solveOrNan(a, b);
  for (int r = 0; r < 6; ++r) {
    for (int c = r + 1; c < 6; ++c) a(r, c) = 1e6;  // garbage above the diagonal
  }
  const detail::Vector6d garbled = solveOrNan(a, b);
  ASSERT_TRUE(expected.allFinite());
  EXPECT_EQ(expected, garbled);
}

TEST(SolveSpd6, PivotLimitIsRelativeToTheDiagonal) {
  // The same matrix at wildly different scales is solved alike: a tiny absolute value is not "singular".
  const detail::Vector6d b = detail::Vector6d::Ones();
  for (const double scale : {1e-15, 1.0, 1e15}) {
    const detail::Vector6d x = solveOrNan(randomSpd(4, scale), b);
    const detail::Vector6d reference = solveOrNan(randomSpd(4), b);
    EXPECT_LT((x * scale - reference).norm(), 1e-8) << "scale " << scale;
  }
}

TEST(SolveSpd6, NonPositiveDefiniteMatricesFail) {
  const detail::Vector6d b = detail::Vector6d::Ones();
  EXPECT_FALSE(detail::solveSpd6(detail::Matrix6d::Zero(), b).has_value());
  EXPECT_FALSE(detail::solveSpd6(-detail::Matrix6d::Identity(), b).has_value());

  detail::Matrix6d indefinite = detail::Matrix6d::Identity();
  indefinite(3, 3) = -2.0;
  EXPECT_FALSE(detail::solveSpd6(indefinite, b).has_value());

  const detail::Vector6d v = (detail::Vector6d() << 1.0, 2.0, 3.0, 4.0, 5.0, 6.0).finished();
  const detail::Matrix6d rankOne = v * v.transpose();  // positive semi-definite, singular
  EXPECT_FALSE(detail::solveSpd6(rankOne, b).has_value());

  detail::Matrix6d notFinite = detail::Matrix6d::Identity();
  notFinite(2, 2) = std::numeric_limits<double>::quiet_NaN();
  EXPECT_FALSE(detail::solveSpd6(notFinite, b).has_value());
}

// ---- Degenerate geometry ----------------------------------------------------------------------------------------

TEST(PoseOptimizer, IdenticalPointsLeaveThePoseUnchanged) {
  // 50 observations of one single point: the normal equations have rank <= 3, so the pose cannot be determined. The
  // optimizer must stop at the first step instead of dividing by a rounding-error pivot and flinging the pose away.
  const Sophus::SE3d truth = makeTrueTcw();
  const Sophus::SE3d initial = perturbedInitial(truth);
  PoseObservation one;
  one.pointW = truth.inverse() * Eigen::Vector3d(0.5, -0.3, 6.0);
  one.uv = {kCam.fx * 0.5 / 6.0 + kCam.cx, kCam.fy * -0.3 / 6.0 + kCam.cy};
  one.uRight = one.uv.x() - kCam.bf / 6.0;
  const std::vector<PoseObservation> obs(50, one);

  const PoseResult r = optimizePose(initial, obs, kCam);
  EXPECT_EQ(r.tcw.matrix(), initial.matrix());
  EXPECT_TRUE(r.tcw.matrix().allFinite());
  EXPECT_EQ(r.isInlier.size(), obs.size());
}

TEST(PoseOptimizer, CollinearPointsDoNotCrashAndTheUnobservableRollIsKept) {
  // All points on the optical axis through the camera centre: a rotation about that axis moves none of them in the
  // image, so the roll is unobservable. The result must stay finite; the roll error of the initial pose is NOT
  // corrected (documented drift: with such data the pose is only constrained in the other 5 directions, or, if the
  // solver rejects the singular system, not at all).
  const Sophus::SE3d tcw;  // identity: camera at the origin looking along +z
  std::vector<PoseObservation> obs;
  for (int i = 0; i < 20; ++i) {
    const double z = 2.0 + 0.5 * i;
    PoseObservation o;
    o.pointW = Eigen::Vector3d(0.0, 0.0, z);
    o.uv = {kCam.cx, kCam.cy};
    o.uRight = kCam.cx - kCam.bf / z;
    obs.push_back(o);
  }
  const Sophus::SE3d rolled = Sophus::SE3d(Sophus::SO3d::exp(Eigen::Vector3d(0.0, 0.0, 0.2)), Eigen::Vector3d::Zero());
  const PoseResult r = optimizePose(rolled, obs, kCam);
  EXPECT_TRUE(r.tcw.matrix().allFinite());
  EXPECT_NEAR(r.tcw.so3().log().z(), 0.2, 1e-6);  // the roll about the optical axis is still there
  EXPECT_EQ(r.isInlier.size(), obs.size());
}

}  // namespace
}  // namespace orb::optim

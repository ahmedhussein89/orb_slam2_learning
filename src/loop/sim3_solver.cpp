#include "loop/sim3_solver.hpp"

#include <Eigen/Geometry>
#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <limits>
#include <numeric>
#include <utility>

namespace orb::loop {
namespace {

constexpr std::size_t kSampleSize = 3;

Eigen::Vector3d centroid(const std::vector<Eigen::Vector3d>& points) {
  Eigen::Vector3d sum = Eigen::Vector3d::Zero();
  for (const auto& p : points) {
    sum += p;
  }
  return sum / static_cast<double>(points.size());
}

/// Squared pixel distance between the projection of `p` and `uv`; infinity when the point is behind the camera.
double reprojectionError(const Sim3Intrinsics& cam, const Eigen::Vector3d& p, const Eigen::Vector2d& uv) {
  constexpr double kMinDepth = 1e-9;
  if (p.z() < kMinDepth) {
    return std::numeric_limits<double>::infinity();
  }
  const double invZ = 1.0 / p.z();
  const double du = (cam.fx * p.x() * invZ) + cam.cx - uv.x();
  const double dv = (cam.fy * p.y() * invZ) + cam.cy - uv.y();
  return (du * du) + (dv * dv);
}

/// Eigenvector of the largest eigenvalue of a symmetric 4x4 matrix (cyclic Jacobi rotations on plain arrays). Eigen's
/// fixed-size 4x4 solver trips a false -Wnull-dereference of GCC 15 at -O3, and the warnings are errors.
Eigen::Vector4d largestEigenvector(const Eigen::Matrix4d& matrix) {
  constexpr int kDim = 4;
  constexpr int kMaxSweeps = 50;
  constexpr double kTolerance = 1e-14;  // relative to the Frobenius norm of the matrix
  std::array<std::array<double, kDim>, kDim> a{};
  std::array<std::array<double, kDim>, kDim> v{};
  for (int i = 0; i < kDim; ++i) {
    for (int j = 0; j < kDim; ++j) {
      a.at(static_cast<std::size_t>(i)).at(static_cast<std::size_t>(j)) = matrix(i, j);
      v.at(static_cast<std::size_t>(i)).at(static_cast<std::size_t>(j)) = i == j ? 1.0 : 0.0;
    }
  }
  double norm2 = 0.0;
  for (const auto& row : a) {
    for (const double value : row) {
      norm2 += value * value;
    }
  }
  for (int sweep = 0; sweep < kMaxSweeps; ++sweep) {
    double off = 0.0;
    for (std::size_t p = 0; p < kDim; ++p) {
      for (std::size_t q = p + 1; q < kDim; ++q) {
        off += a.at(p).at(q) * a.at(p).at(q);
      }
    }
    if (off <= kTolerance * kTolerance * norm2) {
      break;
    }
    for (std::size_t p = 0; p < kDim; ++p) {
      for (std::size_t q = p + 1; q < kDim; ++q) {
        if (std::abs(a.at(p).at(q)) < std::numeric_limits<double>::min()) {
          continue;
        }
        const double theta = (a.at(q).at(q) - a.at(p).at(p)) / (2.0 * a.at(p).at(q));
        const double t = (theta >= 0.0 ? 1.0 : -1.0) / (std::abs(theta) + std::sqrt((theta * theta) + 1.0));
        const double c = 1.0 / std::sqrt((t * t) + 1.0);
        const double s = t * c;
        for (std::size_t k = 0; k < kDim; ++k) {  // A <- A J (columns p, q), V <- V J
          const double akp = a.at(k).at(p);
          const double akq = a.at(k).at(q);
          a.at(k).at(p) = (c * akp) - (s * akq);
          a.at(k).at(q) = (s * akp) + (c * akq);
          const double vkp = v.at(k).at(p);
          const double vkq = v.at(k).at(q);
          v.at(k).at(p) = (c * vkp) - (s * vkq);
          v.at(k).at(q) = (s * vkp) + (c * vkq);
        }
        for (std::size_t k = 0; k < kDim; ++k) {  // A <- J^T A (rows p, q)
          const double apk = a.at(p).at(k);
          const double aqk = a.at(q).at(k);
          a.at(p).at(k) = (c * apk) - (s * aqk);
          a.at(q).at(k) = (s * apk) + (c * aqk);
        }
      }
    }
  }
  std::size_t best = 0;
  for (std::size_t i = 1; i < kDim; ++i) {
    if (a.at(i).at(i) > a.at(best).at(best)) {
      best = i;
    }
  }
  return {v.at(0).at(best), v.at(1).at(best), v.at(2).at(best), v.at(3).at(best)};
}

}  // namespace

Sim3Solver::Sim3Solver(std::vector<Sim3Correspondence> correspondences, Sim3Intrinsics intrinsics,
                       Sim3SolverParams params)
    : data(std::move(correspondences)), cam(intrinsics), opts(params), rng(params.seed), budget(1) {
  const auto n = static_cast<double>(data.size());
  if (data.size() >= kSampleSize && opts.minInliers > 0) {
    const double epsilon = std::min(1.0, static_cast<double>(opts.minInliers) / n);
    const double denom = std::log(1.0 - (epsilon * epsilon * epsilon));
    const double needed = denom < 0.0 ? std::ceil(std::log(1.0 - opts.probability) / denom) : 1.0;
    budget = std::clamp(static_cast<int>(std::min(needed, 1e9)), 1, std::max(1, opts.maxIterations));
  }
}

Sophus::Sim3d Sim3Solver::alignHorn(const std::vector<Eigen::Vector3d>& pointsA,
                                    const std::vector<Eigen::Vector3d>& pointsB, bool fixScale) {
  const Eigen::Vector3d ca = centroid(pointsA);
  const Eigen::Vector3d cb = centroid(pointsB);
  Eigen::Matrix3d s = Eigen::Matrix3d::Zero();  // s(i, j) = sum a_i * b_j
  double sumA = 0.0;
  double sumB = 0.0;
  for (std::size_t i = 0; i < pointsA.size(); ++i) {
    const Eigen::Vector3d pa = pointsA[i] - ca;
    const Eigen::Vector3d pb = pointsB[i] - cb;
    s += pa * pb.transpose();
    sumA += pa.squaredNorm();
    sumB += pb.squaredNorm();
  }
  Eigen::Matrix4d n;
  n << s(0, 0) + s(1, 1) + s(2, 2), s(1, 2) - s(2, 1), s(2, 0) - s(0, 2), s(0, 1) - s(1, 0),  //
      s(1, 2) - s(2, 1), s(0, 0) - s(1, 1) - s(2, 2), s(0, 1) + s(1, 0), s(2, 0) + s(0, 2),   //
      s(2, 0) - s(0, 2), s(0, 1) + s(1, 0), -s(0, 0) + s(1, 1) - s(2, 2), s(1, 2) + s(2, 1),  //
      s(0, 1) - s(1, 0), s(2, 0) + s(0, 2), s(1, 2) + s(2, 1), -s(0, 0) - s(1, 1) + s(2, 2);
  const Eigen::Vector4d q = largestEigenvector(n);
  const Eigen::Quaterniond rot(q(0), q(1), q(2), q(3));  // (w, x, y, z)
  const Eigen::Quaterniond unit = rot.normalized();
  const double scale = (fixScale || sumA <= 0.0) ? 1.0 : std::sqrt(sumB / sumA);
  const Eigen::Vector3d t = cb - (scale * (unit * ca));
  return Sophus::Sim3d(Sophus::RxSO3d(scale, unit), t);
}

int Sim3Solver::countInliers(const Sophus::Sim3d& t12, std::vector<bool>& flags) const {
  const Sophus::Sim3d t21 = t12.inverse();
  flags.assign(data.size(), false);
  int count = 0;
  for (std::size_t i = 0; i < data.size(); ++i) {
    const auto& c = data[i];
    const bool ok = reprojectionError(cam, t12 * c.p2, c.uv1) < c.maxError1 &&
                    reprojectionError(cam, t21 * c.p1, c.uv2) < c.maxError2;
    flags[i] = ok;
    count += ok ? 1 : 0;
  }
  return count;
}

std::expected<Sim3Result, Sim3Failure> Sim3Solver::iterate(int numIterations) {
  const auto n = data.size();
  if (n < kSampleSize) {
    return std::unexpected(Sim3Failure::tooFewCorrespondences);
  }
  if (std::cmp_less(n, opts.minInliers)) {
    return std::unexpected(Sim3Failure::exhausted);
  }
  Sim3Result best;
  std::vector<bool> flags;
  std::vector<std::size_t> pool(n);
  std::vector<Eigen::Vector3d> sampleA(kSampleSize);
  std::vector<Eigen::Vector3d> sampleB(kSampleSize);
  for (int it = 0; it < numIterations && done < budget; ++it) {
    ++done;
    // Partial Fisher-Yates with raw mt19937 output (the distributions are not portable across standard libraries).
    std::iota(pool.begin(), pool.end(), std::size_t{0});
    for (std::size_t k = 0; k < kSampleSize; ++k) {
      const std::size_t pick = k + (rng() % (n - k));
      std::swap(pool[k], pool[pick]);
      sampleA[k] = data[pool[k]].p2;
      sampleB[k] = data[pool[k]].p1;
    }
    const Sophus::Sim3d t12 = alignHorn(sampleA, sampleB, opts.fixScale);
    const int inliers = countInliers(t12, flags);
    if (inliers <= bestInliers) {
      continue;
    }
    bestInliers = inliers;
    best.t12 = t12;
    best.inliers = flags;
    best.numInliers = inliers;
    if (inliers <= opts.minInliers) {  // the original accepts more than `minInliers`, not exactly that many
      continue;
    }
    // Refine on all inliers of the winning hypothesis; keep it only if it does not lose inliers.
    std::vector<Eigen::Vector3d> a;
    std::vector<Eigen::Vector3d> b;
    for (std::size_t i = 0; i < n; ++i) {
      if (best.inliers[i]) {
        a.push_back(data[i].p2);
        b.push_back(data[i].p1);
      }
    }
    const Sophus::Sim3d refined = alignHorn(a, b, opts.fixScale);
    const int refinedInliers = countInliers(refined, flags);
    if (refinedInliers >= best.numInliers) {
      best.t12 = refined;
      best.inliers = flags;
      best.numInliers = refinedInliers;
    }
    return best;
  }
  return std::unexpected(done >= budget ? Sim3Failure::exhausted : Sim3Failure::notConverged);
}

}  // namespace orb::loop

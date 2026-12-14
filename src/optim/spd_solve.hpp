// Small dense solver for the 6 x 6 normal equations of the pose optimizer. Kept in a separate header so the tests can
// compare it with Eigen. Not part of the public optim API.
#pragma once

#include <Eigen/Core>
#include <cmath>
#include <optional>

namespace orb::optim::detail {

using Matrix6d = Eigen::Matrix<double, 6, 6>;
using Vector6d = Eigen::Matrix<double, 6, 1>;

/// A pivot at or below `kRelativePivotLimit` times the matching diagonal entry means the matrix is (numerically) not
/// positive definite: a rank-deficient normal matrix loses a pivot to rounding error of that relative size.
inline constexpr double kRelativePivotLimit = 1e-12;

/// Solves `a * x = b` for a symmetric positive definite `a` by Cholesky decomposition (a = L * L^T, then a forward and
/// a backward substitution). Only the lower triangle of `a` is read. Returns nothing when `a` is not positive definite
/// (zero, negative or relatively tiny pivot) or the result is not finite.
///
/// Hand-written instead of `Eigen::LDLT`: GCC 15 at -O3 reports a false `-Wnull-dereference` in the inlined LDLT code
/// (an error with warnings-as-errors, which are never suppressed in this project).
[[nodiscard]] inline std::optional<Vector6d> solveSpd6(const Matrix6d& a, const Vector6d& b) {
  Matrix6d chol = Matrix6d::Zero();
  for (int r = 0; r < 6; ++r) {
    for (int c = 0; c <= r; ++c) {
      double sum = a(r, c);
      for (int k = 0; k < c; ++k) sum -= chol(r, k) * chol(c, k);
      if (r == c) {
        if (!(a(r, r) > 0.0) || !(sum > kRelativePivotLimit * a(r, r))) return std::nullopt;
        chol(r, r) = std::sqrt(sum);
      } else {
        chol(r, c) = sum / chol(c, c);
      }
    }
  }
  Vector6d x = b;
  for (int r = 0; r < 6; ++r) {  // L * y = b
    for (int k = 0; k < r; ++k) x[r] -= chol(r, k) * x[k];
    x[r] /= chol(r, r);
  }
  for (int r = 5; r >= 0; --r) {  // L^T * x = y
    for (int k = r + 1; k < 6; ++k) x[r] -= chol(k, r) * x[k];
    x[r] /= chol(r, r);
  }
  if (!x.allFinite()) return std::nullopt;
  return x;
}

}  // namespace orb::optim::detail

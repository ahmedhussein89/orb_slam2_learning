#include "io/euroc_groundtruth.hpp"

#include <Eigen/Core>
#include <Eigen/Geometry>
#include <algorithm>
#include <array>
#include <charconv>
#include <cmath>
#include <format>
#include <fstream>
#include <iterator>
#include <sstream>
#include <string>
#include <system_error>

namespace orb {
namespace {

constexpr std::size_t kMinFields = 8;  // timestamp, position (3), quaternion w x y z (4)

IoError malformed(std::size_t lineNumber, std::string_view what) {
  return IoError{.code = IoErrc::Malformed, .message = std::format("ground truth line {}: {}", lineNumber, what)};
}

std::string_view trim(std::string_view s) {
  while (!s.empty() && (s.front() == ' ' || s.front() == '\t' || s.front() == '\r')) s.remove_prefix(1);
  while (!s.empty() && (s.back() == ' ' || s.back() == '\t' || s.back() == '\r')) s.remove_suffix(1);
  return s;
}

template <typename T>
bool parseNumber(std::string_view field, T& out) {
  field = trim(field);
  const char* end = field.data() + field.size();
  const auto [ptr, ec] = std::from_chars(field.data(), end, out);
  return ec == std::errc{} && ptr == end;
}

}  // namespace

std::expected<std::vector<GroundTruthSample>, IoError> parseEurocGroundTruth(std::string_view text) {
  std::vector<GroundTruthSample> samples;
  std::size_t lineNumber = 0;
  while (!text.empty()) {
    const std::size_t eol = text.find('\n');
    const std::string_view line = trim(text.substr(0, eol));
    text = eol == std::string_view::npos ? std::string_view{} : text.substr(eol + 1);
    ++lineNumber;
    if (line.empty() || line.front() == '#') continue;

    std::int64_t stamp = 0;
    std::array<double, kMinFields - 1> v{};
    std::size_t count = 0;
    std::string_view rest = line;
    while (count < kMinFields) {
      const std::size_t comma = rest.find(',');
      const std::string_view field = rest.substr(0, comma);
      const bool ok = count == 0 ? parseNumber(field, stamp) : parseNumber(field, v[count - 1]);
      if (!ok) return std::unexpected(malformed(lineNumber, std::format("bad number '{}'", field)));
      ++count;
      if (comma == std::string_view::npos) break;
      rest = rest.substr(comma + 1);
    }
    if (count < kMinFields) {
      return std::unexpected(malformed(lineNumber, std::format("expected at least {} fields", kMinFields)));
    }
    Eigen::Quaterniond q(v[3], v[4], v[5], v[6]);  // w x y z
    if (!(q.norm() > 0.0) || !std::isfinite(q.norm())) return std::unexpected(malformed(lineNumber, "bad quaternion"));
    q.normalize();
    if (!samples.empty() && stamp <= samples.back().timestampNs) {
      return std::unexpected(malformed(lineNumber, "timestamp not increasing"));
    }
    samples.push_back({stamp, Sophus::SE3d(q, Eigen::Vector3d(v[0], v[1], v[2]))});
  }
  return samples;
}

std::expected<std::vector<GroundTruthSample>, IoError> loadEurocGroundTruth(const std::filesystem::path& path) {
  std::error_code ec;
  if (!std::filesystem::is_regular_file(path, ec)) {
    return std::unexpected(
        IoError{.code = IoErrc::NotFound, .message = std::format("ground truth '{}' not found", path.string())});
  }
  std::ifstream in(path, std::ios::in | std::ios::binary);
  if (!in.is_open()) {
    return std::unexpected(
        IoError{.code = IoErrc::OpenFailed, .message = std::format("cannot open '{}'", path.string())});
  }
  std::ostringstream buffer;
  buffer << in.rdbuf();
  if (in.bad()) {
    return std::unexpected(
        IoError{.code = IoErrc::OpenFailed, .message = std::format("read error '{}'", path.string())});
  }
  return parseEurocGroundTruth(buffer.str());
}

Sophus::SE3d camToBodyPose(const Sophus::SE3d& T_W_C, const Sophus::SE3d& T_BS) { return T_W_C * T_BS.inverse(); }

std::optional<AteResult> computeAte(std::span<const TimedPose> estimateCam0,
                                    std::span<const GroundTruthSample> groundTruth, const Sophus::SE3d& T_BS,
                                    std::int64_t maxDtNs) {
  std::vector<Eigen::Vector3d> est;
  std::vector<Eigen::Vector3d> gt;
  est.reserve(estimateCam0.size());
  gt.reserve(estimateCam0.size());
  for (const TimedPose& sample : estimateCam0) {
    const auto next = std::ranges::lower_bound(groundTruth, sample.timestamp_ns, {}, &GroundTruthSample::timestampNs);
    const GroundTruthSample* best = nullptr;
    if (next != groundTruth.end()) best = &*next;
    if (next != groundTruth.begin()) {
      const GroundTruthSample* prev = &*std::prev(next);
      if (best == nullptr || sample.timestamp_ns - prev->timestampNs <= best->timestampNs - sample.timestamp_ns) {
        best = prev;
      }
    }
    if (best == nullptr || std::abs(best->timestampNs - sample.timestamp_ns) > maxDtNs) continue;
    est.push_back(camToBodyPose(sample.pose, T_BS).translation());
    gt.push_back(best->T_W_B.translation());
  }
  if (est.size() < 3) return std::nullopt;

  const auto n = static_cast<Eigen::Index>(est.size());
  Eigen::Matrix3Xd src(3, n);
  Eigen::Matrix3Xd dst(3, n);
  for (Eigen::Index i = 0; i < n; ++i) {
    src.col(i) = est[static_cast<std::size_t>(i)];
    dst.col(i) = gt[static_cast<std::size_t>(i)];
  }
  const Eigen::Matrix4d align = Eigen::umeyama(src, dst, false);
  std::vector<double> errors(est.size());
  for (Eigen::Index i = 0; i < n; ++i) {
    const Eigen::Vector3d p = align.topLeftCorner<3, 3>() * src.col(i) + align.topRightCorner<3, 1>();
    errors[static_cast<std::size_t>(i)] = (p - dst.col(i)).norm();
  }

  AteResult result;
  result.matched = errors.size();
  double sum = 0.0;
  double sumSq = 0.0;
  for (const double e : errors) {
    sum += e;
    sumSq += e * e;
  }
  const auto count = static_cast<double>(errors.size());
  result.rmse = std::sqrt(sumSq / count);
  result.mean = sum / count;
  std::ranges::sort(errors);
  const std::size_t mid = errors.size() / 2;
  result.median = errors.size() % 2 != 0 ? errors[mid] : 0.5 * (errors[mid - 1] + errors[mid]);
  result.max = errors.back();
  return result;
}

}  // namespace orb

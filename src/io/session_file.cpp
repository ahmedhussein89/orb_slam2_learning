#include "io/session_file.hpp"

#include <Eigen/Geometry>
#include <charconv>
#include <cstddef>
#include <format>
#include <fstream>
#include <string>
#include <string_view>
#include <system_error>

namespace orb {
namespace {

constexpr std::string_view kHeader = "orb_slam2_session 2";
constexpr std::size_t kFieldCount = 16;

IoError malformed(std::size_t lineNo, std::string_view what) {
  return IoError{.code = IoErrc::Malformed, .message = std::format("session line {}: {}", lineNo, what)};
}

template <typename T>
bool parseNumber(std::string_view text, T& out) {
  const auto* end = text.data() + text.size();
  const auto [ptr, ec] = std::from_chars(text.data(), end, out);
  return ec == std::errc{} && ptr == end;
}

std::expected<SessionRecord, IoError> parseLine(std::string_view line, std::size_t lineNo) {
  std::vector<std::string_view> fields;
  while (!line.empty()) {
    const std::size_t space = line.find(' ');
    fields.push_back(line.substr(0, space));
    line = space == std::string_view::npos ? std::string_view{} : line.substr(space + 1);
  }
  if (fields.size() != kFieldCount) {
    return std::unexpected(malformed(lineNo, std::format("expected {} fields, got {}", kFieldCount, fields.size())));
  }
  SessionRecord rec;
  int state = 0;
  int keyFrame = 0;
  double v[7] = {};
  bool good = parseNumber(fields[0], rec.timestampNs) && parseNumber(fields[1], state) &&
              parseNumber(fields[2], rec.numKeypoints) && parseNumber(fields[3], rec.numStereoMatches) &&
              parseNumber(fields[4], rec.numMatches) && parseNumber(fields[5], rec.numInliers) &&
              parseNumber(fields[6], keyFrame) && parseNumber(fields[7], rec.buildMs) &&
              parseNumber(fields[8], rec.trackMs);
  for (std::size_t i = 0; i < 7; ++i) {
    good = good && parseNumber(fields[9 + i], v[i]);
  }
  if (!good || state < 0 || state > 2 || (keyFrame != 0 && keyFrame != 1)) {
    return std::unexpected(malformed(lineNo, "bad number or value"));
  }
  rec.state = static_cast<SessionState>(state);
  rec.keyFrameInserted = keyFrame == 1;
  const Eigen::Quaterniond q(v[6], v[3], v[4], v[5]);  // w, x, y, z; stored as tx ty tz qx qy qz qw
  if (q.norm() < 0.5) {
    return std::unexpected(malformed(lineNo, "zero quaternion"));
  }
  rec.tWc = Sophus::SE3d(q.normalized(), Eigen::Vector3d(v[0], v[1], v[2]));
  return rec;
}

}  // namespace

std::expected<void, IoError> writeSession(const std::filesystem::path& path, std::span<const SessionRecord> records) {
  std::ofstream out(path, std::ios::out | std::ios::trunc);
  if (!out.is_open()) {
    return std::unexpected(
        IoError{.code = IoErrc::OpenFailed, .message = std::format("cannot open '{}' for writing", path.string())});
  }
  out << kHeader << '\n';
  for (const SessionRecord& r : records) {
    const Eigen::Vector3d t = r.tWc.translation();
    const Eigen::Quaterniond q = r.tWc.unit_quaternion();
    out << std::format("{} {} {} {} {} {} {} {} {} {} {} {} {} {} {} {}\n", r.timestampNs, static_cast<int>(r.state),
                       r.numKeypoints, r.numStereoMatches, r.numMatches, r.numInliers, r.keyFrameInserted ? 1 : 0,
                       r.buildMs, r.trackMs, t.x(), t.y(), t.z(), q.x(), q.y(), q.z(), q.w());
  }
  out.flush();
  if (!out) {
    return std::unexpected(
        IoError{.code = IoErrc::OpenFailed, .message = std::format("write error on '{}'", path.string())});
  }
  return {};
}

std::expected<std::vector<SessionRecord>, IoError> readSession(const std::filesystem::path& path) {
  std::ifstream in(path);
  if (!in.is_open()) {
    return std::unexpected(
        IoError{.code = IoErrc::NotFound, .message = std::format("cannot open '{}'", path.string())});
  }
  std::string line;
  if (!std::getline(in, line) || line != kHeader) {
    return std::unexpected(malformed(1, "missing or unknown header"));
  }
  std::vector<SessionRecord> records;
  std::size_t lineNo = 1;
  while (std::getline(in, line)) {
    ++lineNo;
    if (!line.empty() && line.back() == '\r') {
      line.pop_back();
    }
    if (line.empty()) {
      continue;
    }
    auto rec = parseLine(line, lineNo);
    if (!rec) {
      return std::unexpected(rec.error());
    }
    records.push_back(*rec);
  }
  return records;
}

std::vector<TimedPose> sessionTrajectory(std::span<const SessionRecord> records) {
  std::vector<TimedPose> trajectory;
  for (const SessionRecord& r : records) {
    if (r.state == SessionState::ok) {
      trajectory.push_back({.timestamp_ns = r.timestampNs, .pose = r.tWc});
    }
  }
  return trajectory;
}

}  // namespace orb

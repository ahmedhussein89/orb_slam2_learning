#include "core/sensor_config.hpp"

#include <Eigen/Geometry>
#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdlib>
#include <fstream>
#include <iterator>
#include <optional>
#include <string>
#include <system_error>
#include <utility>
#include <vector>

// Why not cv::FileStorage here: Kalibr's sensor.yaml has no `%YAML:1.0` directive, a `#` comment header, trailing
// `# ...` comments after values and `T_BS` is a plain mapping (cols/rows/data) without the `!!opencv-matrix` tag.
// OpenCV's parser is built for its own writer's output and these details are not guaranteed to parse (and cannot be
// checked without running it), so the few keys needed are read by a small line-based parser that is fully testable.

namespace orb {
namespace {

template <typename T>
using Result = std::expected<T, ConfigError>;

struct Line final {
  std::size_t indent = 0;
  std::string text;  // comment stripped, trimmed, never empty
};

constexpr std::string_view kBlanks = " \t\r";

std::string trim(std::string_view s) {
  const auto first = s.find_first_not_of(kBlanks);
  if (first == std::string_view::npos) return {};
  const auto last = s.find_last_not_of(kBlanks);
  return std::string(s.substr(first, last - first + 1));
}

/// Splits into lines, strips `#` comments and blank lines, remembers the indentation.
std::vector<Line> splitLines(std::string_view text) {
  std::vector<Line> lines;
  std::size_t pos = 0;
  while (pos <= text.size()) {
    std::size_t end = text.find('\n', pos);
    if (end == std::string_view::npos) end = text.size();
    std::string_view raw = text.substr(pos, end - pos);
    pos = end + 1;

    if (const auto hash = raw.find('#'); hash != std::string_view::npos) raw = raw.substr(0, hash);
    std::string trimmed = trim(raw);
    if (trimmed.empty()) continue;
    const std::size_t indent = raw.find_first_not_of(" \t");
    lines.push_back(Line{.indent = indent, .text = std::move(trimmed)});
  }
  return lines;
}

ConfigError makeError(ConfigErrorKind kind, const std::string& key, const std::string& message) {
  return ConfigError{.kind = kind, .key = key, .message = message};
}

std::unexpected<ConfigError> missing(const std::string& key) {
  return std::unexpected(makeError(ConfigErrorKind::MissingKey, key, "missing required key '" + key + "'"));
}

std::unexpected<ConfigError> invalid(const std::string& key, const std::string& what) {
  return std::unexpected(makeError(ConfigErrorKind::InvalidValue, key, "invalid value for key '" + key + "': " + what));
}

/// Value text of `key:` found in lines [begin, end) at any indentation. A `[` list may continue over several lines.
std::optional<std::string> findValue(const std::vector<Line>& lines, const std::string& key, std::size_t begin,
                                     std::size_t end, bool topLevelOnly) {
  const std::string prefix = key + ":";
  for (std::size_t i = begin; i < end; ++i) {
    const Line& line = lines[i];
    if (topLevelOnly && line.indent != 0) continue;
    if (!line.text.starts_with(prefix)) continue;
    std::string value = trim(std::string_view(line.text).substr(prefix.size()));
    if (value.starts_with('[')) {
      for (std::size_t j = i + 1; !value.contains(']') && j < lines.size(); ++j) {
        value += ' ';
        value += lines[j].text;
      }
    }
    return value;
  }
  return std::nullopt;
}

std::optional<double> parseDouble(const std::string& token) {
  if (token.empty()) return std::nullopt;
  char* end = nullptr;
  const double value = std::strtod(token.c_str(), &end);
  if (end != token.c_str() + token.size() || !std::isfinite(value)) return std::nullopt;
  return value;
}

/// Parses "[a, b, c]" (a trailing comma is allowed).
std::optional<std::vector<double>> parseList(const std::string& value) {
  if (value.size() < 2 || value.front() != '[' || value.back() != ']') return std::nullopt;
  const std::string inner = value.substr(1, value.size() - 2);
  std::vector<double> numbers;
  std::size_t pos = 0;
  while (pos <= inner.size()) {
    std::size_t comma = inner.find(',', pos);
    if (comma == std::string::npos) comma = inner.size();
    const std::string token = trim(std::string_view(inner).substr(pos, comma - pos));
    pos = comma + 1;
    if (token.empty()) {
      if (comma == inner.size()) break;  // trailing comma / empty list
      return std::nullopt;
    }
    const auto number = parseDouble(token);
    if (!number) return std::nullopt;
    numbers.push_back(*number);
  }
  return numbers;
}

Result<std::string> readString(const std::vector<Line>& lines, const std::string& key) {
  const auto value = findValue(lines, key, 0, lines.size(), true);
  if (!value) return missing(key);
  std::string text = *value;
  if (text.size() >= 2 && (text.front() == '"' || text.front() == '\'') && text.back() == text.front()) {
    text = text.substr(1, text.size() - 2);
  }
  if (text.empty()) return invalid(key, "empty value");
  return text;
}

Result<double> readNumber(const std::vector<Line>& lines, const std::string& key) {
  const auto value = findValue(lines, key, 0, lines.size(), true);
  if (!value) return missing(key);
  const auto number = parseDouble(*value);
  if (!number) return invalid(key, "expected a number");
  return *number;
}

Result<std::vector<double>> readList(const std::vector<Line>& lines, const std::string& key, std::size_t expectedSize) {
  const auto value = findValue(lines, key, 0, lines.size(), true);
  if (!value) return missing(key);
  auto numbers = parseList(*value);
  if (!numbers) return invalid(key, "expected a list of numbers like [1.0, 2.0]");
  if (expectedSize != 0 && numbers->size() != expectedSize) {
    return invalid(key,
                   "expected " + std::to_string(expectedSize) + " numbers, got " + std::to_string(numbers->size()));
  }
  return std::move(*numbers);
}

Result<Sophus::SE3d> readExtrinsics(const std::vector<Line>& lines) {
  const std::string key = "T_BS";
  const auto found =
      std::ranges::find_if(lines, [](const Line& line) { return line.indent == 0 && line.text.starts_with("T_BS:"); });
  if (found == lines.end()) return missing(key);
  const std::size_t start = static_cast<std::size_t>(found - lines.begin());

  // The block is every following line that is indented.
  std::size_t end = start + 1;
  while (end < lines.size() && lines[end].indent > 0) ++end;

  const auto data = findValue(lines, "data", start + 1, end, false);
  if (!data) return missing("T_BS.data");
  const auto numbers = parseList(*data);
  if (!numbers) return invalid("T_BS.data", "expected a list of 16 numbers");
  if (numbers->size() != 16) {
    return invalid("T_BS.data", "expected 16 numbers (4x4 row-major), got " + std::to_string(numbers->size()));
  }

  const Eigen::Map<const Eigen::Matrix<double, 4, 4, Eigen::RowMajor>> mapped(numbers->data());
  const Eigen::Matrix4d tMat = mapped;

  constexpr double kTol = 1e-5;
  const Eigen::Matrix3d rMat = tMat.topLeftCorner<3, 3>();
  const Eigen::Vector4d lastRow = tMat.row(3).transpose();
  if ((lastRow - Eigen::Vector4d(0.0, 0.0, 0.0, 1.0)).norm() > kTol) {
    return invalid("T_BS.data", "last row must be [0, 0, 0, 1]");
  }
  if ((rMat.transpose() * rMat - Eigen::Matrix3d::Identity()).norm() > kTol || rMat.determinant() <= 0.0) {
    return invalid("T_BS.data", "upper-left 3x3 block is not a rotation matrix");
  }

  // Normalising the quaternion removes the rounding left in the file's 12-digit rotation.
  Eigen::Quaterniond q(rMat);
  q.normalize();
  return Sophus::SE3d(Sophus::SO3d(q), Eigen::Vector3d(tMat.topRightCorner<3, 1>()));
}

}  // namespace

std::expected<SensorConfig, ConfigError> parse_sensor_config(std::string_view text) {
  const std::vector<Line> lines = splitLines(text);
  SensorConfig cfg;

  auto extrinsics = readExtrinsics(lines);
  if (!extrinsics) return std::unexpected(std::move(extrinsics).error());
  cfg.T_BS = *extrinsics;

  auto rate = readNumber(lines, "rate_hz");
  if (!rate) return std::unexpected(std::move(rate).error());
  if (*rate <= 0.0) return invalid("rate_hz", "must be > 0");
  cfg.rateHz = *rate;

  auto resolution = readList(lines, "resolution", 2);
  if (!resolution) return std::unexpected(std::move(resolution).error());
  const double w = (*resolution)[0];
  const double h = (*resolution)[1];
  if (w < 1.0 || h < 1.0 || w != std::floor(w) || h != std::floor(h)) {
    return invalid("resolution", "expected two positive integers [width, height]");
  }
  cfg.width = static_cast<int>(w);
  cfg.height = static_cast<int>(h);

  auto model = readString(lines, "camera_model");
  if (!model) return std::unexpected(std::move(model).error());
  cfg.cameraModel = std::move(*model);

  auto intrinsics = readList(lines, "intrinsics", 4);
  if (!intrinsics) return std::unexpected(std::move(intrinsics).error());
  cfg.fx = (*intrinsics)[0];
  cfg.fy = (*intrinsics)[1];
  cfg.cx = (*intrinsics)[2];
  cfg.cy = (*intrinsics)[3];
  if (cfg.fx <= 0.0 || cfg.fy <= 0.0) return invalid("intrinsics", "focal lengths must be > 0");

  auto distortionModel = readString(lines, "distortion_model");
  if (!distortionModel) return std::unexpected(std::move(distortionModel).error());
  cfg.distortionModel = std::move(*distortionModel);

  auto coefficients = readList(lines, "distortion_coefficients", 0);
  if (!coefficients) return std::unexpected(std::move(coefficients).error());
  if (coefficients->size() < 4) return invalid("distortion_coefficients", "expected at least 4 coefficients");
  cfg.distortionCoefficients = std::move(*coefficients);

  return cfg;
}

std::expected<SensorConfig, ConfigError> load_sensor_config(const std::filesystem::path& path) {
  const std::string name = path.string();
  std::error_code ec;
  std::ifstream in(path, std::ios::binary);
  if (!std::filesystem::is_regular_file(path, ec) || !in) {
    return std::unexpected(makeError(ConfigErrorKind::FileNotOpen, {}, name + ": cannot open sensor file"));
  }
  const auto size = std::filesystem::file_size(path, ec);
  if (ec) return std::unexpected(makeError(ConfigErrorKind::FileNotOpen, {}, name + ": cannot read sensor file"));
  std::string text(static_cast<std::size_t>(size), '\0');
  in.read(text.data(), static_cast<std::streamsize>(text.size()));
  if (static_cast<std::size_t>(in.gcount()) != text.size()) {
    return std::unexpected(makeError(ConfigErrorKind::FileNotOpen, {}, name + ": cannot read sensor file"));
  }

  auto result = parse_sensor_config(text);
  if (!result) result.error().message = name + ": " + result.error().message;
  return result;
}

}  // namespace orb

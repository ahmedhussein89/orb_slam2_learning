#include "io/euroc_loader.hpp"

#include <opencv2/imgcodecs.hpp>

#include <algorithm>
#include <charconv>
#include <cstddef>
#include <format>
#include <fstream>
#include <initializer_list>
#include <string>
#include <string_view>
#include <system_error>
#include <utility>

namespace orb {
namespace {

namespace fs = std::filesystem;

struct CsvEntry final {
  std::int64_t timestamp_ns = 0;
  std::string filename;
};

std::string_view trim(std::string_view text) {
  constexpr std::string_view kWhitespace = " \t\r\n";
  const std::size_t first = text.find_first_not_of(kWhitespace);
  if (first == std::string_view::npos) {
    return {};
  }
  const std::size_t last = text.find_last_not_of(kWhitespace);
  return text.substr(first, last - first + 1);
}

std::unexpected<IoError> make_error(IoErrc code, std::string message) {
  return std::unexpected(IoError{.code = code, .message = std::move(message)});
}

bool parse_int64(std::string_view text, std::int64_t& value) {
  if (text.empty()) {
    return false;
  }
  const char* const begin = text.data();
  const char* const end = begin + text.size();
  const auto [ptr, ec] = std::from_chars(begin, end, value);
  return ec == std::errc{} && ptr == end;
}

/// Reads one ASL data.csv. Result is sorted by timestamp and has unique timestamps.
std::expected<std::vector<CsvEntry>, IoError> read_camera_csv(const fs::path& csv_path) {
  std::ifstream file(csv_path);
  if (!file.is_open()) {
    return make_error(IoErrc::OpenFailed, std::format("cannot open '{}'", csv_path.string()));
  }

  std::vector<CsvEntry> entries;
  std::string raw_line;
  std::size_t line_number = 0;
  while (std::getline(file, raw_line)) {
    ++line_number;
    const std::string_view line = trim(raw_line);
    if (line.empty() || line.front() == '#') continue;

    const std::size_t comma = line.find(',');
    if (comma == std::string_view::npos) {
      return make_error(IoErrc::Malformed, std::format("{}:{}: expected '<timestamp_ns>,<filename>', got '{}'",
                                                       csv_path.string(), line_number, line));
    }
    const std::string_view timestamp_text = trim(line.substr(0, comma));
    const std::string_view filename = trim(line.substr(comma + 1));

    CsvEntry entry;
    if (!parse_int64(timestamp_text, entry.timestamp_ns)) {
      return make_error(IoErrc::Malformed, std::format("{}:{}: invalid timestamp '{}' (expected integer nanoseconds)",
                                                       csv_path.string(), line_number, timestamp_text));
    }
    if (filename.empty() || filename.contains(',')) {
      return make_error(IoErrc::Malformed,
                        std::format("{}:{}: invalid filename '{}'", csv_path.string(), line_number, filename));
    }
    entry.filename = std::string(filename);
    entries.push_back(std::move(entry));
  }
  if (file.bad()) {
    return make_error(IoErrc::OpenFailed, std::format("read error in '{}'", csv_path.string()));
  }

  std::ranges::sort(entries, {}, &CsvEntry::timestamp_ns);
  const auto duplicate = std::ranges::adjacent_find(
      entries, [](const CsvEntry& a, const CsvEntry& b) { return a.timestamp_ns == b.timestamp_ns; });
  if (duplicate != entries.end()) {
    return make_error(IoErrc::Malformed,
                      std::format("{}: duplicate timestamp {}", csv_path.string(), duplicate->timestamp_ns));
  }
  return entries;
}

std::expected<void, IoError> require_directory(const fs::path& dir, std::string_view what) {
  std::error_code errorCode;
  if (!fs::is_directory(dir, errorCode)) {
    return make_error(IoErrc::NotFound, std::format("{} not found: '{}'", what, dir.string()));
  }
  return {};
}

}  // namespace

std::expected<std::vector<StereoPairPaths>, IoError> load_euroc_pairs(const fs::path& sequence_dir) {
  if (auto ok = require_directory(sequence_dir, "sequence directory"); !ok) {
    return std::unexpected(ok.error());
  }

  const fs::path cam0Dir = sequence_dir / "mav0" / "cam0";
  const fs::path cam1Dir = sequence_dir / "mav0" / "cam1";
  for (const fs::path* camDir : {&cam0Dir, &cam1Dir}) {
    if (auto ok = require_directory(*camDir, "camera directory"); !ok) {
      return std::unexpected(ok.error());
    }
    if (auto ok = require_directory(*camDir / "data", "image directory"); !ok) {
      return std::unexpected(ok.error());
    }
    std::error_code errorCode;
    if (!fs::is_regular_file(*camDir / "data.csv", errorCode)) {
      return make_error(IoErrc::NotFound, std::format("file not found: '{}'", (*camDir / "data.csv").string()));
    }
  }

  auto left = read_camera_csv(cam0Dir / "data.csv");
  if (!left) {
    return std::unexpected(left.error());
  }
  auto right = read_camera_csv(cam1Dir / "data.csv");
  if (!right) {
    return std::unexpected(right.error());
  }

  if (left->empty()) {
    return make_error(IoErrc::Malformed, std::format("no images listed in '{}'", (cam0Dir / "data.csv").string()));
  }

  std::vector<StereoPairPaths> pairs;
  pairs.reserve(left->size());
  std::size_t i = 0;
  std::size_t j = 0;
  while (i < left->size() && j < right->size()) {
    const CsvEntry& l = (*left)[i];
    const CsvEntry& r = (*right)[j];
    if (l.timestamp_ns == r.timestamp_ns) {
      pairs.push_back({.timestamp_ns = l.timestamp_ns,
                       .left = cam0Dir / "data" / l.filename,
                       .right = cam1Dir / "data" / r.filename});
      ++i;
      ++j;
    } else if (l.timestamp_ns < r.timestamp_ns) {
      return make_error(IoErrc::Unmatched,
                        std::format("left (cam0) timestamp {} has no matching right (cam1) timestamp", l.timestamp_ns));
    } else {
      return make_error(IoErrc::Unmatched,
                        std::format("right (cam1) timestamp {} has no matching left (cam0) timestamp", r.timestamp_ns));
    }
  }
  if (i < left->size()) {
    return make_error(IoErrc::Unmatched, std::format("left (cam0) timestamp {} has no matching right (cam1) timestamp",
                                                     (*left)[i].timestamp_ns));
  }
  if (j < right->size()) {
    return make_error(IoErrc::Unmatched, std::format("right (cam1) timestamp {} has no matching left (cam0) timestamp",
                                                     (*right)[j].timestamp_ns));
  }
  return pairs;
}

std::expected<cv::Mat, IoError> load_gray_image(const fs::path& path) {
  std::error_code errorCode;
  if (!fs::is_regular_file(path, errorCode)) {
    return make_error(IoErrc::NotFound, std::format("image not found: '{}'", path.string()));
  }
  cv::Mat image = cv::imread(path.string(), cv::IMREAD_GRAYSCALE);
  if (image.empty()) {
    return make_error(IoErrc::ImageRead, std::format("cannot decode image '{}'", path.string()));
  }
  return image;
}

std::expected<StereoImages, IoError> load_stereo_images(const StereoPairPaths& pair) {
  auto left = load_gray_image(pair.left);
  if (!left) {
    return std::unexpected(left.error());
  }
  auto right = load_gray_image(pair.right);
  if (!right) {
    return std::unexpected(right.error());
  }
  return StereoImages{.left = std::move(*left), .right = std::move(*right)};
}

}  // namespace orb

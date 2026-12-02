#include "core/config.hpp"

#include <opencv2/core.hpp>

#include <cstddef>
#include <exception>
#include <format>
#include <optional>
#include <string>
#include <system_error>
#include <utility>
#include <vector>

namespace orb {
namespace {

/// A matrix stored as `!!opencv-matrix` (rows, cols, dt, data), row-major.
struct RawMatrix {
  int rows = 0;
  int cols = 0;
  std::vector<double> data;
};

/// Reads typed values from an opened cv::FileStorage. The first problem is remembered and later reads return
/// defaults, so the caller reads all keys in order and checks error() once at the end (no exceptions needed).
class Reader {
 public:
  explicit Reader(const cv::FileStorage* fs) : fs_(fs) {}

  [[nodiscard]] const std::optional<ConfigError>& error() const noexcept { return error_; }

  void require(bool condition, const std::string& key, const std::string& what) {
    if (!condition) fail(ConfigErrorKind::InvalidValue, key, what);
  }

  double real(const std::string& key) {
    const auto node = find(key);
    if (!node) return 0.0;
    return as_real(*node, key);
  }

  double positive_real(const std::string& key) {
    const double value = real(key);
    require(value > 0.0, key, "must be > 0");
    return value;
  }

  double real_or(const std::string& key, double fallback) {
    const cv::FileNode node = (*fs_)[key];
    if (node.empty()) return fallback;
    return as_real(node, key);
  }

  int integer(const std::string& key) {
    const auto node = find(key);
    if (!node) return 0;
    if (!node->isInt()) {
      fail(ConfigErrorKind::InvalidValue, key, "expected an integer");
      return 0;
    }
    return static_cast<int>(*node);
  }

  int positive_int(const std::string& key) {
    const int value = integer(key);
    require(value > 0, key, "must be > 0");
    return value;
  }

  /// Matrix with the exact shape rows x cols; returns the row-major data (empty on error).
  std::vector<double> matrix(const std::string& key, int rows, int cols) {
    RawMatrix m = raw_matrix(key);
    if (error_) return {};
    if (m.rows != rows || m.cols != cols) {
      fail(ConfigErrorKind::InvalidValue, key,
           "expected a " + std::to_string(rows) + "x" + std::to_string(cols) + " matrix, got " +
               std::to_string(m.rows) + "x" + std::to_string(m.cols));
      return {};
    }
    return std::move(m.data);
  }

  /// Distortion vector: a 1xN or Nx1 matrix with N = 4 or 5.
  std::vector<double> distortion(const std::string& key) {
    RawMatrix m = raw_matrix(key);
    if (error_) return {};
    const bool vector_shape = m.rows == 1 || m.cols == 1;
    const std::size_t count = m.data.size();
    if (!vector_shape || (count != 4 && count != 5)) {
      fail(ConfigErrorKind::InvalidValue, key,
           "expected 4 or 5 distortion coefficients (1xN matrix), got " + std::to_string(m.rows) + "x" +
               std::to_string(m.cols));
      return {};
    }
    return std::move(m.data);
  }

 private:
  void fail(ConfigErrorKind kind, const std::string& key, const std::string& what) {
    if (error_) return;
    const std::string text = kind == ConfigErrorKind::MissingKey ? "missing required key '" + key + "'"
                                                                 : "invalid value for key '" + key + "': " + what;
    error_ = ConfigError{.kind = kind, .key = key, .message = text};
  }

  std::optional<cv::FileNode> find(const std::string& key) {
    cv::FileNode node = (*fs_)[key];
    if (node.empty()) {
      fail(ConfigErrorKind::MissingKey, key, "");
      return std::nullopt;
    }
    return node;
  }

  double as_real(const cv::FileNode& node, const std::string& key) {
    if (!node.isInt() && !node.isReal()) {
      fail(ConfigErrorKind::InvalidValue, key, "expected a number");
      return 0.0;
    }
    return node.real();
  }

  RawMatrix raw_matrix(const std::string& key) {
    RawMatrix m;
    const auto node = find(key);
    if (!node) return m;
    if (!node->isMap()) {
      fail(ConfigErrorKind::InvalidValue, key, "expected an opencv-matrix (rows, cols, dt, data)");
      return m;
    }
    const cv::FileNode rows = (*node)["rows"];
    const cv::FileNode cols = (*node)["cols"];
    const cv::FileNode data = (*node)["data"];
    if (!rows.isInt() || !cols.isInt() || !data.isSeq()) {
      fail(ConfigErrorKind::InvalidValue, key, "opencv-matrix needs integer rows, cols and a data sequence");
      return m;
    }
    m.rows = static_cast<int>(rows);
    m.cols = static_cast<int>(cols);
    if (m.rows <= 0 || m.cols <= 0) {
      fail(ConfigErrorKind::InvalidValue, key, "matrix rows and cols must be > 0");
      return m;
    }
    const std::size_t expected = static_cast<std::size_t>(m.rows) * static_cast<std::size_t>(m.cols);
    if (data.size() != expected) {
      fail(ConfigErrorKind::InvalidValue, key,
           "matrix data has " + std::to_string(data.size()) + " values, expected " + std::to_string(expected));
      return m;
    }
    m.data.reserve(expected);
    for (const cv::FileNode item : data) {
      if (!item.isInt() && !item.isReal()) {
        fail(ConfigErrorKind::InvalidValue, key, "matrix data must be numbers");
        return m;
      }
      m.data.push_back(item.real());
    }
    return m;
  }

  const cv::FileStorage* fs_;
  std::optional<ConfigError> error_;
};

template <int Rows, int Cols>
Eigen::Matrix<double, Rows, Cols> to_eigen(const std::vector<double>& values) {
  constexpr auto count = static_cast<std::size_t>(Rows * Cols);
  if (values.size() != count) return Eigen::Matrix<double, Rows, Cols>::Zero();  // an error is already recorded
  const Eigen::Map<const Eigen::Matrix<double, Rows, Cols, Eigen::RowMajor>> mapped(values.data());
  return Eigen::Matrix<double, Rows, Cols>(mapped);
}

RectificationConfig read_side(Reader& reader, const std::string& prefix) {
  RectificationConfig side;
  side.height = reader.positive_int(prefix + ".height");
  side.width = reader.positive_int(prefix + ".width");
  side.D = reader.distortion(prefix + ".D");
  side.K = to_eigen<3, 3>(reader.matrix(prefix + ".K", 3, 3));
  side.R = to_eigen<3, 3>(reader.matrix(prefix + ".R", 3, 3));
  side.P = to_eigen<3, 4>(reader.matrix(prefix + ".P", 3, 4));
  return side;
}

std::expected<Config, ConfigError> read_config(const cv::FileStorage& fs) {
  Reader reader(&fs);
  Config cfg;

  CameraConfig& cam = cfg.camera;
  cam.fx = reader.positive_real("Camera.fx");
  cam.fy = reader.positive_real("Camera.fy");
  cam.cx = reader.real("Camera.cx");
  cam.cy = reader.real("Camera.cy");
  cam.k1 = reader.real("Camera.k1");
  cam.k2 = reader.real("Camera.k2");
  cam.p1 = reader.real("Camera.p1");
  cam.p2 = reader.real("Camera.p2");
  cam.k3 = reader.real_or("Camera.k3", 0.0);
  cam.width = reader.positive_int("Camera.width");
  cam.height = reader.positive_int("Camera.height");
  cam.fps = reader.positive_real("Camera.fps");
  cam.bf = reader.positive_real("Camera.bf");
  cam.rgb = reader.integer("Camera.RGB") != 0;

  cfg.th_depth = reader.positive_real("ThDepth");

  cfg.left = read_side(reader, "LEFT");
  cfg.right = read_side(reader, "RIGHT");

  OrbConfig& orb_cfg = cfg.orb;
  orb_cfg.n_features = reader.positive_int("ORBextractor.nFeatures");
  orb_cfg.scale_factor = reader.real("ORBextractor.scaleFactor");
  reader.require(orb_cfg.scale_factor > 1.0, "ORBextractor.scaleFactor", "must be > 1");
  orb_cfg.n_levels = reader.positive_int("ORBextractor.nLevels");
  orb_cfg.ini_th_fast = reader.positive_int("ORBextractor.iniThFAST");
  orb_cfg.min_th_fast = reader.positive_int("ORBextractor.minThFAST");

  if (reader.error()) {
    return std::unexpected(*reader.error());
  }
  return cfg;
}

}  // namespace

std::expected<Config, ConfigError> load_config(const std::filesystem::path& path) {
  const std::string name = path.string();
  const auto fail = [&name](ConfigErrorKind kind, const std::string& why) {
    return std::unexpected(ConfigError{.kind = kind, .key = {}, .message = std::format("{}: {}", name, why)});
  };

  std::error_code errorCode;
  if (!std::filesystem::is_regular_file(path, errorCode)) {
    return fail(ConfigErrorKind::FileNotOpen, "cannot open settings file (not found or not a regular file)");
  }

  try {
    cv::FileStorage fileStorage;
    if (!fileStorage.open(name, cv::FileStorage::READ)) {
      return fail(ConfigErrorKind::ParseError, "cannot open or parse settings file as OpenCV YAML");
    }
    auto result = read_config(fileStorage);
    if (!result) {
      result.error().message = std::format("{}: {}", name, result.error().message);
    }
    return result;
  } catch (const std::exception& error) {
    return fail(ConfigErrorKind::ParseError, std::format("OpenCV failed to read the file: {}", error.what()));
  }
}

}  // namespace orb

#pragma once

#include "core/config_error.hpp"

#include <Eigen/Core>
#include <expected>
#include <filesystem>
#include <vector>

namespace orb {

/// Camera block of an ORB-SLAM2 settings file (`Camera.*` keys). Rectified pinhole model.
struct CameraConfig final {
  double fx = 0.0;
  double fy = 0.0;
  double cx = 0.0;
  double cy = 0.0;
  double k1 = 0.0;
  double k2 = 0.0;
  double p1 = 0.0;
  double p2 = 0.0;
  double k3 = 0.0;  ///< Optional key `Camera.k3`, 0 when absent.
  int width = 0;
  int height = 0;
  double fps = 0.0;
  double bf = 0.0;  ///< Baseline [m] times fx [px].
  bool rgb = false;

  /// Stereo baseline [m].
  [[nodiscard]] double baseline() const noexcept { return bf / fx; }
};

/// One camera of the stereo pair as stored under `LEFT.*` / `RIGHT.*` (raw calibration, used to build rectification
/// maps).
struct RectificationConfig final {
  int width = 0;
  int height = 0;
  std::vector<double> D;                            ///< Distortion coefficients (k1, k2, p1, p2[, k3]): 4 or 5 values.
  Eigen::Matrix3d K = Eigen::Matrix3d::Identity();  ///< Camera matrix of the raw image.
  Eigen::Matrix3d R = Eigen::Matrix3d::Identity();  ///< Rectification rotation.
  Eigen::Matrix<double, 3, 4> P = Eigen::Matrix<double, 3, 4>::Zero();  ///< Projection of the rectified image.
};

/// `ORBextractor.*` keys.
struct OrbConfig final {
  int n_features = 0;
  double scale_factor = 0.0;
  int n_levels = 0;
  int ini_th_fast = 0;
  int min_th_fast = 0;
};

/// Stereo settings of an ORB-SLAM2 `EuRoC.yaml`. `Viewer.*` keys are ignored.
struct Config final {
  CameraConfig camera;
  RectificationConfig left;
  RectificationConfig right;
  double th_depth = 0.0;  ///< `ThDepth`, taken from the file (the original code uses 35).
  OrbConfig orb;
};

/// Loads an OpenCV `%YAML:1.0` settings file with cv::FileStorage.
/// Fails with FileNotOpen, ParseError, MissingKey or InvalidValue; the message names the file and the key.
[[nodiscard]] std::expected<Config, ConfigError> load_config(const std::filesystem::path& path);

}  // namespace orb

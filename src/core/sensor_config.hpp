#pragma once

#include "core/config_error.hpp"

#include <sophus/se3.hpp>

#include <expected>
#include <filesystem>
#include <string>
#include <string_view>
#include <vector>

namespace orb {

/// Contents of an EuRoC (Kalibr style) `camN/sensor.yaml` that the project needs:
/// the body-to-sensor extrinsics for evaluation and the raw intrinsics for rectification.
struct SensorConfig final {
  Sophus::SE3d T_BS;  ///< Pose of the sensor (camera) frame in the IMU body frame: p_body = T_BS * p_sensor.
  double rateHz = 0.0;
  int width = 0;
  int height = 0;
  std::string cameraModel;  ///< "pinhole"
  double fx = 0.0;          ///< `intrinsics` = [fu, fv, cu, cv]
  double fy = 0.0;
  double cx = 0.0;
  double cy = 0.0;
  std::string distortionModel;                 ///< "radial-tangential"
  std::vector<double> distortionCoefficients;  ///< k1, k2, p1, p2
};

/// Parses the text of a sensor.yaml. Kalibr's file has no `%YAML:1.0` directive and uses a `#` comment header, so it is
/// read by a small tolerant parser instead of cv::FileStorage (see sensor_config.cpp).
[[nodiscard]] std::expected<SensorConfig, ConfigError> parse_sensor_config(std::string_view text);

/// Reads and parses a sensor.yaml file.
[[nodiscard]] std::expected<SensorConfig, ConfigError> load_sensor_config(const std::filesystem::path& path);

}  // namespace orb

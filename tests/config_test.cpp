#include "core/config.hpp"

#include "core/sensor_config.hpp"

#include <gtest/gtest.h>

#include <cstddef>
#include <filesystem>
#include <fstream>
#include <string>

namespace {

// OpenCV's YAML reader has its own text-to-double conversion, so compare with a tolerance.
constexpr double kTol = 1e-9;

// Same layout as the original ORB-SLAM2 Examples/Stereo/EuRoC.yaml (OpenCV %YAML:1.0, matrices as !!opencv-matrix).
constexpr const char* kEurocYaml = R"yaml(%YAML:1.0

#--------------------------------------------------------------------------------------------
# Camera Parameters. Adjust them!
#--------------------------------------------------------------------------------------------

# Camera calibration and distortion parameters (OpenCV)
Camera.fx: 435.2046959714599
Camera.fy: 435.2046959714599
Camera.cx: 367.4517211914062
Camera.cy: 252.2008514404297

Camera.k1: 0.0
Camera.k2: 0.0
Camera.p1: 0.0
Camera.p2: 0.0

Camera.width: 752
Camera.height: 480

# Camera frames per second
Camera.fps: 20.0

# stereo baseline times fx
Camera.bf: 47.90639384423901

# Color order of the images (0: BGR, 1: RGB. It is ignored if images are grayscale)
Camera.RGB: 1

# Close/Far threshold. Baseline times.
ThDepth: 35

#--------------------------------------------------------------------------------------------
# Stereo Rectification. Only if you need to pre-rectify the images.
#--------------------------------------------------------------------------------------------
LEFT.height: 480
LEFT.width: 752
LEFT.D: !!opencv-matrix
   rows: 1
   cols: 5
   dt: d
   data: [-0.28340811, 0.07395907, 0.00019359, 1.76187114e-05, 0.0]
LEFT.K: !!opencv-matrix
   rows: 3
   cols: 3
   dt: d
   data: [458.654, 0.0, 367.215, 0.0, 457.296, 248.375, 0.0, 0.0, 1.0]
LEFT.R:  !!opencv-matrix
   rows: 3
   cols: 3
   dt: d
   data: [0.999966347530033, -0.001422739138722922, 0.008079580483432283, 0.001365741834644127, 0.9999741760894847, 0.007055629199258132, -0.008089410156878961, -0.007044357138835809, 0.9999424675829176]
LEFT.P:  !!opencv-matrix
   rows: 3
   cols: 4
   dt: d
   data: [435.2046959714599, 0, 367.4517211914062, 0,  0, 435.2046959714599, 252.2008514404297, 0,  0, 0, 1, 0]

RIGHT.height: 480
RIGHT.width: 752
RIGHT.D: !!opencv-matrix
   rows: 1
   cols: 5
   dt: d
   data: [-0.28368365, 0.07451284, -0.00010473, -3.555907e-05, 0.0]
RIGHT.K: !!opencv-matrix
   rows: 3
   cols: 3
   dt: d
   data: [457.587, 0.0, 379.999, 0.0, 456.134, 255.238, 0.0, 0.0, 1]
RIGHT.R:  !!opencv-matrix
   rows: 3
   cols: 3
   dt: d
   data: [0.9999633526194376, -0.003625811871560086, 0.007755443660172947, 0.003680398547259526, 0.9999684752771629, -0.007035845251224894, -0.007729688520722713, 0.007064130529506649, 0.999945173484644]
RIGHT.P:  !!opencv-matrix
   rows: 3
   cols: 4
   dt: d
   data: [435.2046959714599, 0, 367.4517211914062, -47.90639384423901, 0, 435.2046959714599, 252.2008514404297, 0, 0, 0, 1, 0]

#--------------------------------------------------------------------------------------------
# ORB Parameters
#--------------------------------------------------------------------------------------------
ORBextractor.nFeatures: 1200
ORBextractor.scaleFactor: 1.2
ORBextractor.nLevels: 8
ORBextractor.iniThFAST: 20
ORBextractor.minThFAST: 7

#--------------------------------------------------------------------------------------------
# Viewer Parameters (ignored)
#--------------------------------------------------------------------------------------------
Viewer.KeyFrameSize: 0.05
Viewer.KeyFrameLineWidth: 1
Viewer.ViewpointX: 0
Viewer.ViewpointY: -0.7
Viewer.ViewpointZ: -1.8
Viewer.ViewpointF: 500
)yaml";

// EuRoC mav0/cam0/sensor.yaml as shipped with the dataset (Kalibr style, no %YAML directive, '#' comments).
constexpr const char* kSensorYaml = R"yaml(# General sensor definitions.
sensor_type: camera
comment: VI-Sensor cam0 (MT9M034)

# Sensor extrinsics wrt. the body-frame.
T_BS:
  cols: 4
  rows: 4
  data: [0.0148655429818, -0.999880929698, 0.00414029679422, -0.0216401454975,
         0.999557249008, 0.0149672133247, 0.025715529948, -0.064676986768,
         -0.0257744366974, 0.00375618835797, 0.999660727178, 0.00981073058949,
         0.0, 0.0, 0.0, 1.0]

# Camera specific definitions.
rate_hz: 20
resolution: [752, 480]
camera_model: pinhole
intrinsics: [458.654, 457.296, 367.215, 248.375] #fu, fv, cu, cv
distortion_model: radial-tangential
distortion_coefficients: [-0.28340811, 0.07395907, 0.00019359, 1.76187114e-05]
)yaml";

std::string replace_once(std::string text, const std::string& from, const std::string& to) {
  const auto pos = text.find(from);
  EXPECT_NE(pos, std::string::npos) << "test setup: '" << from << "' not found";
  if (pos != std::string::npos) text.replace(pos, from.size(), to);
  return text;
}

class ConfigTest : public testing::Test {
 protected:
  void SetUp() override {
    dir_ = std::filesystem::temp_directory_path() /
           (std::string("orb_config_test_") + testing::UnitTest::GetInstance()->current_test_info()->name());
    std::filesystem::remove_all(dir_);
    std::filesystem::create_directories(dir_);
  }

  void TearDown() override {
    std::error_code ec;
    std::filesystem::remove_all(dir_, ec);
  }

  std::filesystem::path write(const std::string& name, const std::string& content) const {
    const auto path = dir_ / name;
    std::ofstream out(path, std::ios::binary);
    out << content;
    return path;
  }

  std::filesystem::path dir_;
};

// --- EuRoC.yaml (OpenCV YAML) ------------------------------------------------------------------------------------

TEST_F(ConfigTest, LoadsEurocSettings) {
  const auto cfg = orb::load_config(write("EuRoC.yaml", kEurocYaml));
  ASSERT_TRUE(cfg.has_value()) << cfg.error().message;

  EXPECT_NEAR(cfg->camera.fx, 435.2046959714599, kTol);
  EXPECT_NEAR(cfg->camera.fy, 435.2046959714599, kTol);
  EXPECT_NEAR(cfg->camera.cx, 367.4517211914062, kTol);
  EXPECT_NEAR(cfg->camera.cy, 252.2008514404297, kTol);
  EXPECT_NEAR(cfg->camera.k1, 0.0, kTol);
  EXPECT_NEAR(cfg->camera.k3, 0.0, kTol);  // optional key, absent
  EXPECT_EQ(cfg->camera.width, 752);
  EXPECT_EQ(cfg->camera.height, 480);
  EXPECT_NEAR(cfg->camera.fps, 20.0, kTol);
  EXPECT_NEAR(cfg->camera.bf, 47.90639384423901, kTol);
  EXPECT_TRUE(cfg->camera.rgb);
  EXPECT_NEAR(cfg->camera.baseline(), 0.110, 1e-3);
  EXPECT_NEAR(cfg->th_depth, 35.0, kTol);

  EXPECT_EQ(cfg->orb.n_features, 1200);
  EXPECT_NEAR(cfg->orb.scale_factor, 1.2, kTol);
  EXPECT_EQ(cfg->orb.n_levels, 8);
  EXPECT_EQ(cfg->orb.ini_th_fast, 20);
  EXPECT_EQ(cfg->orb.min_th_fast, 7);

  EXPECT_EQ(cfg->left.width, 752);
  EXPECT_EQ(cfg->left.height, 480);
  ASSERT_EQ(cfg->left.D.size(), 5U);
  EXPECT_NEAR(cfg->left.D[0], -0.28340811, kTol);
  EXPECT_NEAR(cfg->left.D[3], 1.76187114e-05, kTol);
  EXPECT_NEAR(cfg->left.K(0, 0), 458.654, kTol);
  EXPECT_NEAR(cfg->left.K(1, 2), 248.375, kTol);  // row-major order
  EXPECT_NEAR(cfg->left.K(2, 2), 1.0, kTol);
  EXPECT_NEAR(cfg->left.R(0, 1), -0.001422739138722922, kTol);
  EXPECT_NEAR(cfg->left.R(2, 0), -0.008089410156878961, kTol);
  EXPECT_NEAR(cfg->left.P(0, 0), 435.2046959714599, kTol);
  EXPECT_NEAR(cfg->left.P(1, 2), 252.2008514404297, kTol);
  EXPECT_NEAR(cfg->left.P(0, 3), 0.0, kTol);

  EXPECT_EQ(cfg->right.width, 752);
  ASSERT_EQ(cfg->right.D.size(), 5U);
  EXPECT_NEAR(cfg->right.K(0, 2), 379.999, kTol);
  EXPECT_NEAR(cfg->right.P(0, 3), -47.90639384423901, kTol);
  EXPECT_NEAR(cfg->right.P(2, 2), 1.0, kTol);
  EXPECT_NEAR((cfg->right.R.transpose() * cfg->right.R - Eigen::Matrix3d::Identity()).norm(), 0.0, 1e-9);
}

TEST_F(ConfigTest, ReadsThDepthFromFileAndOptionalK3AndFourCoefficients) {
  std::string text = replace_once(kEurocYaml, "ThDepth: 35", "ThDepth: 40.5\nCamera.k3: 0.25");
  text = replace_once(text, "data: [-0.28340811, 0.07395907, 0.00019359, 1.76187114e-05, 0.0]",
                      "data: [-0.28340811, 0.07395907, 0.00019359, 1.76187114e-05]");
  text = replace_once(text, "cols: 5\n   dt: d\n   data: [-0.28340811", "cols: 4\n   dt: d\n   data: [-0.28340811");
  const auto cfg = orb::load_config(write("EuRoC.yaml", text));
  ASSERT_TRUE(cfg.has_value()) << cfg.error().message;
  EXPECT_NEAR(cfg->th_depth, 40.5, kTol);
  EXPECT_NEAR(cfg->camera.k3, 0.25, kTol);
  EXPECT_EQ(cfg->left.D.size(), 4U);
}

TEST_F(ConfigTest, MissingFileIsFileNotOpen) {
  const auto cfg = orb::load_config(dir_ / "does_not_exist.yaml");
  ASSERT_FALSE(cfg.has_value());
  EXPECT_EQ(cfg.error().kind, orb::ConfigErrorKind::FileNotOpen);
  EXPECT_NE(cfg.error().message.find("does_not_exist.yaml"), std::string::npos);
}

TEST_F(ConfigTest, DirectoryIsFileNotOpen) {
  const auto cfg = orb::load_config(dir_);
  ASSERT_FALSE(cfg.has_value());
  EXPECT_EQ(cfg.error().kind, orb::ConfigErrorKind::FileNotOpen);
}

TEST_F(ConfigTest, MissingScalarKeyNamesTheKey) {
  const auto cfg =
      orb::load_config(write("EuRoC.yaml", replace_once(kEurocYaml, "Camera.bf: 47.90639384423901\n", "")));
  ASSERT_FALSE(cfg.has_value());
  EXPECT_EQ(cfg.error().kind, orb::ConfigErrorKind::MissingKey);
  EXPECT_EQ(cfg.error().key, "Camera.bf");
  EXPECT_NE(cfg.error().message.find("Camera.bf"), std::string::npos);
}

TEST_F(ConfigTest, MissingMatrixKeyNamesTheKey) {
  const std::string text = replace_once(kEurocYaml, "RIGHT.P:  !!opencv-matrix", "RIGHT.Q:  !!opencv-matrix");
  const auto cfg = orb::load_config(write("EuRoC.yaml", text));
  ASSERT_FALSE(cfg.has_value());
  EXPECT_EQ(cfg.error().kind, orb::ConfigErrorKind::MissingKey);
  EXPECT_EQ(cfg.error().key, "RIGHT.P");
}

TEST_F(ConfigTest, MissingOrbKeyNamesTheKey) {
  const auto cfg = orb::load_config(write("EuRoC.yaml", replace_once(kEurocYaml, "ORBextractor.minThFAST: 7\n", "")));
  ASSERT_FALSE(cfg.has_value());
  EXPECT_EQ(cfg.error().kind, orb::ConfigErrorKind::MissingKey);
  EXPECT_EQ(cfg.error().key, "ORBextractor.minThFAST");
}

TEST_F(ConfigTest, WrongTypeForNumberIsInvalidValue) {
  const std::string text = replace_once(kEurocYaml, "Camera.fx: 435.2046959714599", "Camera.fx: not_a_number");
  const auto cfg = orb::load_config(write("EuRoC.yaml", text));
  ASSERT_FALSE(cfg.has_value());
  EXPECT_EQ(cfg.error().kind, orb::ConfigErrorKind::InvalidValue);
  EXPECT_EQ(cfg.error().key, "Camera.fx");
}

TEST_F(ConfigTest, RealWhereIntegerExpectedIsInvalidValue) {
  const std::string text = replace_once(kEurocYaml, "Camera.width: 752", "Camera.width: 752.5");
  const auto cfg = orb::load_config(write("EuRoC.yaml", text));
  ASSERT_FALSE(cfg.has_value());
  EXPECT_EQ(cfg.error().kind, orb::ConfigErrorKind::InvalidValue);
  EXPECT_EQ(cfg.error().key, "Camera.width");
}

TEST_F(ConfigTest, ScalarWhereMatrixExpectedIsInvalidValue) {
  const std::string text = replace_once(kEurocYaml, "LEFT.K: !!opencv-matrix", "LEFT.K: 5\nLEFT.Kold: !!opencv-matrix");
  const auto cfg = orb::load_config(write("EuRoC.yaml", text));
  ASSERT_FALSE(cfg.has_value());
  EXPECT_EQ(cfg.error().kind, orb::ConfigErrorKind::InvalidValue);
  EXPECT_EQ(cfg.error().key, "LEFT.K");
}

TEST_F(ConfigTest, WrongMatrixShapeIsInvalidValue) {
  // P declared as 3x3 instead of 3x4 (data length matches the declaration, shape does not match the key).
  const std::string text =
      replace_once(kEurocYaml,
                   "rows: 3\n   cols: 4\n   dt: d\n   data: [435.2046959714599, 0, 367.4517211914062, 0,  0, "
                   "435.2046959714599, 252.2008514404297, 0,  0, 0, 1, 0]",
                   "rows: 3\n   cols: 3\n   dt: d\n   data: [435.2, 0, 367.4, 0, 435.2, 252.2, 0, 0, 1]");
  const auto cfg = orb::load_config(write("EuRoC.yaml", text));
  ASSERT_FALSE(cfg.has_value());
  EXPECT_EQ(cfg.error().kind, orb::ConfigErrorKind::InvalidValue);
  EXPECT_EQ(cfg.error().key, "LEFT.P");
}

TEST_F(ConfigTest, WrongDistortionLengthIsInvalidValue) {
  std::string text = replace_once(kEurocYaml, "data: [-0.28368365, 0.07451284, -0.00010473, -3.555907e-05, 0.0]",
                                  "data: [-0.28368365, 0.07451284, -0.00010473]");
  text = replace_once(text, "rows: 1\n   cols: 5\n   dt: d\n   data: [-0.28368365",
                      "rows: 1\n   cols: 3\n   dt: d\n   data: [-0.28368365");
  const auto cfg = orb::load_config(write("EuRoC.yaml", text));
  ASSERT_FALSE(cfg.has_value());
  EXPECT_EQ(cfg.error().kind, orb::ConfigErrorKind::InvalidValue);
  EXPECT_EQ(cfg.error().key, "RIGHT.D");
}

TEST_F(ConfigTest, MatrixDataCountMismatchIsInvalidValue) {
  const std::string text =
      replace_once(kEurocYaml, "data: [458.654, 0.0, 367.215, 0.0, 457.296, 248.375, 0.0, 0.0, 1.0]",
                   "data: [458.654, 0.0, 367.215]");
  const auto cfg = orb::load_config(write("EuRoC.yaml", text));
  ASSERT_FALSE(cfg.has_value());
  EXPECT_EQ(cfg.error().kind, orb::ConfigErrorKind::InvalidValue);
  EXPECT_EQ(cfg.error().key, "LEFT.K");
}

TEST_F(ConfigTest, OutOfRangeValueIsInvalidValue) {
  const std::string text = replace_once(kEurocYaml, "ORBextractor.scaleFactor: 1.2", "ORBextractor.scaleFactor: 0.9");
  const auto cfg = orb::load_config(write("EuRoC.yaml", text));
  ASSERT_FALSE(cfg.has_value());
  EXPECT_EQ(cfg.error().kind, orb::ConfigErrorKind::InvalidValue);
  EXPECT_EQ(cfg.error().key, "ORBextractor.scaleFactor");
}

TEST_F(ConfigTest, EmptyFileReportsMissingKeyOrParseError) {
  const auto cfg = orb::load_config(write("empty.yaml", "%YAML:1.0\n"));
  ASSERT_FALSE(cfg.has_value());
  EXPECT_TRUE(cfg.error().kind == orb::ConfigErrorKind::MissingKey ||
              cfg.error().kind == orb::ConfigErrorKind::ParseError);
}

// --- sensor.yaml (Kalibr YAML) -----------------------------------------------------------------------------------

TEST_F(ConfigTest, ParsesSensorYaml) {
  const auto sensor = orb::load_sensor_config(write("sensor.yaml", kSensorYaml));
  ASSERT_TRUE(sensor.has_value()) << sensor.error().message;

  EXPECT_DOUBLE_EQ(sensor->rate_hz, 20.0);
  EXPECT_EQ(sensor->width, 752);
  EXPECT_EQ(sensor->height, 480);
  EXPECT_EQ(sensor->camera_model, "pinhole");
  EXPECT_EQ(sensor->distortion_model, "radial-tangential");
  EXPECT_DOUBLE_EQ(sensor->fx, 458.654);
  EXPECT_DOUBLE_EQ(sensor->fy, 457.296);
  EXPECT_DOUBLE_EQ(sensor->cx, 367.215);
  EXPECT_DOUBLE_EQ(sensor->cy, 248.375);
  ASSERT_EQ(sensor->distortion_coefficients.size(), 4U);
  EXPECT_DOUBLE_EQ(sensor->distortion_coefficients[0], -0.28340811);
  EXPECT_DOUBLE_EQ(sensor->distortion_coefficients[3], 1.76187114e-05);
}

TEST_F(ConfigTest, SensorTBSIsRowMajorRigidTransform) {
  const auto sensor = orb::parse_sensor_config(kSensorYaml);
  ASSERT_TRUE(sensor.has_value()) << sensor.error().message;

  const Eigen::Vector3d t = sensor->T_BS.translation();
  EXPECT_NEAR(t.x(), -0.0216401454975, 1e-12);
  EXPECT_NEAR(t.y(), -0.064676986768, 1e-12);
  EXPECT_NEAR(t.z(), 0.00981073058949, 1e-12);

  const Eigen::Matrix3d R = sensor->T_BS.rotationMatrix();
  EXPECT_NEAR((R.transpose() * R - Eigen::Matrix3d::Identity()).norm(), 0.0, 1e-12);
  EXPECT_NEAR(R.determinant(), 1.0, 1e-12);
  // Row-major file data: first row of the file is first row of R, up to the quaternion normalisation (~1e-11).
  EXPECT_NEAR(R(0, 0), 0.0148655429818, 1e-8);
  EXPECT_NEAR(R(0, 1), -0.999880929698, 1e-8);
  EXPECT_NEAR(R(1, 0), 0.999557249008, 1e-8);
  EXPECT_NEAR(R(2, 0), -0.0257744366974, 1e-8);
  EXPECT_NEAR(R(2, 2), 0.999660727178, 1e-8);

  // T_BS maps camera points to the body frame: the camera origin sits at t.
  EXPECT_NEAR((sensor->T_BS * Eigen::Vector3d::Zero() - t).norm(), 0.0, 1e-12);
}

TEST_F(ConfigTest, SensorMissingFileIsFileNotOpen) {
  const auto sensor = orb::load_sensor_config(dir_ / "nope.yaml");
  ASSERT_FALSE(sensor.has_value());
  EXPECT_EQ(sensor.error().kind, orb::ConfigErrorKind::FileNotOpen);
}

TEST_F(ConfigTest, SensorMissingTBS) {
  std::string text = kSensorYaml;
  text = text.substr(0, text.find("T_BS:")) + text.substr(text.find("# Camera specific"));
  const auto sensor = orb::parse_sensor_config(text);
  ASSERT_FALSE(sensor.has_value());
  EXPECT_EQ(sensor.error().kind, orb::ConfigErrorKind::MissingKey);
  EXPECT_EQ(sensor.error().key, "T_BS");
}

TEST_F(ConfigTest, SensorMissingIntrinsics) {
  const auto sensor =
      orb::parse_sensor_config(replace_once(kSensorYaml, "intrinsics: [458.654, 457.296, 367.215, 248.375]", ""));
  ASSERT_FALSE(sensor.has_value());
  EXPECT_EQ(sensor.error().kind, orb::ConfigErrorKind::MissingKey);
  EXPECT_EQ(sensor.error().key, "intrinsics");
}

TEST_F(ConfigTest, SensorTBSWrongLength) {
  const auto sensor =
      orb::parse_sensor_config(replace_once(kSensorYaml, "         0.0, 0.0, 0.0, 1.0]", "         0.0, 0.0, 0.0]"));
  ASSERT_FALSE(sensor.has_value());
  EXPECT_EQ(sensor.error().kind, orb::ConfigErrorKind::InvalidValue);
  EXPECT_EQ(sensor.error().key, "T_BS.data");
}

TEST_F(ConfigTest, SensorTBSNotARotation) {
  const auto sensor = orb::parse_sensor_config(replace_once(kSensorYaml, "0.999660727178", "3.0"));
  ASSERT_FALSE(sensor.has_value());
  EXPECT_EQ(sensor.error().kind, orb::ConfigErrorKind::InvalidValue);
  EXPECT_EQ(sensor.error().key, "T_BS.data");
}

TEST_F(ConfigTest, SensorWrongTypeInIntrinsics) {
  const auto sensor = orb::parse_sensor_config(
      replace_once(kSensorYaml, "[458.654, 457.296, 367.215, 248.375]", "[458.654, abc, 367.215, 248.375]"));
  ASSERT_FALSE(sensor.has_value());
  EXPECT_EQ(sensor.error().kind, orb::ConfigErrorKind::InvalidValue);
  EXPECT_EQ(sensor.error().key, "intrinsics");
}

TEST_F(ConfigTest, SensorToleratesCrlfLineEndings) {
  std::string text = kSensorYaml;
  for (std::size_t pos = text.find('\n'); pos != std::string::npos; pos = text.find('\n', pos + 2)) {
    text.insert(pos, "\r");
  }
  const auto sensor = orb::parse_sensor_config(text);
  ASSERT_TRUE(sensor.has_value()) << sensor.error().message;
  EXPECT_EQ(sensor->width, 752);
  EXPECT_EQ(sensor->camera_model, "pinhole");
}

}  // namespace

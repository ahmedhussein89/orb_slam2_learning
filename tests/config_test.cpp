#include "core/config.hpp"

#include "core/sensor_config.hpp"

#include <gtest/gtest.h>

#include <Eigen/Core>
#include <cmath>
#include <cstddef>
#include <filesystem>
#include <fstream>
#include <iterator>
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

// Frobenius norm of R^T R - I, built from column dot products. A transposed matrix product here makes
// GCC 15 at -O3 report a false -Werror=null-dereference inside Eigen's headers.
double orthogonality_error(const Eigen::Matrix3d& R) {
  double sum_sq = 0.0;
  for (Eigen::Index i = 0; i < 3; ++i) {
    for (Eigen::Index j = 0; j < 3; ++j) {
      const double expected = (i == j) ? 1.0 : 0.0;
      const double diff = R.col(i).dot(R.col(j)) - expected;
      sum_sq += diff * diff;
    }
  }
  return std::sqrt(sum_sq);
}

// Loads `path` and checks the failure kind and offending key. Void, so ASSERT_* is allowed here.
void expect_config_error(const std::filesystem::path& path, orb::ConfigErrorKind kind, const std::string& key) {
  const auto cfg = orb::load_config(path);
  ASSERT_FALSE(cfg.has_value()) << "expected an error for key '" << key << "'";
  EXPECT_EQ(cfg.error().kind, kind) << cfg.error().message;
  EXPECT_EQ(cfg.error().key, key) << cfg.error().message;
}

void expect_sensor_error(const std::string& text, orb::ConfigErrorKind kind, const std::string& key) {
  const auto sensor = orb::parse_sensor_config(text);
  ASSERT_FALSE(sensor.has_value()) << "expected an error for key '" << key << "'";
  EXPECT_EQ(sensor.error().kind, kind) << sensor.error().message;
  EXPECT_EQ(sensor.error().key, key) << sensor.error().message;
}

// The LEFT.K block of kEurocYaml, so tests can swap in a broken body.
constexpr const char* kLeftK =
    "LEFT.K: !!opencv-matrix\n   rows: 3\n   cols: 3\n   dt: d\n"
    "   data: [458.654, 0.0, 367.215, 0.0, 457.296, 248.375, 0.0, 0.0, 1.0]";

std::string euroc_with_left_k_body(const std::string& body) {
  return replace_once(kEurocYaml, kLeftK, "LEFT.K: !!opencv-matrix\n" + body);
}

// kSensorYaml without its T_BS block: everything from the "Camera specific" comment on.
std::string sensor_tail() {
  const std::string text = kSensorYaml;
  return text.substr(text.find("# Camera specific"));
}

// kSensorYaml with the T_BS `data:` value replaced by `data_value` (a flow list or anything else).
std::string sensor_with_tbs(const std::string& data_value) {
  return "T_BS:\n  cols: 4\n  rows: 4\n  data: " + data_value + "\n\n" + sensor_tail();
}

class ConfigTest : public testing::Test {
 protected:
  const std::filesystem::path& dir() const { return dir_; }

  void SetUp() override {
    dir_ = std::filesystem::temp_directory_path() /
           (std::string("orb_config_test_") + testing::UnitTest::GetInstance()->current_test_info()->name());
    std::filesystem::remove_all(dir());
    std::filesystem::create_directories(dir());
  }

  void TearDown() override {
    std::error_code ec;
    std::filesystem::remove_all(dir(), ec);
  }

  std::filesystem::path write(const std::string& name, const std::string& content) const {
    const auto path = dir() / name;
    std::ofstream out(path, std::ios::binary);
    out << content;
    return path;
  }

 private:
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
  EXPECT_NEAR(orthogonality_error(cfg->right.R), 0.0, 1e-9);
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
  const auto cfg = orb::load_config(dir() / "does_not_exist.yaml");
  ASSERT_FALSE(cfg.has_value());
  EXPECT_EQ(cfg.error().kind, orb::ConfigErrorKind::FileNotOpen);
  EXPECT_NE(cfg.error().message.find("does_not_exist.yaml"), std::string::npos);
}

TEST_F(ConfigTest, DirectoryIsFileNotOpen) {
  const auto cfg = orb::load_config(dir());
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
  EXPECT_NEAR(orthogonality_error(R), 0.0, 1e-12);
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
  const auto sensor = orb::load_sensor_config(dir() / "nope.yaml");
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

// =====================================================================================================================
// config.cpp: additional coverage
// =====================================================================================================================

TEST_F(ConfigTest, RgbFlagZeroMeansBgr) {
  const auto cfg = orb::load_config(write("EuRoC.yaml", replace_once(kEurocYaml, "Camera.RGB: 1", "Camera.RGB: 0")));
  ASSERT_TRUE(cfg.has_value()) << cfg.error().message;
  EXPECT_FALSE(cfg->camera.rgb);
}

TEST_F(ConfigTest, ReadsDistortionCoefficients) {
  const std::string text = replace_once(kEurocYaml, "Camera.k1: 0.0\nCamera.k2: 0.0\nCamera.p1: 0.0\nCamera.p2: 0.0",
                                        "Camera.k1: -0.1\nCamera.k2: 0.2\nCamera.p1: 0.003\nCamera.p2: -0.004");
  const auto cfg = orb::load_config(write("EuRoC.yaml", text));
  ASSERT_TRUE(cfg.has_value()) << cfg.error().message;
  EXPECT_NEAR(cfg->camera.k1, -0.1, kTol);
  EXPECT_NEAR(cfg->camera.k2, 0.2, kTol);
  EXPECT_NEAR(cfg->camera.p1, 0.003, kTol);
  EXPECT_NEAR(cfg->camera.p2, -0.004, kTol);
}

TEST_F(ConfigTest, IgnoresViewerAndUnknownKeys) {
  std::string text = replace_once(kEurocYaml, "Viewer.KeyFrameSize: 0.05\n", "");
  text += "Some.UnknownKey: hello\n";
  const auto cfg = orb::load_config(write("EuRoC.yaml", text));
  ASSERT_TRUE(cfg.has_value()) << cfg.error().message;
  EXPECT_EQ(cfg->orb.n_features, 1200);
}

TEST_F(ConfigTest, NonPositiveRequiredValuesAreInvalid) {
  struct Case {
    const char* from;
    const char* to;
    const char* key;
  };
  const Case cases[] = {
      {.from = "Camera.fx: 435.2046959714599", .to = "Camera.fx: 0", .key = "Camera.fx"},
      {.from = "Camera.fy: 435.2046959714599", .to = "Camera.fy: -1.5", .key = "Camera.fy"},
      {.from = "Camera.width: 752", .to = "Camera.width: -752", .key = "Camera.width"},
      {.from = "Camera.height: 480", .to = "Camera.height: 0", .key = "Camera.height"},
      {.from = "Camera.fps: 20.0", .to = "Camera.fps: 0.0", .key = "Camera.fps"},
      {.from = "Camera.bf: 47.90639384423901", .to = "Camera.bf: 0", .key = "Camera.bf"},
      {.from = "ThDepth: 35", .to = "ThDepth: 0", .key = "ThDepth"},
      {.from = "LEFT.width: 752", .to = "LEFT.width: 0", .key = "LEFT.width"},
      {.from = "RIGHT.height: 480", .to = "RIGHT.height: -1", .key = "RIGHT.height"},
      {.from = "ORBextractor.nFeatures: 1200", .to = "ORBextractor.nFeatures: 0", .key = "ORBextractor.nFeatures"},
      {.from = "ORBextractor.scaleFactor: 1.2",
       .to = "ORBextractor.scaleFactor: 1.0",
       .key = "ORBextractor.scaleFactor"},
      {.from = "ORBextractor.nLevels: 8", .to = "ORBextractor.nLevels: 0", .key = "ORBextractor.nLevels"},
      {.from = "ORBextractor.iniThFAST: 20", .to = "ORBextractor.iniThFAST: 0", .key = "ORBextractor.iniThFAST"},
      {.from = "ORBextractor.minThFAST: 7", .to = "ORBextractor.minThFAST: 0", .key = "ORBextractor.minThFAST"},
  };
  for (const auto& c : cases) {
    SCOPED_TRACE(c.key);
    expect_config_error(write("EuRoC.yaml", replace_once(kEurocYaml, c.from, c.to)), orb::ConfigErrorKind::InvalidValue,
                        c.key);
  }
}

TEST_F(ConfigTest, MissingSideKeyNamesTheKey) {
  expect_config_error(write("EuRoC.yaml", replace_once(kEurocYaml, "LEFT.height: 480\n", "")),
                      orb::ConfigErrorKind::MissingKey, "LEFT.height");
}

TEST_F(ConfigTest, OptionalK3WithWrongTypeIsInvalid) {
  const std::string text = replace_once(kEurocYaml, "ThDepth: 35", "ThDepth: 35\nCamera.k3: abc");
  expect_config_error(write("EuRoC.yaml", text), orb::ConfigErrorKind::InvalidValue, "Camera.k3");
}

TEST_F(ConfigTest, ReportsTheFirstProblemOnly) {
  // Camera.fx is read before Camera.bf, so its error wins even though both are broken.
  std::string text = replace_once(kEurocYaml, "Camera.fx: 435.2046959714599", "Camera.fx: abc");
  text = replace_once(text, "Camera.bf: 47.90639384423901\n", "");
  expect_config_error(write("EuRoC.yaml", text), orb::ConfigErrorKind::InvalidValue, "Camera.fx");
}

TEST_F(ConfigTest, ErrorMessageNamesFileAndKey) {
  const auto path = write("my_settings.yaml", replace_once(kEurocYaml, "ThDepth: 35\n", ""));
  const auto cfg = orb::load_config(path);
  ASSERT_FALSE(cfg.has_value());
  EXPECT_NE(cfg.error().message.find("my_settings.yaml"), std::string::npos) << cfg.error().message;
  EXPECT_NE(cfg.error().message.find("ThDepth"), std::string::npos) << cfg.error().message;
}

TEST_F(ConfigTest, MalformedFileFailsAndNamesTheFile) {
  const auto cfg = orb::load_config(write("broken.yaml", "%YAML:1.0\nCamera.fx: [1, 2\n  : : }{\n"));
  ASSERT_FALSE(cfg.has_value());
  EXPECT_NE(cfg.error().kind, orb::ConfigErrorKind::FileNotOpen);
  EXPECT_NE(cfg.error().message.find("broken.yaml"), std::string::npos) << cfg.error().message;
}

TEST_F(ConfigTest, BrokenMatrixBodiesAreInvalidValue) {
  const char* const bodies[] = {
      // rows and cols missing
      "   dt: d\n   data: [1, 0, 0, 0, 1, 0, 0, 0, 1]",
      // data missing
      "   rows: 3\n   cols: 3\n   dt: d",
      // data is a scalar, not a sequence
      "   rows: 3\n   cols: 3\n   dt: d\n   data: 7",
      // rows not an integer
      "   rows: 3.5\n   cols: 3\n   dt: d\n   data: [1, 0, 0, 0, 1, 0, 0, 0, 1]",
      // zero rows
      "   rows: 0\n   cols: 3\n   dt: d\n   data: [1, 0, 0]",
      // negative dimensions whose product matches the data length
      "   rows: -3\n   cols: -3\n   dt: d\n   data: [1, 0, 0, 0, 1, 0, 0, 0, 1]",
      // one entry is not a number
      "   rows: 3\n   cols: 3\n   dt: d\n   data: [1, 0, 0, 0, abc, 0, 0, 0, 1]",
  };
  for (const char* body : bodies) {
    SCOPED_TRACE(body);
    expect_config_error(write("EuRoC.yaml", euroc_with_left_k_body(body)), orb::ConfigErrorKind::InvalidValue,
                        "LEFT.K");
  }
}

TEST_F(ConfigTest, MatrixWithoutOpencvTagIsAccepted) {
  // A plain mapping with rows/cols/data is read the same way as `!!opencv-matrix`.
  const std::string text = replace_once(kEurocYaml, kLeftK,
                                        "LEFT.K:\n   rows: 3\n   cols: 3\n   dt: d\n   data: [458.654, 0.0, 367.215, "
                                        "0.0, 457.296, 248.375, 0.0, 0.0, 1.0]");
  const auto cfg = orb::load_config(write("EuRoC.yaml", text));
  ASSERT_TRUE(cfg.has_value()) << cfg.error().message;
  EXPECT_NEAR(cfg->left.K(1, 1), 457.296, kTol);
}

TEST_F(ConfigTest, DistortionAcceptsColumnVector) {
  const std::string text = replace_once(kEurocYaml, "rows: 1\n   cols: 5\n   dt: d\n   data: [-0.28340811",
                                        "rows: 5\n   cols: 1\n   dt: d\n   data: [-0.28340811");
  const auto cfg = orb::load_config(write("EuRoC.yaml", text));
  ASSERT_TRUE(cfg.has_value()) << cfg.error().message;
  ASSERT_EQ(cfg->left.D.size(), 5U);
  EXPECT_NEAR(cfg->left.D[1], 0.07395907, kTol);
}

TEST_F(ConfigTest, DistortionRejectsNonVectorShapeAndWrongCount) {
  const std::string five =
      "rows: 1\n   cols: 5\n   dt: d\n   data: [-0.28340811, 0.07395907, 0.00019359, 1.76187114e-05, 0.0]";
  // 2x2 holds four values but is not a vector.
  expect_config_error(
      write("EuRoC.yaml",
            replace_once(
                kEurocYaml, five,
                "rows: 2\n   cols: 2\n   dt: d\n   data: [-0.28340811, 0.07395907, 0.00019359, 1.76187114e-05]")),
      orb::ConfigErrorKind::InvalidValue, "LEFT.D");
  // Six coefficients (rational model) are not supported.
  expect_config_error(
      write("EuRoC.yaml",
            replace_once(kEurocYaml, five,
                         "rows: 1\n   cols: 6\n   dt: d\n   data: [-0.28, 0.07, 0.0002, 1.7e-05, 0.0, 0.0]")),
      orb::ConfigErrorKind::InvalidValue, "LEFT.D");
}

// =====================================================================================================================
// sensor_config.cpp: additional coverage
// =====================================================================================================================

TEST(SensorConfig, ParsesTextWithoutTrailingNewline) {
  std::string text = kSensorYaml;
  text.pop_back();
  const auto sensor = orb::parse_sensor_config(text);
  ASSERT_TRUE(sensor.has_value()) << sensor.error().message;
  EXPECT_EQ(sensor->distortion_coefficients.size(), 4U);
}

TEST(SensorConfig, KeyOrderDoesNotMatter) {
  std::string text = kSensorYaml;
  const auto begin = text.find("T_BS:");
  const auto end = text.find("# Camera specific");
  const std::string block = text.substr(begin, end - begin);
  text.erase(begin, end - begin);
  text += block;  // T_BS is now the last block
  const auto sensor = orb::parse_sensor_config(text);
  ASSERT_TRUE(sensor.has_value()) << sensor.error().message;
  EXPECT_NEAR(sensor->T_BS.translation().x(), -0.0216401454975, 1e-12);
  EXPECT_EQ(sensor->width, 752);
}

TEST(SensorConfig, IdentityExtrinsics) {
  const auto sensor = orb::parse_sensor_config(sensor_with_tbs("[1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1]"));
  ASSERT_TRUE(sensor.has_value()) << sensor.error().message;
  EXPECT_NEAR((sensor->T_BS.matrix() - Eigen::Matrix4d::Identity()).norm(), 0.0, 1e-12);
}

TEST(SensorConfig, ExtrinsicsAreRowMajorWithTranslationInLastColumn) {
  // 90 degrees about z, translation (1, 2, 3).
  const auto sensor = orb::parse_sensor_config(sensor_with_tbs("[0, -1, 0, 1,  1, 0, 0, 2,  0, 0, 1, 3,  0, 0, 0, 1]"));
  ASSERT_TRUE(sensor.has_value()) << sensor.error().message;
  EXPECT_NEAR((sensor->T_BS.translation() - Eigen::Vector3d(1.0, 2.0, 3.0)).norm(), 0.0, 1e-12);
  // x axis of the sensor maps to the y axis of the body, then the translation is added.
  EXPECT_NEAR((sensor->T_BS * Eigen::Vector3d(1.0, 0.0, 0.0) - Eigen::Vector3d(1.0, 3.0, 3.0)).norm(), 0.0, 1e-12);
}

TEST(SensorConfig, ExtrinsicsRejectInvalidMatrices) {
  using orb::ConfigErrorKind;
  const char* const bad[] = {
      "[1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0.5, 1]",   // last row is not [0 0 0 1]
      "[-1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1]",    // orthonormal but a reflection (det = -1)
      "[2, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1]",     // not orthonormal
      "[1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, x]",     // non-numeric entry
      "[1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 1]",  // 17 numbers
      "[]",                                                   // empty list
      "5",                                                    // not a list
  };
  for (const char* data : bad) {
    SCOPED_TRACE(data);
    expect_sensor_error(sensor_with_tbs(data), ConfigErrorKind::InvalidValue, "T_BS.data");
  }
}

TEST(SensorConfig, ExtrinsicsDataMustBeInsideTheTBSBlock) {
  // A top-level `data:` after the T_BS block does not count as T_BS.data.
  const std::string text =
      "T_BS:\n  cols: 4\n  rows: 4\ndata: [1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1]\n" + sensor_tail();
  expect_sensor_error(text, orb::ConfigErrorKind::MissingKey, "T_BS.data");
}

TEST(SensorConfig, EmptyInputIsMissingTBS) {
  expect_sensor_error("", orb::ConfigErrorKind::MissingKey, "T_BS");
  expect_sensor_error("  \n\t\n# only a comment\n", orb::ConfigErrorKind::MissingKey, "T_BS");
}

TEST(SensorConfig, MissingKeysAreReportedByName) {
  const char* const keys[] = {"rate_hz: 20\n", "resolution: [752, 480]\n", "camera_model: pinhole\n",
                              "distortion_model: radial-tangential\n",
                              "distortion_coefficients: [-0.28340811, 0.07395907, 0.00019359, 1.76187114e-05]\n"};
  const char* const names[] = {"rate_hz", "resolution", "camera_model", "distortion_model", "distortion_coefficients"};
  for (std::size_t i = 0; i < std::size(keys); ++i) {
    SCOPED_TRACE(names[i]);
    expect_sensor_error(replace_once(kSensorYaml, keys[i], ""), orb::ConfigErrorKind::MissingKey, names[i]);
  }
}

TEST(SensorConfig, RateMustBeAPositiveNumber) {
  expect_sensor_error(replace_once(kSensorYaml, "rate_hz: 20", "rate_hz: 0"), orb::ConfigErrorKind::InvalidValue,
                      "rate_hz");
  expect_sensor_error(replace_once(kSensorYaml, "rate_hz: 20", "rate_hz: -20"), orb::ConfigErrorKind::InvalidValue,
                      "rate_hz");
  expect_sensor_error(replace_once(kSensorYaml, "rate_hz: 20", "rate_hz: fast"), orb::ConfigErrorKind::InvalidValue,
                      "rate_hz");
}

TEST(SensorConfig, TrailingCommentAfterValueIsIgnored) {
  const auto sensor = orb::parse_sensor_config(replace_once(kSensorYaml, "rate_hz: 20", "rate_hz: 12.5   # Hz"));
  ASSERT_TRUE(sensor.has_value()) << sensor.error().message;
  EXPECT_DOUBLE_EQ(sensor->rate_hz, 12.5);
}

TEST(SensorConfig, ResolutionMustBeTwoPositiveIntegers) {
  for (const char* value : {"[752]", "[752, 480, 3]", "[752.5, 480]", "[0, 480]", "[752, -1]", "752x480"}) {
    SCOPED_TRACE(value);
    expect_sensor_error(replace_once(kSensorYaml, "[752, 480]", value), orb::ConfigErrorKind::InvalidValue,
                        "resolution");
  }
}

TEST(SensorConfig, StringValuesMayBeQuotedButNotEmpty) {
  const auto double_quoted =
      orb::parse_sensor_config(replace_once(kSensorYaml, "camera_model: pinhole", "camera_model: \"pinhole\""));
  ASSERT_TRUE(double_quoted.has_value()) << double_quoted.error().message;
  EXPECT_EQ(double_quoted->camera_model, "pinhole");

  const auto single_quoted = orb::parse_sensor_config(
      replace_once(kSensorYaml, "distortion_model: radial-tangential", "distortion_model: 'radial-tangential'"));
  ASSERT_TRUE(single_quoted.has_value()) << single_quoted.error().message;
  EXPECT_EQ(single_quoted->distortion_model, "radial-tangential");

  expect_sensor_error(replace_once(kSensorYaml, "camera_model: pinhole", "camera_model:"),
                      orb::ConfigErrorKind::InvalidValue, "camera_model");
  expect_sensor_error(replace_once(kSensorYaml, "camera_model: pinhole", "camera_model: \"\""),
                      orb::ConfigErrorKind::InvalidValue, "camera_model");
}

TEST(SensorConfig, IntrinsicsValidation) {
  const std::string good = "[458.654, 457.296, 367.215, 248.375]";
  for (const char* value :
       {"[458.654, 457.296, 367.215]", "[458.654, 457.296, 367.215, 248.375, 1.0]", "[0, 457.296, 367.215, 248.375]",
        "[458.654, -1, 367.215, 248.375]", "[458.654, nan, 367.215, 248.375]", "[458.654, inf, 367.215, 248.375]",
        "[458.654,, 367.215, 248.375]", "458.654 457.296 367.215 248.375"}) {
    SCOPED_TRACE(value);
    expect_sensor_error(replace_once(kSensorYaml, good, value), orb::ConfigErrorKind::InvalidValue, "intrinsics");
  }
}

TEST(SensorConfig, ListMayContinueOverSeveralLinesAndHaveATrailingComma) {
  std::string text = replace_once(kSensorYaml, "intrinsics: [458.654, 457.296, 367.215, 248.375]",
                                  "intrinsics: [458.654, 457.296,\n              367.215, 248.375,\n             ]");
  const auto sensor = orb::parse_sensor_config(text);
  ASSERT_TRUE(sensor.has_value()) << sensor.error().message;
  EXPECT_DOUBLE_EQ(sensor->fx, 458.654);
  EXPECT_DOUBLE_EQ(sensor->cy, 248.375);
}

TEST(SensorConfig, DistortionCoefficientCount) {
  const std::string four = "[-0.28340811, 0.07395907, 0.00019359, 1.76187114e-05]";
  expect_sensor_error(replace_once(kSensorYaml, four, "[-0.28, 0.07, 0.0002]"), orb::ConfigErrorKind::InvalidValue,
                      "distortion_coefficients");

  const auto five = orb::parse_sensor_config(replace_once(kSensorYaml, four, "[-0.28, 0.07, 0.0002, 1.7e-05, 0.01]"));
  ASSERT_TRUE(five.has_value()) << five.error().message;
  EXPECT_EQ(five->distortion_coefficients.size(), 5U);

  const auto trailing = orb::parse_sensor_config(replace_once(kSensorYaml, four, "[-0.28, 0.07, 0.0002, 1.7e-05,]"));
  ASSERT_TRUE(trailing.has_value()) << trailing.error().message;
  EXPECT_EQ(trailing->distortion_coefficients.size(), 4U);
}

TEST(SensorConfig, OnlyTopLevelKeysAreRead) {
  // A nested `rate_hz` inside the T_BS block must not shadow the top-level one.
  const auto shadowed =
      orb::parse_sensor_config(replace_once(kSensorYaml, "  rows: 4\n", "  rows: 4\n  rate_hz: 99\n"));
  ASSERT_TRUE(shadowed.has_value()) << shadowed.error().message;
  EXPECT_DOUBLE_EQ(shadowed->rate_hz, 20.0);

  // An indented `rate_hz` is not a top-level key at all.
  expect_sensor_error(replace_once(kSensorYaml, "rate_hz: 20", "  rate_hz: 20"), orb::ConfigErrorKind::MissingKey,
                      "rate_hz");
}

TEST_F(ConfigTest, SensorLoadErrorNamesTheFile) {
  const auto path = write("sensor.yaml", replace_once(kSensorYaml, "rate_hz: 20\n", ""));
  const auto sensor = orb::load_sensor_config(path);
  ASSERT_FALSE(sensor.has_value());
  EXPECT_EQ(sensor.error().kind, orb::ConfigErrorKind::MissingKey);
  EXPECT_NE(sensor.error().message.find("sensor.yaml"), std::string::npos) << sensor.error().message;
  EXPECT_NE(sensor.error().message.find("rate_hz"), std::string::npos) << sensor.error().message;
}

TEST_F(ConfigTest, SensorDirectoryIsFileNotOpen) {
  const auto sensor = orb::load_sensor_config(dir());
  ASSERT_FALSE(sensor.has_value());
  EXPECT_EQ(sensor.error().kind, orb::ConfigErrorKind::FileNotOpen);
}

TEST_F(ConfigTest, SensorFileMatchesParsedText) {
  const auto from_file = orb::load_sensor_config(write("sensor.yaml", kSensorYaml));
  const auto from_text = orb::parse_sensor_config(kSensorYaml);
  ASSERT_TRUE(from_file.has_value()) << from_file.error().message;
  ASSERT_TRUE(from_text.has_value());
  EXPECT_EQ(from_file->distortion_coefficients, from_text->distortion_coefficients);
  EXPECT_NEAR((from_file->T_BS.matrix() - from_text->T_BS.matrix()).norm(), 0.0, 1e-15);
}

}  // namespace

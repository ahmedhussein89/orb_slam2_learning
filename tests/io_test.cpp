#include "io/euroc_loader.hpp"
#include "io/tum_writer.hpp"

#include <gtest/gtest.h>
#include <opencv2/imgcodecs.hpp>
#include <sophus/se3.hpp>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <limits>
#include <numbers>
#include <sstream>
#include <string>
#include <vector>

namespace fs = std::filesystem;

namespace {

constexpr std::int64_t kT0 = 1403636579763555584;
constexpr std::int64_t kT1 = 1403636579813555456;
constexpr std::int64_t kT2 = 1403636579863555584;

/// Creates a fresh temp directory per test and removes it afterwards.
class IoTest : public ::testing::Test {
 protected:
  const fs::path& root() const { return root_; }

  void SetUp() override {
    const auto* info = ::testing::UnitTest::GetInstance()->current_test_info();
    root_ = fs::temp_directory_path() / (std::string("orb_slam2_io_") + info->test_suite_name() + "_" + info->name());
    fs::remove_all(root());
    fs::create_directories(root());
  }
  void TearDown() override {
    std::error_code ec;
    fs::remove_all(root(), ec);
  }

  static void write_text(const fs::path& path, const std::string& content) {
    fs::create_directories(path.parent_path());
    std::ofstream out(path, std::ios::binary);
    ASSERT_TRUE(out.is_open()) << path;
    out << content;
  }

  /// Writes a BGR PNG filled with `value` (so loading it as grayscale is a real conversion).
  static void write_png(const fs::path& path, int value) {
    fs::create_directories(path.parent_path());
    const cv::Mat image(4, 6, CV_8UC3, cv::Scalar(value, value, value));
    ASSERT_TRUE(cv::imwrite(path.string(), image)) << path;
  }

  /// Layout: <root>/seq/mav0/cam{0,1}/{data.csv,data/}. The CSV bodies are given by the caller.
  fs::path make_sequence(const std::string& cam0_csv, const std::string& cam1_csv) const {
    const fs::path seq = root() / "seq";
    write_text(seq / "mav0" / "cam0" / "data.csv", cam0_csv);
    write_text(seq / "mav0" / "cam1" / "data.csv", cam1_csv);
    fs::create_directories(seq / "mav0" / "cam0" / "data");
    fs::create_directories(seq / "mav0" / "cam1" / "data");
    return seq;
  }

  static std::string csv(const std::vector<std::int64_t>& timestamps) {
    std::string text = "#timestamp [ns],filename\n";
    for (const std::int64_t t : timestamps) text += std::to_string(t) + "," + std::to_string(t) + ".png\n";
    return text;
  }

 private:
  fs::path root_;
};

// ---------------------------------------------------------------------------------------------------------------------
// EuRoC loader

TEST_F(IoTest, LoadsAndPairsByTimestamp) {
  const fs::path seq = make_sequence(csv({kT0, kT1, kT2}), csv({kT0, kT1, kT2}));
  auto pairs = orb::load_euroc_pairs(seq);
  ASSERT_TRUE(pairs.has_value()) << pairs.error().message;
  ASSERT_EQ(pairs->size(), 3U);
  EXPECT_EQ((*pairs)[0].timestamp_ns, kT0);
  EXPECT_EQ((*pairs)[2].timestamp_ns, kT2);
  EXPECT_EQ((*pairs)[1].left, seq / "mav0" / "cam0" / "data" / (std::to_string(kT1) + ".png"));
  EXPECT_EQ((*pairs)[1].right, seq / "mav0" / "cam1" / "data" / (std::to_string(kT1) + ".png"));
}

TEST_F(IoTest, SkipsHeaderCommentsBlankLinesAndHandlesCrlfAndSpaces) {
  const std::string cam0 = "#timestamp [ns],filename\r\n# another comment\r\n\r\n  " + std::to_string(kT0) +
                           " , left0.png \r\n" + std::to_string(kT1) + ",left1.png\r\n";
  const std::string cam1 = "#timestamp [ns],filename\n" + std::to_string(kT0) + ",right0.png\n\n" +
                           std::to_string(kT1) + ",right1.png";  // no trailing newline
  auto pairs = orb::load_euroc_pairs(make_sequence(cam0, cam1));
  ASSERT_TRUE(pairs.has_value()) << pairs.error().message;
  ASSERT_EQ(pairs->size(), 2U);
  EXPECT_EQ((*pairs)[0].left.filename(), "left0.png");
  EXPECT_EQ((*pairs)[0].right.filename(), "right0.png");
  EXPECT_EQ((*pairs)[1].timestamp_ns, kT1);
}

TEST_F(IoTest, SortsByTimestamp) {
  auto pairs = orb::load_euroc_pairs(make_sequence(csv({kT2, kT0, kT1}), csv({kT1, kT2, kT0})));
  ASSERT_TRUE(pairs.has_value()) << pairs.error().message;
  ASSERT_EQ(pairs->size(), 3U);
  EXPECT_EQ((*pairs)[0].timestamp_ns, kT0);
  EXPECT_EQ((*pairs)[1].timestamp_ns, kT1);
  EXPECT_EQ((*pairs)[2].timestamp_ns, kT2);
}

TEST_F(IoTest, UnmatchedLeftTimestampIsError) {
  auto pairs = orb::load_euroc_pairs(make_sequence(csv({kT0, kT1, kT2}), csv({kT0, kT2})));
  ASSERT_FALSE(pairs.has_value());
  EXPECT_EQ(pairs.error().code, orb::IoErrc::Unmatched);
  EXPECT_NE(pairs.error().message.find(std::to_string(kT1)), std::string::npos) << pairs.error().message;
}

TEST_F(IoTest, UnmatchedTrailingRightTimestampIsError) {
  auto pairs = orb::load_euroc_pairs(make_sequence(csv({kT0}), csv({kT0, kT1})));
  ASSERT_FALSE(pairs.has_value());
  EXPECT_EQ(pairs.error().code, orb::IoErrc::Unmatched);
  EXPECT_NE(pairs.error().message.find(std::to_string(kT1)), std::string::npos) << pairs.error().message;
}

TEST_F(IoTest, MalformedLineIsErrorWithLocation) {
  const std::string bad = "#timestamp [ns],filename\n" + std::to_string(kT0) + ",a.png\nnot-a-timestamp,b.png\n";
  auto pairs = orb::load_euroc_pairs(make_sequence(bad, csv({kT0})));
  ASSERT_FALSE(pairs.has_value());
  EXPECT_EQ(pairs.error().code, orb::IoErrc::Malformed);
  EXPECT_NE(pairs.error().message.find(":3:"), std::string::npos) << pairs.error().message;
  EXPECT_NE(pairs.error().message.find("cam0"), std::string::npos) << pairs.error().message;
}

TEST_F(IoTest, MalformedVariantsAreErrors) {
  const std::vector<std::string> bad_bodies = {
      "123456\n",                      // no comma
      "123456,\n",                     // empty filename
      "12x456,a.png\n",                // trailing garbage in the timestamp
      "1.5e9,a.png\n",                 // not an integer
      "123456,a.png,extra\n",          // extra column
      "99999999999999999999,a.png\n",  // overflows int64
      ",a.png\n",                      // empty timestamp
  };
  for (const std::string& body : bad_bodies) {
    auto pairs = orb::load_euroc_pairs(make_sequence(body, csv({kT0})));
    ASSERT_FALSE(pairs.has_value()) << body;
    EXPECT_EQ(pairs.error().code, orb::IoErrc::Malformed) << body << " -> " << pairs.error().message;
  }
}

TEST_F(IoTest, DuplicateTimestampIsError) {
  auto pairs = orb::load_euroc_pairs(make_sequence(csv({kT0, kT0}), csv({kT0})));
  ASSERT_FALSE(pairs.has_value());
  EXPECT_EQ(pairs.error().code, orb::IoErrc::Malformed);
}

TEST_F(IoTest, EmptyCsvIsError) {
  auto pairs = orb::load_euroc_pairs(make_sequence("#timestamp [ns],filename\n", "#timestamp [ns],filename\n"));
  ASSERT_FALSE(pairs.has_value());
  EXPECT_EQ(pairs.error().code, orb::IoErrc::Malformed);
}

TEST_F(IoTest, MissingSequenceDirectoryIsError) {
  auto pairs = orb::load_euroc_pairs(root() / "does_not_exist");
  ASSERT_FALSE(pairs.has_value());
  EXPECT_EQ(pairs.error().code, orb::IoErrc::NotFound);
  EXPECT_NE(pairs.error().message.find("does_not_exist"), std::string::npos) << pairs.error().message;
}

TEST_F(IoTest, MissingCsvIsError) {
  const fs::path seq = make_sequence(csv({kT0}), csv({kT0}));
  fs::remove(seq / "mav0" / "cam1" / "data.csv");
  auto pairs = orb::load_euroc_pairs(seq);
  ASSERT_FALSE(pairs.has_value());
  EXPECT_EQ(pairs.error().code, orb::IoErrc::NotFound);
  EXPECT_NE(pairs.error().message.find("cam1"), std::string::npos) << pairs.error().message;
}

TEST_F(IoTest, MissingImageDirectoryIsError) {
  const fs::path seq = make_sequence(csv({kT0}), csv({kT0}));
  fs::remove_all(seq / "mav0" / "cam0" / "data");
  auto pairs = orb::load_euroc_pairs(seq);
  ASSERT_FALSE(pairs.has_value());
  EXPECT_EQ(pairs.error().code, orb::IoErrc::NotFound);
}

TEST_F(IoTest, LoadsStereoImagesAsGrayscale) {
  const fs::path seq = make_sequence(csv({kT0}), csv({kT0}));
  const std::string name = std::to_string(kT0) + ".png";
  write_png(seq / "mav0" / "cam0" / "data" / name, 50);
  write_png(seq / "mav0" / "cam1" / "data" / name, 200);

  auto pairs = orb::load_euroc_pairs(seq);
  ASSERT_TRUE(pairs.has_value()) << pairs.error().message;
  auto images = orb::load_stereo_images(pairs->front());
  ASSERT_TRUE(images.has_value()) << images.error().message;
  EXPECT_EQ(images->left.type(), CV_8UC1);
  EXPECT_EQ(images->right.type(), CV_8UC1);
  EXPECT_EQ(images->left.rows, 4);
  EXPECT_EQ(images->left.cols, 6);
  EXPECT_EQ(images->left.at<std::uint8_t>(0, 0), 50);
  EXPECT_EQ(images->right.at<std::uint8_t>(3, 5), 200);
}

TEST_F(IoTest, MissingImageFileIsError) {
  const fs::path seq = make_sequence(csv({kT0}), csv({kT0}));
  auto pairs = orb::load_euroc_pairs(seq);
  ASSERT_TRUE(pairs.has_value()) << pairs.error().message;
  auto images = orb::load_stereo_images(pairs->front());
  ASSERT_FALSE(images.has_value());
  EXPECT_EQ(images.error().code, orb::IoErrc::NotFound);
}

TEST_F(IoTest, UndecodableImageIsError) {
  const fs::path file = root() / "garbage.png";
  write_text(file, "this is not a png");
  auto image = orb::load_gray_image(file);
  ASSERT_FALSE(image.has_value());
  EXPECT_EQ(image.error().code, orb::IoErrc::ImageRead);
}

TEST_F(IoTest, UnmatchedRightTimestampInTheMiddleIsError) {
  auto pairs = orb::load_euroc_pairs(make_sequence(csv({kT0, kT2}), csv({kT0, kT1, kT2})));
  ASSERT_FALSE(pairs.has_value());
  EXPECT_EQ(pairs.error().code, orb::IoErrc::Unmatched);
  EXPECT_NE(pairs.error().message.find("right"), std::string::npos) << pairs.error().message;
  EXPECT_NE(pairs.error().message.find(std::to_string(kT1)), std::string::npos) << pairs.error().message;
}

TEST_F(IoTest, UnmatchedTrailingLeftTimestampIsError) {
  auto pairs = orb::load_euroc_pairs(make_sequence(csv({kT0, kT1}), csv({kT0})));
  ASSERT_FALSE(pairs.has_value());
  EXPECT_EQ(pairs.error().code, orb::IoErrc::Unmatched);
  EXPECT_NE(pairs.error().message.find("left"), std::string::npos) << pairs.error().message;
  EXPECT_NE(pairs.error().message.find(std::to_string(kT1)), std::string::npos) << pairs.error().message;
}

TEST_F(IoTest, EmptyRightCsvWithImagesOnTheLeftIsUnmatched) {
  auto pairs = orb::load_euroc_pairs(make_sequence(csv({kT0}), "#timestamp [ns],filename\n"));
  ASSERT_FALSE(pairs.has_value());
  EXPECT_EQ(pairs.error().code, orb::IoErrc::Unmatched);
}

TEST_F(IoTest, EmptyLeftCsvIsErrorEvenIfRightHasImages) {
  auto pairs = orb::load_euroc_pairs(make_sequence("#timestamp [ns],filename\n", csv({kT0})));
  ASSERT_FALSE(pairs.has_value());
  EXPECT_EQ(pairs.error().code, orb::IoErrc::Malformed);
}

TEST_F(IoTest, MalformedRightCsvNamesCam1) {
  auto pairs = orb::load_euroc_pairs(make_sequence(csv({kT0}), "garbage\n"));
  ASSERT_FALSE(pairs.has_value());
  EXPECT_EQ(pairs.error().code, orb::IoErrc::Malformed);
  EXPECT_NE(pairs.error().message.find("cam1"), std::string::npos) << pairs.error().message;
}

TEST_F(IoTest, DuplicateTimestampInRightCsvIsError) {
  auto pairs = orb::load_euroc_pairs(make_sequence(csv({kT0}), csv({kT0, kT0})));
  ASSERT_FALSE(pairs.has_value());
  EXPECT_EQ(pairs.error().code, orb::IoErrc::Malformed);
  EXPECT_NE(pairs.error().message.find(std::to_string(kT0)), std::string::npos) << pairs.error().message;
}

TEST_F(IoTest, MissingLeftCsvIsError) {
  const fs::path seq = make_sequence(csv({kT0}), csv({kT0}));
  fs::remove(seq / "mav0" / "cam0" / "data.csv");
  auto pairs = orb::load_euroc_pairs(seq);
  ASSERT_FALSE(pairs.has_value());
  EXPECT_EQ(pairs.error().code, orb::IoErrc::NotFound);
  EXPECT_NE(pairs.error().message.find("cam0"), std::string::npos) << pairs.error().message;
}

TEST_F(IoTest, MissingCameraDirectoryIsError) {
  const fs::path seq = make_sequence(csv({kT0}), csv({kT0}));
  fs::remove_all(seq / "mav0" / "cam1");
  auto pairs = orb::load_euroc_pairs(seq);
  ASSERT_FALSE(pairs.has_value());
  EXPECT_EQ(pairs.error().code, orb::IoErrc::NotFound);
  EXPECT_NE(pairs.error().message.find("cam1"), std::string::npos) << pairs.error().message;
}

TEST_F(IoTest, SequencePathThatIsAFileIsError) {
  const fs::path file = root() / "not_a_dir";
  write_text(file, "x");
  auto pairs = orb::load_euroc_pairs(file);
  ASSERT_FALSE(pairs.has_value());
  EXPECT_EQ(pairs.error().code, orb::IoErrc::NotFound);
}

TEST_F(IoTest, NegativeTimestampIsAccepted) {
  auto pairs = orb::load_euroc_pairs(make_sequence("-5,a.png\n10,b.png\n", "-5,c.png\n10,d.png\n"));
  ASSERT_TRUE(pairs.has_value()) << pairs.error().message;
  ASSERT_EQ(pairs->size(), 2U);
  EXPECT_EQ((*pairs)[0].timestamp_ns, -5);
  EXPECT_EQ((*pairs)[1].timestamp_ns, 10);
}

TEST_F(IoTest, LoadsDifferentFilenamesPerCamera) {
  auto pairs = orb::load_euroc_pairs(make_sequence("1,left.png\n", "1,right.png\n"));
  ASSERT_TRUE(pairs.has_value()) << pairs.error().message;
  ASSERT_EQ(pairs->size(), 1U);
  EXPECT_EQ(pairs->front().left.filename(), "left.png");
  EXPECT_EQ(pairs->front().right.filename(), "right.png");
}

TEST_F(IoTest, DirectoryInsteadOfImageFileIsNotFound) {
  fs::create_directories(root() / "dir.png");
  auto image = orb::load_gray_image(root() / "dir.png");
  ASSERT_FALSE(image.has_value());
  EXPECT_EQ(image.error().code, orb::IoErrc::NotFound);
}

TEST_F(IoTest, MissingRightImageIsErrorWhenLeftExists) {
  const fs::path seq = make_sequence(csv({kT0}), csv({kT0}));
  write_png(seq / "mav0" / "cam0" / "data" / (std::to_string(kT0) + ".png"), 10);
  auto pairs = orb::load_euroc_pairs(seq);
  ASSERT_TRUE(pairs.has_value()) << pairs.error().message;
  auto images = orb::load_stereo_images(pairs->front());
  ASSERT_FALSE(images.has_value());
  EXPECT_EQ(images.error().code, orb::IoErrc::NotFound);
  EXPECT_NE(images.error().message.find("cam1"), std::string::npos) << images.error().message;
}

TEST_F(IoTest, LoadsAlreadyGrayscaleImage) {
  const fs::path file = root() / "gray.png";
  const cv::Mat gray(3, 5, CV_8UC1, cv::Scalar(123));
  ASSERT_TRUE(cv::imwrite(file.string(), gray));
  auto image = orb::load_gray_image(file);
  ASSERT_TRUE(image.has_value()) << image.error().message;
  EXPECT_EQ(image->type(), CV_8UC1);
  EXPECT_EQ(image->at<std::uint8_t>(2, 4), 123);
}

// ---------------------------------------------------------------------------------------------------------------------
// TUM writer

TEST(TumWriter, TimestampNanosecondsToSecondsKeepsAllDigits) {
  EXPECT_EQ(orb::format_timestamp_seconds(kT0), "1403636579.763555584");
  EXPECT_EQ(orb::format_timestamp_seconds(0), "0.000000000");
  EXPECT_EQ(orb::format_timestamp_seconds(5), "0.000000005");
  EXPECT_EQ(orb::format_timestamp_seconds(1'000'000'000), "1.000000000");
  EXPECT_EQ(orb::format_timestamp_seconds(-1'500'000'000), "-1.500000000");
}

TEST(TumWriter, IdentityLineFormat) {
  EXPECT_EQ(orb::format_tum_line(kT0, Sophus::SE3d()),
            "1403636579.763555584 0.000000000 0.000000000 0.000000000 0.000000000 0.000000000 0.000000000 "
            "1.000000000");
}

TEST_F(IoTest, TumFileRoundTrip) {
  const std::vector<orb::TimedPose> trajectory = {
      {.timestamp_ns = kT0, .pose = Sophus::SE3d()},
      {.timestamp_ns = kT1,
       .pose = Sophus::SE3d(Sophus::SO3d::exp(Eigen::Vector3d(0.1, -0.2, 0.3)), Eigen::Vector3d(1.5, -2.25, 3.125))},
      {.timestamp_ns = kT2,
       .pose = Sophus::SE3d(Sophus::SO3d::exp(Eigen::Vector3d(-1.0, 0.5, 2.0)), Eigen::Vector3d(-10.0, 0.001, 42.0))},
  };
  const fs::path path = root() / "traj.tum";
  auto written = orb::write_tum_trajectory(path, trajectory);
  ASSERT_TRUE(written.has_value()) << written.error().message;

  std::ifstream in(path);
  ASSERT_TRUE(in.is_open());
  std::string line;
  for (const orb::TimedPose& expected : trajectory) {
    ASSERT_TRUE(static_cast<bool>(std::getline(in, line)));
    std::istringstream fields(line);
    std::string timestamp;
    double v[7] = {};
    fields >> timestamp;
    for (double& x : v) fields >> x;
    ASSERT_FALSE(fields.fail()) << line;
    EXPECT_EQ(timestamp, orb::format_timestamp_seconds(expected.timestamp_ns));

    const Eigen::Vector3d t(v[0], v[1], v[2]);
    const Eigen::Quaterniond q(v[6], v[3], v[4], v[5]);  // ctor order is w, x, y, z; file order is x y z w
    EXPECT_LT((t - expected.pose.translation()).norm(), 1e-8) << line;
    EXPECT_NEAR(q.norm(), 1.0, 1e-8) << line;
    const Sophus::SE3d parsed(q.normalized(), t);
    EXPECT_LT((parsed.inverse() * expected.pose).log().norm(), 1e-8) << line;
  }
  EXPECT_FALSE(std::getline(in, line)) << "unexpected extra line: " << line;
}

TEST_F(IoTest, TumEmptyTrajectoryWritesEmptyFile) {
  const fs::path path = root() / "empty.tum";
  auto written = orb::write_tum_trajectory(path, std::vector<orb::TimedPose>{});
  ASSERT_TRUE(written.has_value()) << written.error().message;
  EXPECT_TRUE(fs::exists(path));
  EXPECT_EQ(fs::file_size(path), 0U);
}

TEST_F(IoTest, TumWriteToMissingDirectoryIsError) {
  auto written = orb::write_tum_trajectory(root() / "no_such_dir" / "traj.tum", std::vector<orb::TimedPose>{});
  ASSERT_FALSE(written.has_value());
  EXPECT_EQ(written.error().code, orb::IoErrc::OpenFailed);
}

TEST(TumWriter, TimestampExtremes) {
  EXPECT_EQ(orb::format_timestamp_seconds(1), "0.000000001");
  EXPECT_EQ(orb::format_timestamp_seconds(999'999'999), "0.999999999");
  EXPECT_EQ(orb::format_timestamp_seconds(-5), "-0.000000005");
  EXPECT_EQ(orb::format_timestamp_seconds(std::numeric_limits<std::int64_t>::max()), "9223372036.854775807");
  EXPECT_EQ(orb::format_timestamp_seconds(std::numeric_limits<std::int64_t>::min()), "-9223372036.854775808");
}

TEST(TumWriter, LineFormatTranslationAndQuaternionOrder) {
  // 180 degrees about x: quaternion (x, y, z, w) = (1, 0, 0, 0). Checks the file order is x y z w.
  const Sophus::SE3d pose(Sophus::SO3d::exp(Eigen::Vector3d(std::numbers::pi, 0.0, 0.0)),
                          Eigen::Vector3d(1.0, -2.5, 3.25));
  const std::string line = orb::format_tum_line(kT1, pose);
  EXPECT_EQ(line.rfind("1403636579.813555456 1.000000000 -2.500000000 3.250000000 ", 0), 0U) << line;

  std::istringstream fields(line);
  std::string timestamp;
  double v[7] = {};
  fields >> timestamp;
  for (double& x : v) fields >> x;
  ASSERT_FALSE(fields.fail()) << line;
  EXPECT_NEAR(std::abs(v[3]), 1.0, 1e-9) << line;
  EXPECT_NEAR(v[4], 0.0, 1e-9) << line;
  EXPECT_NEAR(v[5], 0.0, 1e-9) << line;
  EXPECT_NEAR(v[6], 0.0, 1e-9) << line;
}

TEST(TumWriter, LineHasEightSpaceSeparatedFieldsAndNoNewline) {
  const std::string line = orb::format_tum_line(
      kT0, Sophus::SE3d(Sophus::SO3d::exp(Eigen::Vector3d(0.3, 0.2, 0.1)), Eigen::Vector3d(1.0, 2.0, 3.0)));
  EXPECT_EQ(line.find('\n'), std::string::npos);
  EXPECT_EQ(std::count(line.begin(), line.end(), ' '), 7);
  EXPECT_NE(line.back(), ' ');
}

TEST_F(IoTest, TumOverwritesExistingFile) {
  const fs::path path = root() / "traj.tum";
  write_text(path, "old content that is much longer than the new content will be\nsecond old line\n");
  const std::vector<orb::TimedPose> trajectory = {{.timestamp_ns = kT0, .pose = Sophus::SE3d()}};
  auto written = orb::write_tum_trajectory(path, trajectory);
  ASSERT_TRUE(written.has_value()) << written.error().message;

  std::ifstream in(path);
  std::stringstream content;
  content << in.rdbuf();
  EXPECT_EQ(content.str(), orb::format_tum_line(kT0, Sophus::SE3d()) + "\n");
}

TEST_F(IoTest, TumKeepsGivenOrderAndOneLinePerPose) {
  // Deliberately not sorted: the writer must not reorder.
  const std::vector<orb::TimedPose> trajectory = {{.timestamp_ns = kT2, .pose = Sophus::SE3d()},
                                                  {.timestamp_ns = kT0, .pose = Sophus::SE3d()},
                                                  {.timestamp_ns = kT1, .pose = Sophus::SE3d()}};
  const fs::path path = root() / "order.tum";
  auto written = orb::write_tum_trajectory(path, trajectory);
  ASSERT_TRUE(written.has_value()) << written.error().message;

  std::ifstream in(path);
  std::vector<std::string> lines;
  for (std::string line; std::getline(in, line);) lines.push_back(line);
  ASSERT_EQ(lines.size(), 3U);
  EXPECT_EQ(lines[0], orb::format_tum_line(kT2, Sophus::SE3d()));
  EXPECT_EQ(lines[1], orb::format_tum_line(kT0, Sophus::SE3d()));
  EXPECT_EQ(lines[2], orb::format_tum_line(kT1, Sophus::SE3d()));
}

TEST_F(IoTest, TumWriteToDirectoryPathIsError) {
  auto written = orb::write_tum_trajectory(root(), std::vector<orb::TimedPose>{});
  ASSERT_FALSE(written.has_value());
  EXPECT_EQ(written.error().code, orb::IoErrc::OpenFailed);
}

}  // namespace

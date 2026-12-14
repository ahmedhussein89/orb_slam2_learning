#include "io/depth_overlay.hpp"

#include <gtest/gtest.h>
#include <opencv2/core.hpp>
#include <opencv2/imgcodecs.hpp>

#include <filesystem>
#include <vector>

namespace {

namespace fs = std::filesystem;

class DepthOverlay : public ::testing::Test {
 protected:
  void SetUp() override {
    const auto* info = ::testing::UnitTest::GetInstance()->current_test_info();
    dirPath = fs::temp_directory_path() / (std::string("orb_slam2_overlay_") + info->name());
    fs::remove_all(dirPath);
    fs::create_directories(dirPath);
  }
  void TearDown() override { fs::remove_all(dirPath); }

  [[nodiscard]] const fs::path& dir() const { return dirPath; }

 private:
  fs::path dirPath;
};

std::vector<cv::KeyPoint> keypoints() {
  std::vector<cv::KeyPoint> kps(3);
  kps[0].pt = {20.0F, 20.0F};
  kps[1].pt = {60.0F, 30.0F};
  kps[2].pt = {40.0F, 50.0F};
  return kps;
}

}  // namespace

TEST_F(DepthOverlay, RenderDrawsNearRedFarBlueAndNoMatchGrey) {
  const cv::Mat gray(80, 100, CV_8UC1, cv::Scalar(100));
  const std::vector<float> depth = {0.5F, 100.0F, -1.0F};
  const cv::Mat overlay = orb::renderDepthOverlay(gray, keypoints(), depth);

  ASSERT_EQ(overlay.type(), CV_8UC3);
  ASSERT_EQ(overlay.size(), gray.size());
  const auto& near = overlay.at<cv::Vec3b>(20, 20);
  const auto& far = overlay.at<cv::Vec3b>(30, 60);
  EXPECT_GT(near[2], near[0]) << "near points are red";
  EXPECT_GT(far[0], far[2]) << "far points are blue";
  EXPECT_EQ(overlay.at<cv::Vec3b>(70, 90), cv::Vec3b(100, 100, 100)) << "background stays grey";
}

TEST_F(DepthOverlay, WritesNonEmptyPng) {
  const cv::Mat gray(80, 100, CV_8UC1, cv::Scalar(100));
  const std::vector<float> depth = {1.0F, 5.0F, -1.0F};
  const fs::path file = dir() / "overlay.png";

  const auto written = orb::writeDepthOverlay(file, gray, keypoints(), depth);
  ASSERT_TRUE(written.has_value()) << written.error().message;
  ASSERT_TRUE(fs::exists(file));
  EXPECT_GT(fs::file_size(file), 0U);

  const cv::Mat loaded = cv::imread(file.string(), cv::IMREAD_COLOR);
  ASSERT_FALSE(loaded.empty());
  EXPECT_EQ(loaded.size(), gray.size());
}

TEST_F(DepthOverlay, MismatchedSizesAreAnError) {
  const cv::Mat gray(80, 100, CV_8UC1, cv::Scalar(100));
  const std::vector<float> depth = {1.0F};
  const auto written = orb::writeDepthOverlay(dir() / "x.png", gray, keypoints(), depth);
  ASSERT_FALSE(written.has_value());
  EXPECT_EQ(written.error().code, orb::IoErrc::Invalid);
}

TEST_F(DepthOverlay, UnwritablePathIsAnError) {
  const cv::Mat gray(80, 100, CV_8UC1, cv::Scalar(100));
  const std::vector<float> depth = {1.0F, 2.0F, 3.0F};
  const auto written = orb::writeDepthOverlay(dir() / "no_such_dir" / "x.png", gray, keypoints(), depth);
  ASSERT_FALSE(written.has_value());
  EXPECT_EQ(written.error().code, orb::IoErrc::OpenFailed);
}

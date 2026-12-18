#include "io/session_file.hpp"

#include "io/tum_writer.hpp"

#include <gtest/gtest.h>
#include <sophus/se3.hpp>

#include <cstdint>
#include <filesystem>
#include <fstream>
#include <sstream>
#include <string>
#include <vector>

namespace fs = std::filesystem;

namespace {

std::vector<orb::SessionRecord> sampleRecords() {
  std::vector<orb::SessionRecord> records;
  for (int i = 0; i < 5; ++i) {
    orb::SessionRecord rec;
    rec.timestampNs = 1403636579763555584 + i * 50'000'000LL;
    rec.state = i == 0 ? orb::SessionState::notInitialized : (i == 3 ? orb::SessionState::lost : orb::SessionState::ok);
    rec.tWc =
        Sophus::SE3d(Sophus::SO3d::exp(Eigen::Vector3d(0.1 * i, -0.02 * i, 0.3)), Eigen::Vector3d(i, 0.1 * i, 1.0 / 3));
    rec.numKeypoints = 1000 + i;
    rec.numStereoMatches = 800 + i;
    rec.numMatches = 200 + i;
    rec.numInliers = 150 + i;
    rec.keyFrameInserted = i % 2 == 0;
    rec.buildMs = 12.3456789 + i;
    rec.trackMs = 4.5 / 7 + i;
    records.push_back(rec);
  }
  return records;
}

std::string slurp(const fs::path& path) {
  std::ifstream in(path);
  std::ostringstream text;
  text << in.rdbuf();
  return text.str();
}

class SessionFileTest : public ::testing::Test {
 protected:
  void SetUp() override {
    dir = fs::temp_directory_path() / "orb_session_test";
    fs::create_directories(dir);
  }
  void TearDown() override { fs::remove_all(dir); }
  fs::path dir;
};

}  // namespace

TEST_F(SessionFileTest, RoundTripKeepsEveryField) {
  const auto records = sampleRecords();
  ASSERT_TRUE(orb::writeSession(dir / "s.txt", records));
  const auto back = orb::readSession(dir / "s.txt");
  ASSERT_TRUE(back);
  ASSERT_EQ(back->size(), records.size());
  for (std::size_t i = 0; i < records.size(); ++i) {
    EXPECT_EQ((*back)[i].timestampNs, records[i].timestampNs);
    EXPECT_EQ((*back)[i].state, records[i].state);
    EXPECT_EQ((*back)[i].numKeypoints, records[i].numKeypoints);
    EXPECT_EQ((*back)[i].numStereoMatches, records[i].numStereoMatches);
    EXPECT_EQ((*back)[i].numMatches, records[i].numMatches);
    EXPECT_EQ((*back)[i].numInliers, records[i].numInliers);
    EXPECT_EQ((*back)[i].keyFrameInserted, records[i].keyFrameInserted);
    EXPECT_DOUBLE_EQ((*back)[i].buildMs, records[i].buildMs);
    EXPECT_DOUBLE_EQ((*back)[i].trackMs, records[i].trackMs);
    EXPECT_LT(((*back)[i].tWc.inverse() * records[i].tWc).log().norm(), 1e-12);
  }
}

TEST_F(SessionFileTest, ReplayTrajectoryGivesIdenticalTumOutput) {
  const auto records = sampleRecords();
  // What the live run writes: the poses of the ok frames.
  std::vector<orb::TimedPose> live;
  for (const auto& rec : records) {
    if (rec.state == orb::SessionState::ok) {
      live.push_back({.timestamp_ns = rec.timestampNs, .pose = rec.tWc});
    }
  }
  ASSERT_TRUE(orb::write_tum_trajectory(dir / "live.txt", live));
  ASSERT_TRUE(orb::writeSession(dir / "s.txt", records));
  const auto back = orb::readSession(dir / "s.txt");
  ASSERT_TRUE(back);
  ASSERT_TRUE(orb::write_tum_trajectory(dir / "replay.txt", orb::sessionTrajectory(*back)));
  EXPECT_FALSE(slurp(dir / "live.txt").empty());
  EXPECT_EQ(slurp(dir / "live.txt"), slurp(dir / "replay.txt"));
}

TEST_F(SessionFileTest, MissingFileIsNotFound) {
  const auto back = orb::readSession(dir / "none.txt");
  ASSERT_FALSE(back);
  EXPECT_EQ(back.error().code, orb::IoErrc::NotFound);
}

TEST_F(SessionFileTest, MalformedFilesAreErrors) {
  const std::vector<std::string> bad = {
      "wrong header\n",
      "orb_slam2_session 2\n1 1 2 3\n",                          // too few fields
      "orb_slam2_session 2\n1 9 1 1 1 1 0 1 1 0 0 0 0 0 0 1\n",  // bad state
      "orb_slam2_session 2\nx 1 1 1 1 1 0 1 1 0 0 0 0 0 0 1\n",  // not a number
      "orb_slam2_session 2\n1 1 1 1 1 1 0 1 1 0 0 0 0 0 0 0\n",  // zero quaternion
  };
  for (const auto& text : bad) {
    std::ofstream(dir / "bad.txt") << text;
    const auto back = orb::readSession(dir / "bad.txt");
    ASSERT_FALSE(back) << text;
    EXPECT_EQ(back.error().code, orb::IoErrc::Malformed) << text;
  }
}

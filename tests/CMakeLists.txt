include(GoogleTest)

add_executable(orb_slam2_tests
  config_test.cpp
  depth_overlay_test.cpp
  fast_grid_test.cpp
  frame_test.cpp
  image_pyramid_test.cpp
  orientation_test.cpp
  quadtree_test.cpp
  rbrief_test.cpp
  core_test.cpp
  io_test.cpp
  orb_extractor_test.cpp
  smoke_test.cpp
  stereo_camera_test.cpp
  stereo_matching_test.cpp
  stereo_rectifier_test.cpp
)
target_link_libraries(orb_slam2_tests PRIVATE
  orb_slam2::core
  orb_slam2::features
  orb_slam2::io
  orb_slam2::map
  orb_slam2::warnings
  GTest::gtest_main
  Eigen3::Eigen
  Sophus::Sophus
  Ceres::ceres
)

# PRE_TEST: discover test names when ctest runs, not at build time (the exe may not be runnable mid-build).
gtest_discover_tests(orb_slam2_tests DISCOVERY_MODE PRE_TEST)

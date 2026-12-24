include(GoogleTest)

add_executable(orb_slam2_tests
  bow_matching_test.cpp
  bow_test.cpp
  config_test.cpp
  culling_test.cpp
  depth_overlay_test.cpp
  essential_graph_test.cpp
  euroc_groundtruth_test.cpp
  fast_grid_test.cpp
  frame_test.cpp
  fusion_test.cpp
  global_ba_test.cpp
  image_pyramid_test.cpp
  keyframe_database_test.cpp
  local_ba_adapter_test.cpp
  local_ba_integration_test.cpp
  local_ba_test.cpp
  local_mapper_test.cpp
  local_mapping_test.cpp
  loop_closing_test.cpp
  loop_consistency_test.cpp
  orientation_test.cpp
  playback_gate_test.cpp
  pose_optimizer_test.cpp
  projection_matching_test.cpp
  quadtree_test.cpp
  rbrief_test.cpp
  relative_pose_test.cpp
  sim3_solver_test.cpp
  slot_map_test.cpp
  core_test.cpp
  io_test.cpp
  replay_source_test.cpp
  session_file_test.cpp
  map_file_test.cpp
  map_snapshot_test.cpp
  map_test.cpp
  orb_extractor_test.cpp
  smoke_test.cpp
  snapshot_buffer_test.cpp
  stereo_camera_test.cpp
  stereo_matching_test.cpp
  stereo_rectifier_test.cpp
  thread_handoff_test.cpp
  tracker_test.cpp
  triangulation_test.cpp
)
target_link_libraries(orb_slam2_tests PRIVATE
  orb_slam2::bow
  orb_slam2::core
  orb_slam2::features
  orb_slam2::io
  orb_slam2::loop
  orb_slam2::map
  orb_slam2::map_io
  orb_slam2::mapping
  orb_slam2::optim
  orb_slam2::tracking
  orb_slam2::warnings
  GTest::gtest_main
  Eigen3::Eigen
  Sophus::Sophus
  Ceres::ceres
)

# PRE_TEST: discover test names when ctest runs, not at build time (the exe may not be runnable mid-build).
# Clang coverage: ORB_COVERAGE_TEST_ENV (cmake/Coverage.cmake) tells where each test process writes its profile.
set(orbTestProperties "")
if(ORB_COVERAGE_TEST_ENV)
  set(orbTestProperties PROPERTIES ENVIRONMENT "${ORB_COVERAGE_TEST_ENV}")
endif()
gtest_discover_tests(orb_slam2_tests DISCOVERY_MODE PRE_TEST ${orbTestProperties})

# glviz tests exist only when the viewer is on (ORB_BUILD_VIEWER). Window tests need a display: they skip without one,
# unless GLVIZ_REQUIRE_DISPLAY is set (CI). They include glbinding and GLFW headers, so link those directly.
# glviz_texture_test: pure conversion and stride checks. glviz_image_widget_test: fit math and a one-frame smoke test.
if(TARGET glviz::glviz)
  find_package(glfw3 CONFIG REQUIRED)
  find_package(glbinding CONFIG REQUIRED)
  target_sources(orb_slam2_tests PRIVATE glviz_window_test.cpp glviz_texture_test.cpp glviz_image_widget_test.cpp
                  glviz_scene_view_test.cpp)
  target_link_libraries(orb_slam2_tests PRIVATE glviz::glviz glbinding::glbinding glfw)
  target_compile_definitions(orb_slam2_tests PRIVATE GLFW_INCLUDE_NONE)  # glbinding declares the GL API
endif()
if(TARGET orb_slam2::viewer)
  target_sources(orb_slam2_tests PRIVATE viewer_overlay_test.cpp viewer_camera_test.cpp viewer_map_lines_test.cpp viewer_trajectory_test.cpp viewer_stats_history_test.cpp viewer_frame_test.cpp)
  target_sources(orb_slam2_tests PRIVATE viewer_event_log_test.cpp)
  target_link_libraries(orb_slam2_tests PRIVATE orb_slam2::viewer)
endif()

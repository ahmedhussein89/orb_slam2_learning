# orb_slam2_tracking: visual odometry front end (VO map, motion model, tracker state machine). Builds the plain arrays
# for the features and optim kernels from the frame and the map; no algorithm of its own beyond the glue.
add_library(orb_slam2_tracking STATIC
  tracker.cpp
  vo_map.cpp
)
add_library(orb_slam2::tracking ALIAS orb_slam2_tracking)
target_include_directories(orb_slam2_tracking PUBLIC ${PROJECT_SOURCE_DIR}/src)
target_link_libraries(orb_slam2_tracking
  PUBLIC orb_slam2::core orb_slam2::features orb_slam2::map orb_slam2::optim Eigen3::Eigen Sophus::Sophus
  PRIVATE spdlog::spdlog orb_slam2::warnings
)

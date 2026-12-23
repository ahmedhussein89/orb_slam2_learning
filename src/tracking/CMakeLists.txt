# orb_slam2_tracking: tracking front end (motion model, local map tracking, keyframe decision, tracker state machine).
# Builds the plain arrays for the features and optim kernels from the frame and the map (read -> compute -> apply).
add_library(orb_slam2_tracking STATIC
  tracker.cpp
)
add_library(orb_slam2::tracking ALIAS orb_slam2_tracking)
target_include_directories(orb_slam2_tracking PUBLIC ${PROJECT_SOURCE_DIR}/src)
target_link_libraries(orb_slam2_tracking
  PUBLIC orb_slam2::core orb_slam2::features orb_slam2::loop orb_slam2::bow orb_slam2::map orb_slam2::mapping orb_slam2::optim Eigen3::Eigen Sophus::Sophus
  PRIVATE opencv_calib3d spdlog::spdlog orb_slam2::warnings
)

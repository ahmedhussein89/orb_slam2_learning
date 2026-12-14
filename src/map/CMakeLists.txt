# orb_slam2_map: Frame (and later KeyFrame, MapPoint, Map). Uses features (keypoints, descriptors, stereo matching)
# and core (camera model); poses are Sophus.
add_library(orb_slam2_map STATIC
  frame.cpp
)
add_library(orb_slam2::map ALIAS orb_slam2_map)
target_include_directories(orb_slam2_map PUBLIC ${PROJECT_SOURCE_DIR}/src)
target_link_libraries(orb_slam2_map
  PUBLIC orb_slam2::core orb_slam2::features opencv_core Eigen3::Eigen Sophus::Sophus
  PRIVATE orb_slam2::warnings
)

# orb_slam2_map: Frame, KeyFrame, MapPoint and the Map (slot-map arenas, docs/architecture.md section 4). Uses features
# (keypoints, descriptors, stereo matching), bow (the L1 score of the keyframe database) and core (camera model, SlotMap); poses are Sophus.
add_library(orb_slam2_map STATIC
  frame.cpp
  keyframe.cpp
  keyframe_database.cpp
  map.cpp
  map_point.cpp
  map_snapshot.cpp
)
add_library(orb_slam2::map ALIAS orb_slam2_map)
target_include_directories(orb_slam2_map PUBLIC ${PROJECT_SOURCE_DIR}/src)
target_link_libraries(orb_slam2_map
  PUBLIC orb_slam2::core orb_slam2::features orb_slam2::bow opencv_core Eigen3::Eigen Sophus::Sophus
  PRIVATE orb_slam2::warnings
)

# orb_slam2_io: EuRoC loader, ground truth and ATE, stereo rectifier, TUM trajectory writer, depth overlay debug dump.
# core (calibration structs), OpenCV (image decoding, remap) and Sophus (poses).
add_library(orb_slam2_io STATIC
  depth_overlay.cpp
  euroc_groundtruth.cpp
  euroc_loader.cpp
  session_file.cpp
  stereo_rectifier.cpp
  tum_writer.cpp
)
add_library(orb_slam2::io ALIAS orb_slam2_io)
target_include_directories(orb_slam2_io PUBLIC ${PROJECT_SOURCE_DIR}/src)
target_link_libraries(orb_slam2_io
  PUBLIC orb_slam2::core opencv_core Eigen3::Eigen Sophus::Sophus
  PRIVATE opencv_calib3d opencv_imgcodecs opencv_imgproc orb_slam2::warnings
)

# orb_slam2_map_io: map save/load. Its own target because it needs map; orb_slam2::io (which the viewer links) must not.
add_library(orb_slam2_map_io STATIC
  map_file.cpp
)
add_library(orb_slam2::map_io ALIAS orb_slam2_map_io)
target_include_directories(orb_slam2_map_io PUBLIC ${PROJECT_SOURCE_DIR}/src)
target_link_libraries(orb_slam2_map_io
  PUBLIC orb_slam2::map
  PRIVATE orb_slam2::warnings
)

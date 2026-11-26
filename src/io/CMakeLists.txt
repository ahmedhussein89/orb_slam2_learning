# orb_slam2_io: EuRoC loader and TUM trajectory writer. Depends on OpenCV (image decoding) and Sophus (poses) only.
add_library(orb_slam2_io STATIC
  euroc_loader.cpp
  tum_writer.cpp
)
add_library(orb_slam2::io ALIAS orb_slam2_io)
target_include_directories(orb_slam2_io PUBLIC ${PROJECT_SOURCE_DIR}/src)
target_link_libraries(orb_slam2_io
  PUBLIC opencv_core Eigen3::Eigen Sophus::Sophus
  PRIVATE opencv_imgcodecs orb_slam2::warnings
)

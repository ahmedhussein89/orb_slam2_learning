# orb_slam2_features: ORB feature extraction kernels (pyramid, grid FAST, quadtree, orientation, rBRIEF, extractor).
# Depends on core (StereoCamera) and OpenCV; the public headers expose cv::Mat and cv::KeyPoint (both in opencv_core).
add_library(orb_slam2_features STATIC
  bow_matching.cpp
  brief_pattern.cpp
  fast_grid.cpp
  image_pyramid.cpp
  keypoint_grid.cpp
  orb_extractor.cpp
  orientation.cpp
  projection_matching.cpp
  quadtree.cpp
  rbrief.cpp
  stereo_matching.cpp
)
add_library(orb_slam2::features ALIAS orb_slam2_features)
target_include_directories(orb_slam2_features PUBLIC ${PROJECT_SOURCE_DIR}/src)
target_link_libraries(orb_slam2_features
  PUBLIC orb_slam2::core opencv_core
  PRIVATE opencv_features2d opencv_imgproc orb_slam2::warnings
)

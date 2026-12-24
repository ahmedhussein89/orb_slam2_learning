# orb_slam2_core: version, settings loaders (EuRoC.yaml, sensor.yaml). Depends on Eigen and Sophus in public headers;
# OpenCV (cv::FileStorage) is an implementation detail.
add_library(orb_slam2_core STATIC
  config.cpp
  sensor_config.cpp
  stereo_camera.cpp
  version.cpp
)
add_library(orb_slam2::core ALIAS orb_slam2_core)
target_include_directories(orb_slam2_core PUBLIC ${PROJECT_SOURCE_DIR}/src)
target_compile_definitions(orb_slam2_core PRIVATE ORB_SLAM2_VERSION="${PROJECT_VERSION}")
target_link_libraries(orb_slam2_core
  PUBLIC Eigen3::Eigen Sophus::Sophus
  PRIVATE opencv_core orb_slam2::warnings
)
# profiling.hpp: the Tracy zones exist only with ORB_ENABLE_PROFILING. PUBLIC, so every module that uses core gets them.
if(ORB_ENABLE_PROFILING)
  target_link_libraries(orb_slam2_core PUBLIC Tracy::TracyClient)
  target_compile_definitions(orb_slam2_core PUBLIC ORB_ENABLE_PROFILING)
endif()

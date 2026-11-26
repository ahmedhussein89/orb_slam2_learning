# Library modules (roadmap section 5). Add one subdirectory per module as the phases land.
# Headers are included relative to this directory: #include "core/version.hpp"

add_library(orb_slam2_core STATIC core/version.cpp core/config.cpp core/sensor_config.cpp)
add_library(orb_slam2::core ALIAS orb_slam2_core)
target_include_directories(orb_slam2_core PUBLIC ${CMAKE_CURRENT_SOURCE_DIR})
target_compile_definitions(orb_slam2_core PRIVATE ORB_SLAM2_VERSION="${PROJECT_VERSION}")
target_link_libraries(orb_slam2_core PUBLIC Eigen3::Eigen Sophus::Sophus PRIVATE opencv_core orb_slam2::warnings)

add_subdirectory(io)

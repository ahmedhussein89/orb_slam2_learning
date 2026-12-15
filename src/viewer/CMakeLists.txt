# orb_slam2_viewer: the --show window (glviz). Depends on glviz only: images come in as glviz::ImageView, so there is
# no OpenCV, map or tracking dependency. Added by src/CMakeLists.txt only when glviz::glviz exists.
add_library(orb_slam2_viewer STATIC
  viewer.cpp
  overlay.cpp
  orbit_camera.cpp
  map_lines.cpp
)
add_library(orb_slam2::viewer ALIAS orb_slam2_viewer)
target_include_directories(orb_slam2_viewer PUBLIC ${PROJECT_SOURCE_DIR}/src)
target_link_libraries(orb_slam2_viewer
  PUBLIC glviz::glviz
  PRIVATE spdlog::spdlog orb_slam2::warnings
)

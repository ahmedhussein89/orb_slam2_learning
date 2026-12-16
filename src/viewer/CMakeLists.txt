# orb_slam2_viewer: the --show window (glviz). Depends on glviz and orb_slam2::io (ground truth and ATE for the trajectory
# panel). Images come in as glviz::ImageView; there is no map or tracking dependency. Added by src/CMakeLists.txt only when glviz::glviz exists.
add_library(orb_slam2_viewer STATIC
  viewer.cpp
  overlay.cpp
  orbit_camera.cpp
  map_lines.cpp
  trajectory.cpp
  status_bar.cpp
  panels.cpp
  legend.cpp
)
add_library(orb_slam2::viewer ALIAS orb_slam2_viewer)
target_include_directories(orb_slam2_viewer PUBLIC ${PROJECT_SOURCE_DIR}/src)
target_link_libraries(orb_slam2_viewer
  PUBLIC glviz::glviz orb_slam2::io
  PRIVATE spdlog::spdlog orb_slam2::warnings
)

# stereo_euroc: main executable. Loads a EuRoC sequence, rectifies stereo pairs, runs SLAM.
add_executable(stereo_euroc
  main.cpp
  options.cpp
  pipeline.cpp
  replay.cpp
  show_session.cpp
)

target_link_libraries(stereo_euroc PRIVATE
  orb_slam2::bow
  orb_slam2::core
  orb_slam2::features
  orb_slam2::io
  orb_slam2::map
  orb_slam2::map_io
  orb_slam2::tracking
  opencv_core
  opencv_imgproc
  opencv_calib3d
  opencv_imgcodecs
  spdlog::spdlog
  CLI11::CLI11
  orb_slam2::warnings
)

# --show needs the glviz viewer (ORB_BUILD_VIEWER=ON, vcpkg feature "viewer").
if(TARGET glviz::glviz)
  target_link_libraries(stereo_euroc PRIVATE orb_slam2::viewer)
  target_compile_definitions(stereo_euroc PRIVATE ORB_HAVE_VIEWER=1)
endif()

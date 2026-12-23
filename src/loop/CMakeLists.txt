# orb_slam2_loop: loop closing. The kernels (Sim3Solver, the 3-keyframe consistency check) are pure functions over plain
# structs; the matching, the map adapters and `LoopClosing` (read -> compute -> apply over the map) sit on top of map,
# mapping and optim (docs/architecture.md).
add_library(orb_slam2_loop STATIC
  loop_adapters.cpp
  loop_closing.cpp
  loop_matching.cpp
  sim3_solver.cpp
)
add_library(orb_slam2::loop ALIAS orb_slam2_loop)
target_include_directories(orb_slam2_loop PUBLIC ${PROJECT_SOURCE_DIR}/src)
target_link_libraries(orb_slam2_loop
  PUBLIC orb_slam2::core orb_slam2::features orb_slam2::bow orb_slam2::map orb_slam2::mapping orb_slam2::optim
         Eigen3::Eigen Sophus::Sophus
  PRIVATE spdlog::spdlog orb_slam2::warnings
)

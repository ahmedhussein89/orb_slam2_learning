# orb_slam2_optim: hand-written optimizers as pure functions over plain structs (motion-only BA, local and global BA,
# essential graph with Ceres). Must NOT depend on map: kernels take plain arrays (docs/architecture.md).
add_library(orb_slam2_optim STATIC
  essential_graph.cpp
  global_ba.cpp
  local_ba.cpp
  pose_optimizer.cpp
  relative_pose.cpp
)
add_library(orb_slam2::optim ALIAS orb_slam2_optim)
target_include_directories(orb_slam2_optim PUBLIC ${PROJECT_SOURCE_DIR}/src)
target_link_libraries(orb_slam2_optim
  PUBLIC Eigen3::Eigen Sophus::Sophus
  PRIVATE Ceres::ceres orb_slam2::warnings
)

# orb_slam2_optim: hand-written optimizers as pure functions over plain structs (motion-only BA, local BA with Ceres;
# essential graph and global BA later). Must NOT depend on map: kernels take plain arrays (docs/architecture.md).
add_library(orb_slam2_optim STATIC
  local_ba.cpp
  pose_optimizer.cpp
)
add_library(orb_slam2::optim ALIAS orb_slam2_optim)
target_include_directories(orb_slam2_optim PUBLIC ${PROJECT_SOURCE_DIR}/src)
target_link_libraries(orb_slam2_optim
  PUBLIC Eigen3::Eigen Sophus::Sophus
  PRIVATE Ceres::ceres orb_slam2::warnings
)

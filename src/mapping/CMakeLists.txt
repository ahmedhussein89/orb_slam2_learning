# orb_slam2_mapping: local mapping (keyframe processing, culling, triangulation, fusion, local BA glue) as read ->
# compute -> apply steps over the map (docs/architecture.md section 4). `processKeyFrame` runs them in order.
add_library(orb_slam2_mapping STATIC
  fusion.cpp
  local_mapper.cpp
  local_ba_adapter.cpp
  local_mapping.cpp
  triangulation.cpp
  culling.cpp
)
add_library(orb_slam2::mapping ALIAS orb_slam2_mapping)
target_include_directories(orb_slam2_mapping PUBLIC ${PROJECT_SOURCE_DIR}/src)
target_link_libraries(orb_slam2_mapping
  PUBLIC orb_slam2::core orb_slam2::map orb_slam2::optim Eigen3::Eigen Sophus::Sophus
  PRIVATE orb_slam2::warnings
)

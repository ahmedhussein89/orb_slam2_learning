add_executable(orb_slam2_benchmarks
  bow_benchmark.cpp
  extractor_benchmark.cpp
  local_ba_benchmark.cpp
  matcher_benchmark.cpp
  pose_optimizer_benchmark.cpp
  smoke_benchmark.cpp
)
target_include_directories(orb_slam2_benchmarks PRIVATE ${PROJECT_SOURCE_DIR}/tests)  # shared synthetic test images
target_link_libraries(orb_slam2_benchmarks PRIVATE
  orb_slam2::bow
  orb_slam2::core
  orb_slam2::features
  orb_slam2::optim
  orb_slam2::warnings
  benchmark::benchmark
  benchmark::benchmark_main
  Eigen3::Eigen
  Sophus::Sophus
)

# One very short run under ctest, so a broken benchmark build or crash is caught in CI.
add_test(NAME benchmarks_smoke COMMAND orb_slam2_benchmarks --benchmark_min_time=0.01s)

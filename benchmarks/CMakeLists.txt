add_executable(orb_slam2_benchmarks
  smoke_benchmark.cpp
)
target_link_libraries(orb_slam2_benchmarks PRIVATE
  orb_slam2::core
  orb_slam2::warnings
  benchmark::benchmark
  benchmark::benchmark_main
  Eigen3::Eigen
  Sophus::Sophus
)

# One very short run under ctest, so a broken benchmark build or crash is caught in CI.
add_test(NAME benchmarks_smoke COMMAND orb_slam2_benchmarks --benchmark_min_time=0.01s)

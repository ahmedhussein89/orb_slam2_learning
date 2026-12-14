# Code coverage for every target. Set ORB_ENABLE_COVERAGE=ON (presets gcc-coverage, clang-coverage).
#
#   GCC:   --coverage (compile and link), plus -O0 -g. Writes .gcno at compile time and .gcda when a test runs.
#   Clang: -fprofile-instr-generate -fcoverage-mapping (compile), -fprofile-instr-generate (link), plus -O0 -g.
#          The .profraw files go to <build dir>/coverage/ (LLVM_PROFILE_FILE, set as an environment property of every
#          discovered gtest in tests/CMakeLists.txt through ORB_COVERAGE_TEST_ENV, so ctest does not depend on the
#          test preset).
#
# MSVC and clang-cl are not supported: configure fails. Only the GCC and Clang drivers on Linux are wired.
# Include it before any target and before any fetched dependency, like Sanitizers.cmake. Installed packages
# (vcpkg) are built outside this project, so they do not get the flags.
# tools/coverage.sh <gcc|clang> runs configure, build, ctest and the report.

option(ORB_ENABLE_COVERAGE "Instrument the project for code coverage (GCC --coverage or Clang source-based)" OFF)

if(NOT ORB_ENABLE_COVERAGE)
  return()
endif()

if(MSVC)  # cl and clang-cl
  message(FATAL_ERROR "ORB_ENABLE_COVERAGE: MSVC and clang-cl are not supported; use the gcc-coverage or clang-coverage preset")
elseif(CMAKE_CXX_COMPILER_ID STREQUAL "GNU")
  set(covCompileFlags --coverage -O0 -g)
  set(covLinkFlags --coverage)
elseif(CMAKE_CXX_COMPILER_ID STREQUAL "Clang")
  set(covCompileFlags -fprofile-instr-generate -fcoverage-mapping -O0 -g)
  set(covLinkFlags -fprofile-instr-generate)
  # %p = process id, %m = binary signature: one file per test process, no clashes under `ctest -j`.
  set(ORB_COVERAGE_TEST_ENV "LLVM_PROFILE_FILE=${CMAKE_BINARY_DIR}/coverage/%p-%m.profraw")
else()
  message(FATAL_ERROR "ORB_ENABLE_COVERAGE: unsupported compiler '${CMAKE_CXX_COMPILER_ID}' (use GCC or Clang on Linux)")
endif()

add_compile_options(${covCompileFlags})
add_link_options(${covLinkFlags})

message(STATUS "Code coverage: ${CMAKE_CXX_COMPILER_ID}")

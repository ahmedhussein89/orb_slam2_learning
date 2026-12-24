# ${CMAKE_SOURCE_DIR}/CMakeLists.txt
cmake_minimum_required(VERSION 3.20)
project(orb_slam2
  VERSION 0.1.0
  DESCRIPTION "Reimplementation of orb_slam2"
  # C is enabled only so that imported targets with C_COMPILER_ID generator expressions
  # (GKlib, pulled in by Ceres) see MSVC and do not add "m.lib" to the link line.
  LANGUAGES C CXX
)

list(PREPEND CMAKE_MODULE_PATH "${CMAKE_CURRENT_SOURCE_DIR}/cmake")

# C++23 with no compiler extensions (roadmap section 2).
set(CMAKE_CXX_STANDARD 23)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

include(Sanitizers)        # ORB_SANITIZE: before any target and dependency, so they are instrumented too
include(Coverage)          # ORB_ENABLE_COVERAGE: same placement as Sanitizers
include(CompilerWarnings)  # orb_slam2::warnings: link PRIVATE to your targets
include(CopyCompileCommands)  # copies build/<preset>/compile_commands.json to the source root (ORB_COPY_COMPILE_COMMANDS)

# Each option needs the vcpkg manifest feature of the same name (VCPKG_MANIFEST_FEATURES; the presets set both).
option(ORB_BUILD_TESTS "Build the gtest unit tests (vcpkg feature: tests)" OFF)
option(ORB_BUILD_BENCHMARKS "Build the Google Benchmark micro-benchmarks (vcpkg feature: benchmarks)" OFF)
option(ORB_ENABLE_PROFILING "Compile the Tracy zones of core/profiling.hpp (vcpkg feature: profiling)" OFF)
option(ORB_BUILD_VIEWER "Use glviz (overlay port ports/glviz) for stereo_euroc --show (vcpkg feature: viewer)" OFF)
# Dev only: build thirdparty/glviz in-tree (add_subdirectory) instead of the vcpkg overlay port, so glviz edits are
# picked up without refreshing GLVIZ_REF. Needs glfw3 and glbinding from vcpkg (feature 'viewer' still required).
option(ORB_GLVIZ_FROM_SOURCE "With ORB_BUILD_VIEWER: add_subdirectory(thirdparty/glviz), no GLVIZ_REF check" OFF)

if(ORB_BUILD_VIEWER AND NOT "viewer" IN_LIST VCPKG_MANIFEST_FEATURES)
  message(FATAL_ERROR "ORB_BUILD_VIEWER=ON needs the vcpkg feature 'viewer': add it to VCPKG_MANIFEST_FEATURES "
                      "(now: '${VCPKG_MANIFEST_FEATURES}'), e.g. via a *-viewer preset in CMakeUserPresets.json, "
                      "or set ORB_BUILD_VIEWER=OFF.")
endif()

if(ORB_ENABLE_PROFILING)
  find_package(Tracy CONFIG REQUIRED)  # needs the vcpkg feature 'profiling'
endif()
find_package(OpenCV CONFIG REQUIRED COMPONENTS core imgproc features2d calib3d imgcodecs)
find_package(Eigen3 CONFIG REQUIRED)
find_package(Sophus CONFIG REQUIRED)
find_package(Ceres CONFIG REQUIRED)
# vcpkg's GKlib (pulled in by Ceres -> metis) links the C math library "m" unless the C compiler ID is MSVC.
# clang-cl reports Clang, so on Windows there is no m.lib to link: drop it.
if(WIN32 AND TARGET GKlib::GKlib)
  set_property(TARGET GKlib::GKlib PROPERTY INTERFACE_LINK_LIBRARIES "")
endif()
find_package(spdlog CONFIG REQUIRED)
find_package(CLI11 CONFIG REQUIRED)
# glviz (thirdparty/glviz submodule) is built by vcpkg through the overlay port ports/glviz.
if(ORB_BUILD_VIEWER AND ORB_GLVIZ_FROM_SOURCE)
  add_subdirectory(thirdparty/glviz EXCLUDE_FROM_ALL)  # defines the alias glviz::glviz
elseif(ORB_BUILD_VIEWER)
  include(GlvizPortCheck)  # GLVIZ_REF must match the submodule HEAD; port/glviz metadata must agree
  find_package(glviz CONFIG REQUIRED)
endif()

enable_testing()

add_subdirectory(src)

if(ORB_BUILD_TESTS)
  find_package(GTest CONFIG REQUIRED)
  add_subdirectory(tests)
endif()

if(ORB_BUILD_BENCHMARKS)
  find_package(benchmark CONFIG REQUIRED)
  add_subdirectory(benchmarks)
endif()

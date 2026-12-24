# orb_slam2

A from-scratch C++23 re-implementation of ORB-SLAM2 (stereo only, EuRoC MAV). The plan is in [docs/ROADMAP.md](docs/ROADMAP.md).

## Build

Requirements: CMake 4.0+, Ninja, a C++23 compiler (MSVC, clang-cl, GCC 14+ or Clang 18+), and [vcpkg](https://github.com/microsoft/vcpkg) with the `VCPKG_ROOT` environment variable set. vcpkg runs in manifest mode, so dependencies are installed during the first configure. The first run builds OpenCV and Ceres and takes a long time. Later runs use vcpkg's binary cache.

```
cmake --preset msvc-debug        # configure
cmake --build --preset msvc-debug
ctest --preset msvc-debug
```

On Windows run these from an **x64 Native Tools / Developer PowerShell for VS** prompt, so `cl` and `clang-cl` are on `PATH`.

| Preset | Platform | Purpose |
|---|---|---|
| `msvc-debug`, `msvc-release` | Windows | MSVC `cl` |
| `clang-cl-debug`, `clang-cl-release` | Windows | clang-cl |
| `gcc-debug`, `gcc-release` | Linux | `g++-14` |
| `clang-debug`, `clang-release` | Linux | `clang++-18` |
| `msvc-asan` | Windows | AddressSanitizer (MSVC supports only ASan) |
| `linux-asan` | Linux | AddressSanitizer + UBSan |
| `linux-tsan` | Linux | ThreadSanitizer |
| `gcc-coverage`, `clang-coverage` | Linux | Code coverage (see below) |

All presets turn on warnings-as-errors, tests and benchmarks. Put local overrides in `CMakeUserPresets.json` (git-ignored).

Optional vcpkg features: `viewer`, `profiling` (pass them with `-DVCPKG_MANIFEST_FEATURES=tests;benchmarks;viewer`). Each also needs its CMake option: `-DORB_BUILD_VIEWER=ON`, `-DORB_ENABLE_PROFILING=ON` (Tracy zones, `src/core/profiling.hpp`).

Code coverage (Linux): `tools/coverage.sh gcc` or `tools/coverage.sh clang` configures, builds and runs the tests with the coverage preset, then writes the report to `build/<preset>/coverage/`. GCC needs `gcovr`; Clang needs `llvm-profdata` and `llvm-cov`.

## Layout

```
cmake/        warning, sanitizer and coverage modules
src/          library modules (core, features, bow, map, optim, ...)
tests/        gtest unit tests (includes the Eigen + Sophus + Ceres smoke test)
benchmarks/   Google Benchmark micro-benchmarks
docs/         roadmap
```

## clang-tidy

The checks are in `.clang-tidy` (not run in CI yet, no warnings-as-errors). Configure a preset first so `build/<preset>/compile_commands.json` exists, then from the project root:

```
clang-tidy -p build/msvc-debug src/core/version.cpp
run-clang-tidy -p build/msvc-debug
```

## License

Planned: GPLv3, because this is a close re-implementation of the GPLv3 ORB-SLAM2 (see the roadmap).

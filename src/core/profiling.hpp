/// @file
/// Tracy profiling zones (CMake option `ORB_ENABLE_PROFILING`, vcpkg feature `profiling`). Without the option the
/// macros expand to nothing and no Tracy header is included. Connect with the Tracy profiler (the version of the vcpkg
/// port).
#pragma once

#ifdef ORB_ENABLE_PROFILING
#include <tracy/Tracy.hpp>
// NOLINTBEGIN(cppcoreguidelines-macro-usage): the Tracy zone macros must declare a scope variable.
/// Times the rest of the enclosing scope as `name` (a string literal). At most one per scope.
#define ORB_ZONE(name) ZoneScopedN(name)
/// Marks the end of one processed stereo frame.
#define ORB_FRAME_MARK FrameMark
// NOLINTEND(cppcoreguidelines-macro-usage)
#else
// NOLINTBEGIN(cppcoreguidelines-macro-usage)
#define ORB_ZONE(name) static_cast<void>(0)
#define ORB_FRAME_MARK static_cast<void>(0)
// NOLINTEND(cppcoreguidelines-macro-usage)
#endif

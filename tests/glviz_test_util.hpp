// Shared by the glviz tests. Window tests need a display: without one they skip, unless GLVIZ_REQUIRE_DISPLAY is set
// (CI does): then a Window that cannot be created is a failure, so a broken display cannot hide as "skipped".
#pragma once

#include <gtest/gtest.h>

#include <cstdlib>

namespace glviztest {

inline bool displayRequired() {
  const char* value = std::getenv("GLVIZ_REQUIRE_DISPLAY");
  return value != nullptr && value[0] != '\0' && value[0] != '0';
}

}  // namespace glviztest

// `result` is the std::expected returned by glviz::Window::create(). Use it in the test body (it returns).
#define GLVIZ_REQUIRE_WINDOW(result)                                                         \
  do {                                                                                       \
    if (!(result)) {                                                                         \
      if (glviztest::displayRequired()) {                                                    \
        FAIL() << "no display (GLVIZ_REQUIRE_DISPLAY is set): " << (result).error().message; \
      }                                                                                      \
      GTEST_SKIP() << "no display: " << (result).error().message;                            \
    }                                                                                        \
  } while (false)

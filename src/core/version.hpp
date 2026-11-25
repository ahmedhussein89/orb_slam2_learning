#pragma once

#include <string_view>

namespace orb {

/// Project version, taken from project(... VERSION ...) in the top-level CMakeLists.txt.
[[nodiscard]] std::string_view version() noexcept;

}  // namespace orb

# Copies compile_commands.json from the build directory to the source root, so editors
# (clangd, VS Code C/C++, CLion) find it whichever preset you built with.
#
# - Runs on every build, and only copies when the content changed (cmake -E copy_if_different).
# - Uses only cmake -E, so the same file works on Windows and Linux.
# - Needs CMAKE_EXPORT_COMPILE_COMMANDS=ON (the presets set it). Turn the copy off with
#   -DORB_COPY_COMPILE_COMMANDS=OFF.
#
# Include it from the root CMakeLists.txt after project(). The destination is ignored by git (.gitignore).

option(ORB_COPY_COMPILE_COMMANDS "Copy compile_commands.json to the source root on build" ON)

if(NOT ORB_COPY_COMPILE_COMMANDS)
  return()
endif()

if(NOT CMAKE_EXPORT_COMPILE_COMMANDS)
  message(STATUS "ORB_COPY_COMPILE_COMMANDS: CMAKE_EXPORT_COMPILE_COMMANDS is OFF, nothing to copy")
  return()
endif()

set(_orb_cc_src "${CMAKE_BINARY_DIR}/compile_commands.json")
set(_orb_cc_dst "${CMAKE_SOURCE_DIR}/compile_commands.json")

add_custom_command(
  OUTPUT "${_orb_cc_dst}"
  COMMAND "${CMAKE_COMMAND}" -E copy_if_different "${_orb_cc_src}" "${_orb_cc_dst}"
  DEPENDS "${_orb_cc_src}"
  COMMENT "Copying compile_commands.json to ${CMAKE_SOURCE_DIR}"
  VERBATIM
)

add_custom_target(orb_copy_compile_commands ALL DEPENDS "${_orb_cc_dst}")

unset(_orb_cc_src)
unset(_orb_cc_dst)

# Sanitizers for every target. Set ORB_SANITIZE to one of:
#   address | undefined | address,undefined | thread      (empty = off)
#
# Include it before any target and before any fetched dependency, so they are instrumented too.
# thread cannot be combined with address. MSVC supports only address (cl; clang-cl not wired yet).
# MemorySanitizer is left out: it needs a libc++ built with it.
# Use the presets (asan, tsan) rather than setting this by hand where a preset exists.

set(ORB_SANITIZE "" CACHE STRING "Sanitizers: address, undefined, address,undefined or thread (empty = off)")
set_property(CACHE ORB_SANITIZE PROPERTY STRINGS "" "address" "undefined" "address,undefined" "thread")

if(NOT ORB_SANITIZE)
  return()
endif()

string(REPLACE "," ";" _orb_san_list "${ORB_SANITIZE}")
foreach(_orb_san IN LISTS _orb_san_list)
  if(NOT _orb_san MATCHES "^(address|undefined|thread)$")
    message(FATAL_ERROR "ORB_SANITIZE: unknown sanitizer '${_orb_san}' (use address, undefined or thread)")
  endif()
endforeach()
if("thread" IN_LIST _orb_san_list AND "address" IN_LIST _orb_san_list)
  message(FATAL_ERROR "ORB_SANITIZE: thread cannot be combined with address")
endif()

if(MSVC)  # cl and clang-cl
  if(NOT ORB_SANITIZE STREQUAL "address")
    message(FATAL_ERROR "ORB_SANITIZE=${ORB_SANITIZE}: MSVC and clang-cl only support address")
  endif()
  if(CMAKE_CXX_COMPILER_ID MATCHES "Clang")
    # Not wired yet: clang-cl links with lld-link, which /fsanitize=address does not reach. The ASan runtime
    # (clang_rt.asan_dynamic-x86_64 + its DLL) must be linked and copied next to each exe. Use cl for ASan.
    message(FATAL_ERROR "ORB_SANITIZE=address is not supported with clang-cl yet; configure with cl for ASan")
  endif()
  add_compile_options(/fsanitize=address /Zi)
  add_link_options(/INCREMENTAL:NO)
  # The vcpkg libraries are not built with ASan. Their STL container annotations differ from ours, which the
  # linker rejects (LNK2038 annotate_string/vector/optional), so turn the annotations off everywhere.
  add_compile_definitions(_DISABLE_STRING_ANNOTATION _DISABLE_VECTOR_ANNOTATION _DISABLE_OPTIONAL_ANNOTATION)
  # MSVC ASan rejects /RTC*; the Debug default adds it.
  string(REGEX REPLACE "/RTC[1csu]+" "" CMAKE_CXX_FLAGS_DEBUG "${CMAKE_CXX_FLAGS_DEBUG}")
else()
  if("undefined" IN_LIST _orb_san_list)
    # Also catch float division by zero, which -fsanitize=undefined does not include.
    list(APPEND _orb_san_list float-divide-by-zero)
    if(CMAKE_CXX_COMPILER_ID MATCHES "Clang")
      list(APPEND _orb_san_list local-bounds)
    endif()
  endif()
  list(JOIN _orb_san_list "," _orb_san_arg)
  # no-recover: the first report fails the test instead of scrolling past.
  # GCC thread builds use -O0: GCC at -O1 raises false -Wnull-dereference inside Eigen/Ceres templates (not our code;
  # seen with GCC 15 locally, CI uses GCC 14). Clang does not need it.
  set(_orb_san_opt -O1)
  if(ORB_SANITIZE STREQUAL "thread" AND CMAKE_CXX_COMPILER_ID STREQUAL "GNU")
    set(_orb_san_opt -O0)
  endif()
  add_compile_options(-fsanitize=${_orb_san_arg} -fno-sanitize-recover=all -fno-omit-frame-pointer ${_orb_san_opt} -g)
  add_link_options(-fsanitize=${_orb_san_arg})
  # libstdc++ bounds checks (operator[], front(), ...); libc++ and other standard libraries ignore it.
  add_compile_definitions(_GLIBCXX_ASSERTIONS)
endif()

message(STATUS "Sanitizers: ${ORB_SANITIZE}")

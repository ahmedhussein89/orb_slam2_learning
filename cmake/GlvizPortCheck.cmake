# Configure-time checks for the glviz overlay port (ORB_BUILD_VIEWER=ON, not ORB_GLVIZ_FROM_SOURCE).
set(_glvizDir "${CMAKE_SOURCE_DIR}/thirdparty/glviz")
set(_portDir "${CMAKE_SOURCE_DIR}/ports/glviz")
set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS "${_portDir}/portfile.cmake" "${_portDir}/vcpkg.json"
                                                              "${_glvizDir}/vcpkg.json" "${_glvizDir}/CMakeLists.txt")

# 1. GLVIZ_REF == submodule HEAD.
if(NOT EXISTS "${_glvizDir}/.git")
  message(FATAL_ERROR "thirdparty/glviz is not initialized. Run: git submodule update --init thirdparty/glviz")
endif()
find_package(Git REQUIRED)
execute_process(COMMAND "${GIT_EXECUTABLE}" -C "${_glvizDir}" rev-parse HEAD
                OUTPUT_VARIABLE _glvizHead OUTPUT_STRIP_TRAILING_WHITESPACE RESULT_VARIABLE _rc ERROR_QUIET)
if(NOT _rc EQUAL 0)
  message(FATAL_ERROR "thirdparty/glviz is not a git checkout. Run: git submodule update --init thirdparty/glviz")
endif()
file(STRINGS "${_portDir}/portfile.cmake" _refLine REGEX "^set\\(GLVIZ_REF [0-9a-f]+\\)")
string(REGEX REPLACE "^set\\(GLVIZ_REF ([0-9a-f]+)\\)" "\\1" _glvizRef "${_refLine}")
if(NOT _glvizRef STREQUAL _glvizHead)
  message(FATAL_ERROR "GLVIZ_REF in ports/glviz/portfile.cmake (${_glvizRef}) differs from thirdparty/glviz HEAD "
                      "(${_glvizHead}). vcpkg would reuse a stale glviz build. Run: tools/update_glviz_ref.sh")
endif()
execute_process(COMMAND "${GIT_EXECUTABLE}" -C "${_glvizDir}" status --porcelain
                OUTPUT_VARIABLE _glvizDirty OUTPUT_STRIP_TRAILING_WHITESPACE ERROR_QUIET)
if(_glvizDirty)
  message(WARNING "thirdparty/glviz has uncommitted changes: the vcpkg port will not rebuild for them. Commit them "
                  "and run tools/update_glviz_ref.sh, or use -DORB_GLVIZ_FROM_SOURCE=ON.")
endif()

# 2. Version and dependencies are duplicated in glviz CMakeLists.txt (VERSION), glviz vcpkg.json and
#    ports/glviz/vcpkg.json: keep them in step.
file(READ "${_portDir}/vcpkg.json" _portJson)
file(READ "${_glvizDir}/vcpkg.json" _glvizJson)
file(READ "${_glvizDir}/CMakeLists.txt" _glvizCmake)
string(JSON _portVer GET "${_portJson}" version)
string(JSON _glvizVer GET "${_glvizJson}" version)
string(REGEX MATCH "project\\(glviz[^)]*VERSION ([0-9.]+)" _m "${_glvizCmake}")
set(_cmakeVer "${CMAKE_MATCH_1}")
if(NOT _portVer STREQUAL _glvizVer OR NOT _portVer STREQUAL _cmakeVer)
  message(FATAL_ERROR "glviz version mismatch: ports/glviz/vcpkg.json=${_portVer}, thirdparty/glviz/vcpkg.json="
                      "${_glvizVer}, thirdparty/glviz/CMakeLists.txt=${_cmakeVer}")
endif()
foreach(_which IN ITEMS port glviz)
  set(_names "")
  string(JSON _n LENGTH "${_${_which}Json}" dependencies)
  math(EXPR _last "${_n} - 1")
  foreach(_i RANGE ${_last})
    if(_n EQUAL 0)
      break()  # RANGE 0 -1 would still visit 0
    endif()
    string(JSON _d GET "${_${_which}Json}" dependencies ${_i})
    string(JSON _t TYPE "${_${_which}Json}" dependencies ${_i})
    if(_t STREQUAL "OBJECT")
      string(JSON _host ERROR_VARIABLE _e GET "${_${_which}Json}" dependencies ${_i} host)
      if(_host STREQUAL "ON" OR _host STREQUAL "true")
        continue()  # vcpkg-cmake helpers: port only
      endif()
      string(JSON _d GET "${_${_which}Json}" dependencies ${_i} name)
    endif()
    list(APPEND _names "${_d}")
  endforeach()
  list(SORT _names)
  set(_deps_${_which} "${_names}")
endforeach()
if(NOT _deps_port STREQUAL _deps_glviz)
  message(FATAL_ERROR "glviz dependency mismatch: ports/glviz/vcpkg.json (${_deps_port}) vs thirdparty/glviz/vcpkg.json "
                      "(${_deps_glviz})")
endif()

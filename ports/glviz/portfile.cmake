# Overlay port: builds glviz from the submodule in this repository (thirdparty/glviz).
#
# vcpkg decides whether to rebuild from the files in THIS directory only, not from the glviz sources. GLVIZ_REF is
# the glviz commit this port was last synced with: this file is hashed into the port ABI, so changing the ref
# triggers a rebuild. The root CMakeLists.txt checks it against `git -C thirdparty/glviz rev-parse HEAD`
# (ORB_BUILD_VIEWER=ON). After moving the submodule pointer run: tools/update_glviz_ref.sh
set(GLVIZ_REF 8da5376520d83a72fd5036d3b74d01a0e6e707fd)

set(SOURCE_PATH "${CMAKE_CURRENT_LIST_DIR}/../../thirdparty/glviz")
if(NOT EXISTS "${SOURCE_PATH}/CMakeLists.txt")
  message(FATAL_ERROR "glviz sources not found in ${SOURCE_PATH}. Run: git submodule update --init thirdparty/glviz")
endif()

vcpkg_cmake_configure(
  SOURCE_PATH "${SOURCE_PATH}"
  OPTIONS -DGLVIZ_WARNINGS_AS_ERRORS=ON
)
vcpkg_cmake_install()
vcpkg_cmake_config_fixup(CONFIG_PATH lib/cmake/glviz)

file(REMOVE_RECURSE "${CURRENT_PACKAGES_DIR}/debug/include")

# glviz is GPLv3 (LICENSE); the vendored Dear ImGui is MIT.
vcpkg_install_copyright(FILE_LIST "${SOURCE_PATH}/LICENSE" "${SOURCE_PATH}/external/imgui/LICENSE.txt")

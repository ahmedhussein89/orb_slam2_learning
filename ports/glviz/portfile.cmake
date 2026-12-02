# Overlay port: builds glviz from the submodule in this repository (thirdparty/glviz).
#
# vcpkg decides whether to rebuild from the files in THIS directory only, not from the glviz sources.
# After changing glviz, bump "port-version" in vcpkg.json here, or vcpkg keeps using the cached build.
set(SOURCE_PATH "${CMAKE_CURRENT_LIST_DIR}/../../thirdparty/glviz")
if(NOT EXISTS "${SOURCE_PATH}/CMakeLists.txt")
  message(FATAL_ERROR "glviz sources not found in ${SOURCE_PATH}. Run: git submodule update --init thirdparty/glviz")
endif()

vcpkg_cmake_configure(SOURCE_PATH "${SOURCE_PATH}")
vcpkg_cmake_install()
vcpkg_cmake_config_fixup(CONFIG_PATH lib/cmake/glviz)

file(REMOVE_RECURSE "${CURRENT_PACKAGES_DIR}/debug/include")

# glviz has no license file yet (its vendored ImGui is MIT: external/imgui/LICENSE.txt).
set(VCPKG_POLICY_SKIP_COPYRIGHT_CHECK enabled)

# Library modules (roadmap section 5). Add one subdirectory per module as the phases land.
# Headers are included relative to this directory: #include "core/version.hpp"

add_subdirectory(core)
add_subdirectory(features)
add_subdirectory(bow)
add_subdirectory(io)
add_subdirectory(loop)
add_subdirectory(map)
add_subdirectory(mapping)
add_subdirectory(optim)
add_subdirectory(tracking)
if(TARGET glviz::glviz)
  add_subdirectory(viewer)
endif()
add_subdirectory(app)

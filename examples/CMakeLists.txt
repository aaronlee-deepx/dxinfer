# Small demos of the dxinfer library itself.
foreach(demo demo_blocking demo_callback)
  add_executable(${demo} ${demo}.cpp)
  target_link_libraries(${demo} PRIVATE dxinfer)
endforeach()

option(DXINFER_BUILD_MULTI_MODEL "Build examples/multi_model (needs OpenCV)" ON)
if(DXINFER_BUILD_MULTI_MODEL)
  add_subdirectory(multi_model)
endif()

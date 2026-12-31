# multi_net_stream: three networks on one live video.
if(NOT TARGET dxinfer_pipeline)
  message(STATUS "multi_net_stream skipped: OpenCV not found (sudo apt install libopencv-dev)")
  return()
endif()
add_executable(multi_net_stream main.cpp)
target_link_libraries(multi_net_stream PRIVATE dxinfer_pipeline)

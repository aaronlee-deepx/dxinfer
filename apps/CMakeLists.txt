# Complete programs, built on the library and on pipeline/. Each folder has its own README.
option(DXINFER_BUILD_MULTI_NET_STREAM "Build apps/multi_net_stream (needs OpenCV)" ON)
if(DXINFER_BUILD_MULTI_NET_STREAM)
  add_subdirectory(multi_net_stream)
endif()
option(DXINFER_BUILD_CLIP_EVENTS "Build apps/clip_events (needs OpenCV and ONNX Runtime)" ON)
add_subdirectory(clip_events)

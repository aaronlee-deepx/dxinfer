# Host unit tests: no NPU needed.
function(dxinfer_test name)   # dxinfer_test(NAME libraries...)
  add_executable(${name} ${name}.cpp)
  target_link_libraries(${name} PRIVATE ${ARGN})
  add_test(NAME ${name} COMMAND ${name})
endfunction()

foreach(t test_reorder_buffer test_buffer_pool test_stats test_result test_pool_warning test_model_graph)
  dxinfer_test(${t} dxinfer_core)
endforeach()
foreach(t test_pipeline_queue test_pipeline_flow test_pipeline_timing test_multi_net_stream_plan)
  dxinfer_test(${t} dxinfer_pipeline_core)
endforeach()
dxinfer_test(test_yolov8_decode dxinfer_models_core)
if(TARGET dxinfer_pipeline)
  dxinfer_test(test_pipeline_elements dxinfer_pipeline)
endif()

# examples/multi_model: its OpenCV-free post-processing
add_executable(test_multi_model_post test_multi_model_post.cpp ${PROJECT_SOURCE_DIR}/examples/multi_model/postprocess.cpp)
target_include_directories(test_multi_model_post PRIVATE ${PROJECT_SOURCE_DIR}/examples/multi_model)
add_test(NAME test_multi_model_post COMMAND test_multi_model_post)

add_executable(test_clip_events test_clip_events.cpp)
target_link_libraries(test_clip_events PRIVATE clip_events_core)
add_test(NAME test_clip_events COMMAND test_clip_events
         ${PROJECT_SOURCE_DIR}/apps/clip_events/models/clip-bpe-merges.txt)

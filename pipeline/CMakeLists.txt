# dxpipe: the light stage / pipeline framework for programs that stream video. Included as "pipeline/...".

# dxinfer_pipeline_core: no OpenCV, no dx-runtime (only the dx-runtime-free dxinfer_core) - host unit-tested.
add_library(dxinfer_pipeline_core STATIC geometry.cpp element.cpp pipeline.cpp)
target_include_directories(dxinfer_pipeline_core PUBLIC ${PROJECT_SOURCE_DIR})
target_link_libraries(dxinfer_pipeline_core PUBLIC dxinfer_core Threads::Threads)

# dxinfer_models_core: model decoders ported from dx_app (no OpenCV, no dx-runtime) - host unit-tested.
add_library(dxinfer_models_core STATIC models/yolov8_decode.cpp)
target_link_libraries(dxinfer_models_core PUBLIC dxinfer_pipeline_core)

# dxinfer_pipeline: the OpenCV / dx-runtime elements (video source, preprocess, infer, postprocess, render,
# display) and the yolov8 model plug-ins.
if(OpenCV_FOUND)
  add_library(dxinfer_pipeline STATIC
    models/yolov8_models.cpp
    elements/video_source.cpp
    elements/preprocess.cpp
    elements/infer.cpp
    elements/postprocess.cpp
    elements/render.cpp
    elements/display.cpp)
  target_include_directories(dxinfer_pipeline SYSTEM PUBLIC ${OpenCV_INCLUDE_DIRS})
  target_link_libraries(dxinfer_pipeline PUBLIC dxinfer dxinfer_models_core ${OpenCV_LIBS})
endif()

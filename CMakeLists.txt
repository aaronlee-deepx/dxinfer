# dxinfer - multi-network inference library with FIFO-ordered results.
# Depends only on the DEEPX runtime (dxrt) and pthreads.
cmake_minimum_required(VERSION 3.14)
project(dxinfer CXX)

set(CMAKE_CXX_STANDARD 14)            # dx_app convention: C++14
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)
if(NOT CMAKE_BUILD_TYPE)
  set(CMAKE_BUILD_TYPE Release)
endif()

option(DXINFER_BUILD_EXAMPLES "Build demo_blocking / demo_callback" ON)
option(DXINFER_BUILD_TESTS "Build host unit tests (no NPU needed)" ON)
# Windows: the DEEPX SDK installer sets DEEPX_SDK_DIR to the active version.
if(WIN32 AND DEFINED ENV{DEEPX_SDK_DIR})
  file(TO_CMAKE_PATH "$ENV{DEEPX_SDK_DIR}" DXINFER_DEFAULT_DXRT_DIR)
else()
  set(DXINFER_DEFAULT_DXRT_DIR "/usr/local")
endif()
set(DXRT_INSTALLED_DIR "${DXINFER_DEFAULT_DXRT_DIR}" CACHE PATH "dx_rt install prefix")

if(MSVC)
  add_compile_options(/W4 /utf-8)
  # NOMINMAX: <windows.h> must not define min / max. getenv, fopen etc. are used on purpose.
  add_compile_definitions(NOMINMAX WIN32_LEAN_AND_MEAN _CRT_SECURE_NO_WARNINGS)
else()
  add_compile_options(-Wall -Wextra)
endif()
find_package(Threads REQUIRED)

# rapidjson (header-only) ships with dx_rt; used by the .dxnn task-graph reader
find_path(DXINFER_RAPIDJSON_DIR rapidjson/document.h
  HINTS ${DXRT_INSTALLED_DIR}/include/dxrt/extern /usr/local/include/dxrt/extern /usr/include)
if(NOT DXINFER_RAPIDJSON_DIR)
  message(FATAL_ERROR "rapidjson not found (expected in ${DXRT_INSTALLED_DIR}/include/dxrt/extern)")
endif()

# dxinfer_core: dx-runtime-free parts (pool, reorder buffer, stats, .dxnn graph reader) - unit-testable anywhere
add_library(dxinfer_core STATIC src/stats.cpp src/pool_warning.cpp src/model_graph.cpp)
target_include_directories(dxinfer_core PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/include)
target_include_directories(dxinfer_core SYSTEM PRIVATE ${DXINFER_RAPIDJSON_DIR})
target_link_libraries(dxinfer_core PUBLIC Threads::Threads)

# dxinfer: the inference classes on top of dxrt::InferenceEngine
find_package(dxrt REQUIRED HINTS ${DXRT_INSTALLED_DIR})
# dx_rt 3.x packages export dxrt::dxrt (include directory + full library path). Plain "dxrt" only
# works when the library is on the linker's default path, which is never the case on Windows.
if(TARGET dxrt::dxrt)
  set(DXINFER_DXRT_TARGET dxrt::dxrt)
else()
  set(DXINFER_DXRT_TARGET dxrt)
endif()
add_library(dxinfer STATIC
  src/network.cpp
  src/inference_base.cpp
  src/blocking_inference.cpp
  src/callback_inference.cpp)
target_include_directories(dxinfer PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/src)
target_link_libraries(dxinfer PUBLIC dxinfer_core ${DXINFER_DXRT_TARGET} Threads::Threads)

if(DXINFER_BUILD_EXAMPLES)
  foreach(demo demo_blocking demo_callback)
    add_executable(${demo} examples/${demo}.cpp)
    target_link_libraries(${demo} PRIVATE dxinfer)
  endforeach()
endif()

# examples/multi_model: two networks (yolo26-n + resnet18) through CallbackInference, overlays saved.
# Needs OpenCV (core, imgproc, imgcodecs); skipped with a message when it is not installed.
option(DXINFER_BUILD_MULTI_MODEL "Build examples/multi_model/multi_model_demo (needs OpenCV)" ON)
if(DXINFER_BUILD_MULTI_MODEL)
  find_package(OpenCV QUIET COMPONENTS core imgproc imgcodecs)
  if(OpenCV_FOUND)
    add_executable(multi_model_demo
      examples/multi_model/multi_model_demo.cpp
      examples/multi_model/vision.cpp
      examples/multi_model/postprocess.cpp)
    target_include_directories(multi_model_demo PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/examples/multi_model)
    target_include_directories(multi_model_demo SYSTEM PRIVATE ${OpenCV_INCLUDE_DIRS})
    target_link_libraries(multi_model_demo PRIVATE dxinfer ${OpenCV_LIBS})
  else()
    message(STATUS "multi_model_demo skipped: OpenCV not found (sudo apt install libopencv-dev)")
  endif()
endif()

# examples/common: dxpipe, the light stage/pipeline framework shared by streaming examples.
# dxinfer_pipeline_core: no OpenCV, no dx-runtime (only the dx-runtime-free dxinfer_core) - host unit-tested.
add_library(dxinfer_pipeline_core STATIC
  examples/common/pipeline/geometry.cpp
  examples/common/pipeline/element.cpp
  examples/common/pipeline/pipeline.cpp)
target_include_directories(dxinfer_pipeline_core PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/examples/common)
target_link_libraries(dxinfer_pipeline_core PUBLIC dxinfer_core Threads::Threads)

# dxinfer_models_core: model decoders ported from dx_app (no OpenCV, no dx-runtime) - host unit-tested.
add_library(dxinfer_models_core STATIC examples/common/models/yolov8_decode.cpp)
target_link_libraries(dxinfer_models_core PUBLIC dxinfer_pipeline_core)

# dxinfer_pipeline: the OpenCV / dx-runtime elements (video source, preprocess, infer, postprocess,
# render, display) and the yolov8 model plug-ins, plus examples/multi_net_stream.
# Needs OpenCV (core, imgproc, videoio, highgui); skipped with a message when it is not installed.
option(DXINFER_BUILD_MULTI_NET_STREAM "Build examples/multi_net_stream (needs OpenCV videoio + highgui)" ON)
if(DXINFER_BUILD_MULTI_NET_STREAM)
  find_package(OpenCV QUIET COMPONENTS core imgproc videoio highgui)
  if(OpenCV_FOUND)
    add_library(dxinfer_pipeline STATIC
      examples/common/models/yolov8_models.cpp
      examples/common/elements/video_source.cpp
      examples/common/elements/preprocess.cpp
      examples/common/elements/infer.cpp
      examples/common/elements/postprocess.cpp
      examples/common/elements/render.cpp
      examples/common/elements/display.cpp)
    target_include_directories(dxinfer_pipeline SYSTEM PUBLIC ${OpenCV_INCLUDE_DIRS})
    target_link_libraries(dxinfer_pipeline PUBLIC dxinfer dxinfer_models_core ${OpenCV_LIBS})

    add_executable(multi_net_stream examples/multi_net_stream/main.cpp)
    target_link_libraries(multi_net_stream PRIVATE dxinfer_pipeline)

    if(DXINFER_BUILD_TESTS)
      add_executable(test_pipeline_elements tests/test_pipeline_elements.cpp)
      target_link_libraries(test_pipeline_elements PRIVATE dxinfer_pipeline)
      add_test(NAME test_pipeline_elements COMMAND test_pipeline_elements WORKING_DIRECTORY ${CMAKE_CURRENT_BINARY_DIR})
    endif()
  else()
    message(STATUS "multi_net_stream skipped: OpenCV videoio/highgui not found (sudo apt install libopencv-dev)")
  endif()
endif()

if(DXINFER_BUILD_TESTS)
  enable_testing()
  # multi-model demo: OpenCV-free post-processing (examples/multi_model/postprocess.*)
  add_executable(test_multi_model_post tests/test_multi_model_post.cpp examples/multi_model/postprocess.cpp)
  target_include_directories(test_multi_model_post PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/examples/multi_model)
  add_test(NAME test_multi_model_post COMMAND test_multi_model_post)
  foreach(t test_pipeline_queue test_pipeline_flow test_pipeline_timing)
    add_executable(${t} tests/${t}.cpp)
    target_link_libraries(${t} PRIVATE dxinfer_pipeline_core)
    add_test(NAME ${t} COMMAND ${t})
  endforeach()
  add_executable(test_multi_net_stream_plan tests/test_multi_net_stream_plan.cpp)
  target_include_directories(test_multi_net_stream_plan PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/examples/multi_net_stream)
  target_link_libraries(test_multi_net_stream_plan PRIVATE dxinfer_pipeline_core)
  add_test(NAME test_multi_net_stream_plan COMMAND test_multi_net_stream_plan)
  add_executable(test_yolov8_decode tests/test_yolov8_decode.cpp)
  target_link_libraries(test_yolov8_decode PRIVATE dxinfer_models_core)
  add_test(NAME test_yolov8_decode COMMAND test_yolov8_decode)
  foreach(t test_reorder_buffer test_buffer_pool test_stats test_result test_pool_warning test_model_graph)
    add_executable(${t} tests/${t}.cpp)
    target_link_libraries(${t} PRIVATE dxinfer_core)
    add_test(NAME ${t} COMMAND ${t})
  endforeach()
endif()
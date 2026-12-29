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
  add_compile_options(/W4 /utf-8 /wd4127)  # 4127: constant conditions, normal in CHECK(sizeof(...) == n)
  # NOMINMAX: <windows.h> must not define min / max. getenv, fopen etc. are used on purpose.
  add_compile_definitions(NOMINMAX WIN32_LEAN_AND_MEAN _CRT_SECURE_NO_WARNINGS)
else()
  add_compile_options(-Wall -Wextra)
endif()
if(WIN32)
  # one folder for all programs, so the DLLs they need are copied once (see the end of this file)
  set(CMAKE_RUNTIME_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR}/bin)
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

# clip_events_core: tokenizer, matching rule, settings of examples/clip_events (no dx-runtime, no OpenCV,
# no ONNX Runtime) - host unit-tested.
add_library(clip_events_core STATIC
  examples/clip_events/core/clip_tokenizer.cpp
  examples/clip_events/core/event_scorer.cpp
  examples/clip_events/core/settings.cpp)
target_include_directories(clip_events_core PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/examples/clip_events)
target_include_directories(clip_events_core SYSTEM PRIVATE ${DXINFER_RAPIDJSON_DIR})

# examples/clip_events: text prompts matched against live video (CLIP image encoder on the NPU, text encoder
# on the host). Needs dxinfer_pipeline (OpenCV) and ONNX Runtime; the window needs Windows and Dear ImGui.
option(DXINFER_BUILD_CLIP_EVENTS "Build examples/clip_events (needs OpenCV and ONNX Runtime)" ON)
set(DXINFER_ONNXRUNTIME_DIR "" CACHE PATH "ONNX Runtime release folder (include/, lib/)")
set(DXINFER_IMGUI_DIR "" CACHE PATH "Dear ImGui source folder")
if(DXINFER_BUILD_CLIP_EVENTS)
  find_path(DXINFER_ORT_INCLUDE onnxruntime_cxx_api.h HINTS ${DXINFER_ONNXRUNTIME_DIR}/include
            PATH_SUFFIXES onnxruntime onnxruntime/core/session)
  find_library(DXINFER_ORT_LIB onnxruntime HINTS ${DXINFER_ONNXRUNTIME_DIR}/lib)
  if(TARGET dxinfer_pipeline AND DXINFER_ORT_INCLUDE AND DXINFER_ORT_LIB)
    add_library(clip_events_engine STATIC
      examples/clip_events/clip_preprocess.cpp
      examples/clip_events/engine.cpp
      examples/clip_events/image_encoder.cpp
      examples/clip_events/text_encoder.cpp)
    set_target_properties(clip_events_engine PROPERTIES CXX_STANDARD 17)
    target_include_directories(clip_events_engine SYSTEM PRIVATE ${DXINFER_ORT_INCLUDE})
    target_compile_definitions(clip_events_engine PUBLIC
      CLIP_EVENTS_MODELS_DIR="${CMAKE_CURRENT_SOURCE_DIR}/examples/clip_events/models")
    target_link_libraries(clip_events_engine PUBLIC clip_events_core dxinfer_pipeline PRIVATE ${DXINFER_ORT_LIB})

    add_executable(clip_events_cli examples/clip_events/cli_main.cpp)
    target_link_libraries(clip_events_cli PRIVATE clip_events_engine)

    if(WIN32 AND EXISTS "${DXINFER_IMGUI_DIR}/imgui.h" AND EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/examples/clip_events/gui_main.cpp")
      add_library(clip_events_imgui STATIC
        ${DXINFER_IMGUI_DIR}/imgui.cpp ${DXINFER_IMGUI_DIR}/imgui_draw.cpp ${DXINFER_IMGUI_DIR}/imgui_tables.cpp
        ${DXINFER_IMGUI_DIR}/imgui_widgets.cpp ${DXINFER_IMGUI_DIR}/backends/imgui_impl_win32.cpp
        ${DXINFER_IMGUI_DIR}/backends/imgui_impl_dx11.cpp)
      target_include_directories(clip_events_imgui SYSTEM PUBLIC ${DXINFER_IMGUI_DIR} ${DXINFER_IMGUI_DIR}/backends)
      target_link_libraries(clip_events_imgui PUBLIC d3d11 dxgi d3dcompiler)

      add_executable(clip_events WIN32
        examples/clip_events/gui_main.cpp
        examples/clip_events/gui_window.cpp
        examples/clip_events/gui_platform.cpp
        examples/clip_events/clip_events.manifest)
      set_target_properties(clip_events PROPERTIES CXX_STANDARD 17)
      target_compile_definitions(clip_events PRIVATE UNICODE _UNICODE)
      target_link_options(clip_events PRIVATE /ENTRY:mainCRTStartup)  # main() without a console window
      target_link_libraries(clip_events PRIVATE clip_events_engine clip_events_imgui
                            mf mfplat mfuuid ole32 comdlg32 shell32)
    endif()
  else()
    message(STATUS "clip_events skipped: OpenCV or ONNX Runtime not found (-DDXINFER_ONNXRUNTIME_DIR=...)")
  endif()
endif()

# Windows looks for DLLs beside the program first: put OpenCV's and ONNX Runtime's there. The ONNX Runtime copy
# matters: Windows has its own older onnxruntime.dll in System32. dxrt.dll comes from the SDK's bin folder (PATH).
if(WIN32)
  set(DXINFER_DLLS "")
  if(OpenCV_FOUND)
    file(GLOB DXINFER_OPENCV_DLLS "${OpenCV_DIR}/x64/vc16/bin/opencv_world*[0-9].dll"
         "${OpenCV_DIR}/x64/vc16/bin/opencv_videoio_*_64.dll")
    list(APPEND DXINFER_DLLS ${DXINFER_OPENCV_DLLS})
  endif()
  if(TARGET clip_events_engine)
    list(APPEND DXINFER_DLLS ${DXINFER_ONNXRUNTIME_DIR}/lib/onnxruntime.dll)
  endif()
  if(DXINFER_DLLS)
    add_custom_target(dxinfer_dlls ALL
      COMMAND ${CMAKE_COMMAND} -E make_directory ${CMAKE_BINARY_DIR}/bin/$<CONFIG>
      COMMAND ${CMAKE_COMMAND} -E copy_if_different ${DXINFER_DLLS} ${CMAKE_BINARY_DIR}/bin/$<CONFIG>
      VERBATIM)
  endif()
endif()

if(DXINFER_BUILD_TESTS)
  enable_testing()
  add_executable(test_clip_events tests/test_clip_events.cpp)
  target_link_libraries(test_clip_events PRIVATE clip_events_core)
  add_test(NAME test_clip_events COMMAND test_clip_events
           ${CMAKE_CURRENT_SOURCE_DIR}/examples/clip_events/models/clip-bpe-merges.txt)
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
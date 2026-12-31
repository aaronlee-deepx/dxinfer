# clip_events: text prompts matched against live video (CLIP image encoder on the NPU, text encoder on the host).
#
#   core/    tokenizer, matching rule, settings         no dx-runtime, OpenCV or ONNX Runtime: host unit-tested
#   engine/  video, NPU, text encoder                   needs OpenCV and ONNX Runtime
#   cli/     the engine without a window                Windows and Linux
#   gui/     the window; gui/windows/ is its Windows part. Another system adds its own folder beside it.

add_library(clip_events_core STATIC core/clip_tokenizer.cpp core/event_scorer.cpp core/settings.cpp)
target_include_directories(clip_events_core PUBLIC ${CMAKE_CURRENT_SOURCE_DIR})
target_include_directories(clip_events_core SYSTEM PRIVATE ${DXINFER_RAPIDJSON_DIR})
if(NOT DXINFER_BUILD_CLIP_EVENTS)
  return()
endif()

set(DXINFER_ONNXRUNTIME_DIR "" CACHE PATH "ONNX Runtime release folder (include/, lib/)")
set(DXINFER_IMGUI_DIR "" CACHE PATH "Dear ImGui source folder")
find_path(DXINFER_ORT_INCLUDE onnxruntime_cxx_api.h HINTS ${DXINFER_ONNXRUNTIME_DIR}/include
          PATH_SUFFIXES onnxruntime onnxruntime/core/session)
find_library(DXINFER_ORT_LIB onnxruntime HINTS ${DXINFER_ONNXRUNTIME_DIR}/lib)
if(NOT TARGET dxinfer_pipeline OR NOT DXINFER_ORT_INCLUDE OR NOT DXINFER_ORT_LIB)
  message(STATUS "clip_events skipped: OpenCV or ONNX Runtime not found (-DDXINFER_ONNXRUNTIME_DIR=...)")
  return()
endif()

add_library(clip_events_engine STATIC
  engine/clip_preprocess.cpp
  engine/engine.cpp
  engine/image_encoder.cpp
  engine/text_encoder.cpp)
set_target_properties(clip_events_engine PROPERTIES CXX_STANDARD 17)
target_include_directories(clip_events_engine SYSTEM PRIVATE ${DXINFER_ORT_INCLUDE})
target_compile_definitions(clip_events_engine PUBLIC CLIP_EVENTS_MODELS_DIR="${CMAKE_CURRENT_SOURCE_DIR}/models")
target_link_libraries(clip_events_engine PUBLIC clip_events_core dxinfer_pipeline PRIVATE ${DXINFER_ORT_LIB})

add_executable(clip_events_cli cli/cli_main.cpp)
target_link_libraries(clip_events_cli PRIVATE clip_events_engine)

if(NOT WIN32)
  message(STATUS "clip_events: the window is Windows only so far, building clip_events_cli")
  return()
elseif(NOT EXISTS "${DXINFER_IMGUI_DIR}/imgui.h")
  message(STATUS "clip_events: window skipped, Dear ImGui not found (-DDXINFER_IMGUI_DIR=...)")
  return()
endif()
add_library(clip_events_imgui STATIC
  ${DXINFER_IMGUI_DIR}/imgui.cpp ${DXINFER_IMGUI_DIR}/imgui_draw.cpp ${DXINFER_IMGUI_DIR}/imgui_tables.cpp
  ${DXINFER_IMGUI_DIR}/imgui_widgets.cpp ${DXINFER_IMGUI_DIR}/backends/imgui_impl_win32.cpp
  ${DXINFER_IMGUI_DIR}/backends/imgui_impl_dx11.cpp)
target_include_directories(clip_events_imgui SYSTEM PUBLIC ${DXINFER_IMGUI_DIR} ${DXINFER_IMGUI_DIR}/backends)
target_link_libraries(clip_events_imgui PUBLIC d3d11 dxgi d3dcompiler)

add_executable(clip_events WIN32
  gui/gui_main.cpp
  gui/windows/gui_window.cpp
  gui/windows/gui_platform.cpp
  gui/windows/clip_events.manifest)
set_target_properties(clip_events PROPERTIES CXX_STANDARD 17)
target_compile_definitions(clip_events PRIVATE UNICODE _UNICODE)
target_link_options(clip_events PRIVATE /ENTRY:mainCRTStartup)  # main() without a console window
target_link_libraries(clip_events PRIVATE clip_events_engine clip_events_imgui mf mfplat mfuuid ole32 shell32)

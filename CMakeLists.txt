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
# All programs in one folder: run.sh finds them there, and on Windows the DLLs they need are copied once.
if(WIN32)
  set(CMAKE_RUNTIME_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR}/bin)
else()
  set(CMAKE_RUNTIME_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR})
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

# OpenCV is optional: without it the library, its demos and most tests are still built.
find_package(OpenCV QUIET COMPONENTS core imgproc imgcodecs videoio highgui)

add_subdirectory(pipeline)
if(DXINFER_BUILD_EXAMPLES)
  add_subdirectory(examples)
endif()
add_subdirectory(apps)
if(DXINFER_BUILD_TESTS)
  enable_testing()
  add_subdirectory(tests)
endif()
if(WIN32)
  include(cmake/windows_dlls.cmake)
endif()

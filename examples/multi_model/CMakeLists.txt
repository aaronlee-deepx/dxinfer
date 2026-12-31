# multi_model_demo: two networks (yolo26-n + resnet18) through CallbackInference, overlays saved.
if(NOT OpenCV_FOUND)
  message(STATUS "multi_model_demo skipped: OpenCV not found (sudo apt install libopencv-dev)")
  return()
endif()
add_executable(multi_model_demo multi_model_demo.cpp vision.cpp postprocess.cpp)
target_include_directories(multi_model_demo SYSTEM PRIVATE ${OpenCV_INCLUDE_DIRS})
target_link_libraries(multi_model_demo PRIVATE dxinfer ${OpenCV_LIBS})

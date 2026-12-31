# Windows looks for DLLs beside the program first: put OpenCV's and ONNX Runtime's there. The ONNX Runtime copy
# matters: Windows has its own older onnxruntime.dll in System32. dxrt.dll comes from the SDK's bin folder (PATH).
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

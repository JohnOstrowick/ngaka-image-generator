cmake_minimum_required(VERSION 3.21)

project(SamCPP)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

find_package(OpenCV REQUIRED)
find_package(gflags REQUIRED)

if(NOT DEFINED ONNXRUNTIME_ROOT_DIR)
    set(ONNXRUNTIME_ROOT_DIR "${CMAKE_CURRENT_SOURCE_DIR}/../thirdparty/onnxruntime")
endif()

if(APPLE)
    set(ONNXRUNTIME_LIB "${ONNXRUNTIME_ROOT_DIR}/lib/libonnxruntime.dylib")
else()
    set(ONNXRUNTIME_LIB "${ONNXRUNTIME_ROOT_DIR}/lib/libonnxruntime.so")
endif()

add_library(
    sam_cpp_lib
    SHARED
    sam.cpp
    util.cpp
)

target_include_directories(
    sam_cpp_lib
    PUBLIC
    ${CMAKE_CURRENT_SOURCE_DIR}
    ${ONNXRUNTIME_ROOT_DIR}/include
)

target_link_libraries(
    sam_cpp_lib
    PUBLIC
    ${ONNXRUNTIME_LIB}
    ${OpenCV_LIBS}
    gflags
)

add_executable(
    sam_cpp_test
    test.cpp
)

target_link_libraries(
    sam_cpp_test
    PRIVATE
    sam_cpp_lib
)

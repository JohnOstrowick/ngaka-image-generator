cmake_minimum_required(VERSION 3.21)

project(ngaka_image_generator LANGUAGES C CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

set(CMAKE_RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/bin")
set(CMAKE_LIBRARY_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/lib")
set(CMAKE_ARCHIVE_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/lib")

set(
	ONNXRUNTIME_ROOT_DIR
	"${CMAKE_SOURCE_DIR}/thirdparty/onnxruntime"
	CACHE PATH
	"ONNX Runtime directory"
)

option(SD_CUDA "Build stable-diffusion.cpp with CUDA" ON)

find_package(OpenCV CONFIG REQUIRED)
find_package(gflags CONFIG REQUIRED)

add_subdirectory(stable-diffusion.cpp)
add_subdirectory(sam)

set(ONNXRUNTIME_LIBRARY
	"${ONNXRUNTIME_ROOT_DIR}/lib/libonnxruntime.so"
)

add_executable(
	ngaka-grounding-dino
	grounding-dino/cpp/main.cpp
)

target_include_directories(
	ngaka-grounding-dino
	PRIVATE
	"${ONNXRUNTIME_ROOT_DIR}/include"
	"${CMAKE_SOURCE_DIR}/grounding-dino/cpp"
)

target_link_libraries(
	ngaka-grounding-dino
	PRIVATE
	"${ONNXRUNTIME_LIBRARY}"
	${OpenCV_LIBS}
)

set_target_properties(
	ngaka-grounding-dino
	PROPERTIES
	BUILD_RPATH "${ONNXRUNTIME_ROOT_DIR}/lib"
	INSTALL_RPATH "$ORIGIN/../lib"
)

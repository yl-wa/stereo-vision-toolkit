cmake_minimum_required(VERSION 3.10)
project(stereo_vision_toolkit CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

find_package(OpenCV REQUIRED)

add_executable(capture_mono src/capture_mono.cpp)
target_link_libraries(capture_mono PRIVATE ${OpenCV_LIBS})

add_executable(calib_mono src/calib_mono.cpp)
target_link_libraries(calib_mono PRIVATE ${OpenCV_LIBS})
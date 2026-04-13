cmake_minimum_required(VERSION 3.16)
project(enhanced_ma CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

if(NOT CMAKE_BUILD_TYPE)
  set(CMAKE_BUILD_TYPE Release)
endif()

# Output binaries to project root for convenience
set(CMAKE_RUNTIME_OUTPUT_DIRECTORY ${CMAKE_SOURCE_DIR}/build)

add_executable(generate src/generate.cpp)
target_compile_options(generate PRIVATE -O2 -Wall)

add_executable(schedule src/schedule.cpp)
target_compile_options(schedule PRIVATE -O3 -Wall)

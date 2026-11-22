cmake_minimum_required(VERSION 3.16)
project(enhanced_ma CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

if(NOT CMAKE_BUILD_TYPE)
  set(CMAKE_BUILD_TYPE Release)
endif()

include_directories(${CMAKE_SOURCE_DIR}/src)

add_executable(generate src/generate.cpp)
target_compile_options(generate PRIVATE -O2 -Wall -Wextra)

add_executable(schedule src/schedule.cpp)
target_compile_options(schedule PRIVATE -O3 -Wall -Wextra)

add_executable(tests tests/test_main.cpp)
target_compile_options(tests PRIVATE -O2 -Wall -Wextra)

add_executable(eval_schedule tests/eval_schedule.cpp)
target_compile_options(eval_schedule PRIVATE -O2 -Wall -Wextra)

enable_testing()
add_test(NAME unit_tests COMMAND tests)

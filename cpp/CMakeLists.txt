cmake_minimum_required(VERSION 3.16)
project(wbc_ctr CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
if(NOT CMAKE_BUILD_TYPE)
  set(CMAKE_BUILD_TYPE Release)
endif()
find_package(Threads REQUIRED)

add_library(wbc_core STATIC src/cosserat.cpp src/solvers.cpp src/nn.cpp)
target_include_directories(wbc_core PUBLIC include)
set_target_properties(wbc_core PROPERTIES POSITION_INDEPENDENT_CODE ON)

add_library(wbc SHARED src/capi.cpp)
target_link_libraries(wbc PRIVATE wbc_core Threads::Threads)
set_target_properties(wbc PROPERTIES LIBRARY_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR})

add_executable(wbc_closed_loop src/closed_loop.cpp)
target_link_libraries(wbc_closed_loop PRIVATE wbc_core)

add_executable(wbc_tests tests/test_core.cpp)
target_link_libraries(wbc_tests PRIVATE wbc_core)

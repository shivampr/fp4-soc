cmake_minimum_required(VERSION 3.20)
project(fp4-soc VERSION 0.1.0 LANGUAGES CXX)

option(FP4SOC_BUILD_TESTS "Build CPU tests" ON)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

add_library(fp4soc_fp4 src/fp4.cpp)
target_include_directories(fp4soc_fp4 PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/include)
target_compile_features(fp4soc_fp4 PUBLIC cxx_std_17)
target_compile_options(fp4soc_fp4 PRIVATE -Wall -Wextra -Wpedantic)

if(FP4SOC_BUILD_TESTS)
  enable_testing()
  find_package(GTest CONFIG REQUIRED)
  add_executable(fp4_tests tests/cpp/fp4_test.cpp)
  target_link_libraries(fp4_tests PRIVATE fp4soc_fp4 GTest::gtest_main)
  target_compile_options(fp4_tests PRIVATE -Wall -Wextra -Wpedantic)
  include(GoogleTest)
  gtest_discover_tests(fp4_tests)
endif()

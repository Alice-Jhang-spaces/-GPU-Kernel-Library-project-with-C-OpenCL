cmake_minimum_required(VERSION 3.16)
project(gpu_kernel_lib CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

if(NOT CMAKE_BUILD_TYPE)
    set(CMAKE_BUILD_TYPE Release)
endif()

add_compile_options(-Wall -Wextra -Wpedantic)

find_package(OpenCL REQUIRED)

set(KERNEL_DIR "${CMAKE_CURRENT_SOURCE_DIR}/kernels")
add_compile_definitions(KERNEL_DIR="${KERNEL_DIR}")

add_library(cl_utils STATIC src/cl_utils.cpp)
target_include_directories(cl_utils PUBLIC include)
target_link_libraries(cl_utils PUBLIC OpenCL::OpenCL)

add_executable(bench_gemm src/bench_gemm.cpp)
target_link_libraries(bench_gemm PRIVATE cl_utils)

add_executable(bench_attention src/bench_attention.cpp)
target_link_libraries(bench_attention PRIVATE cl_utils)

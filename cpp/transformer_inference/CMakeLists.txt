cmake_minimum_required(VERSION 3.15)
project(TransformerInference)

# C++17 required
set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

# Optimization flags
set(CMAKE_CXX_FLAGS_RELEASE "-O3 -march=native")

# Find Eigen3 (linear algebra library)
find_package(Eigen3 REQUIRED)

# Executable
add_executable(transformer_inference main.cpp)

# Link Eigen3
target_link_libraries(transformer_inference Eigen3::Eigen)

# Include directories
target_include_directories(transformer_inference PRIVATE ${CMAKE_CURRENT_SOURCE_DIR})

# Optional: OpenMP for parallelization
find_package(OpenMP)
if(OpenMP_CXX_FOUND)
    target_link_libraries(transformer_inference OpenMP::OpenMP_CXX)
    message(STATUS "OpenMP found, enabling parallel execution")
endif()

# Print build info
message(STATUS "Build type: ${CMAKE_BUILD_TYPE}")
message(STATUS "C++ standard: ${CMAKE_CXX_STANDARD}")
message(STATUS "Eigen3 version: ${Eigen3_VERSION}")

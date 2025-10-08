cmake_minimum_required(VERSION 3.15)
project(TransformerFromScratch VERSION 1.0 LANGUAGES CXX)

# Set C++ standard
set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

# Optimization flags for different build types
if(NOT CMAKE_BUILD_TYPE)
    set(CMAKE_BUILD_TYPE Release)
endif()

if(CMAKE_BUILD_TYPE STREQUAL "Release")
    set(CMAKE_CXX_FLAGS "${CMAKE_CXX_FLAGS} -O3 -march=native -mtune=native -DNDEBUG")
    message(STATUS "Building in Release mode with optimizations")
elseif(CMAKE_BUILD_TYPE STREQUAL "Debug")
    set(CMAKE_CXX_FLAGS "${CMAKE_CXX_FLAGS} -g -O0")
    message(STATUS "Building in Debug mode")
endif()

# Find Eigen3 (required for matrix operations)
find_package(Eigen3 3.3 REQUIRED NO_MODULE)

# Optional: OpenMP for parallelization
find_package(OpenMP)
if(OpenMP_CXX_FOUND)
    set(CMAKE_CXX_FLAGS "${CMAKE_CXX_FLAGS} ${OpenMP_CXX_FLAGS}")
    message(STATUS "OpenMP found - enabling parallel execution")
else()
    message(STATUS "OpenMP not found - single-threaded execution")
endif()

# Create executable
add_executable(transformer_train
    main.cpp
)

# Link libraries
target_link_libraries(transformer_train
    Eigen3::Eigen
)

if(OpenMP_CXX_FOUND)
    target_link_libraries(transformer_train OpenMP::OpenMP_CXX)
endif()

# Include directories
target_include_directories(transformer_train
    PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}
)

# Compiler warnings
target_compile_options(transformer_train PRIVATE
    -Wall
    -Wextra
    -Wpedantic
    $<$<CONFIG:Debug>:-g>
    $<$<CONFIG:Debug>:-O0>
    $<$<CONFIG:Release>:-O3>
)

# Installation
install(TARGETS transformer_train
    RUNTIME DESTINATION bin
)

# Print configuration summary
message(STATUS "=================================")
message(STATUS "Transformer From Scratch - Build Configuration")
message(STATUS "=================================")
message(STATUS "Build type: ${CMAKE_BUILD_TYPE}")
message(STATUS "C++ standard: ${CMAKE_CXX_STANDARD}")
message(STATUS "Compiler: ${CMAKE_CXX_COMPILER_ID} ${CMAKE_CXX_COMPILER_VERSION}")
message(STATUS "Eigen3 version: ${Eigen3_VERSION}")
message(STATUS "OpenMP support: ${OpenMP_CXX_FOUND}")
message(STATUS "=================================")

# Add custom target for running demo
add_custom_target(demo
    COMMAND transformer_train --mode demo
    DEPENDS transformer_train
    WORKING_DIRECTORY ${CMAKE_CURRENT_BINARY_DIR}
    COMMENT "Running transformer demo"
)

# Add custom target for cleaning build artifacts
add_custom_target(clean-all
    COMMAND ${CMAKE_BUILD_TOOL} clean
    COMMAND ${CMAKE_COMMAND} -E remove -f model.bin tokenizer.txt
    WORKING_DIRECTORY ${CMAKE_CURRENT_BINARY_DIR}
    COMMENT "Cleaning build artifacts and model files"
)

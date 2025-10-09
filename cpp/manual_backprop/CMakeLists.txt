cmake_minimum_required(VERSION 3.14)
project(ManualBackprop)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

# Find Eigen3
find_package(Eigen3 3.3 REQUIRED NO_MODULE)

# Add executable
add_executable(manual_backprop main.cpp)

# Link Eigen
target_link_libraries(manual_backprop Eigen3::Eigen)

# Compiler flags
if(CMAKE_CXX_COMPILER_ID MATCHES "GNU|Clang")
    target_compile_options(manual_backprop PRIVATE -Wall -Wextra -O3)
endif()

# Install
install(TARGETS manual_backprop DESTINATION bin)

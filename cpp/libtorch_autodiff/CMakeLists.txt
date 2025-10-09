cmake_minimum_required(VERSION 3.14)
project(LibTorchAutodiff)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

# Find LibTorch
# Download from: https://pytorch.org/get-started/locally/
# Set CMAKE_PREFIX_PATH to LibTorch location
find_package(Torch REQUIRED)
set(CMAKE_CXX_FLAGS "${CMAKE_CXX_FLAGS} ${TORCH_CXX_FLAGS}")

# Add executable
add_executable(libtorch_autodiff neural_network.cpp)

# Link LibTorch
target_link_libraries(libtorch_autodiff "${TORCH_LIBRARIES}")

# Set RPATH for shared libraries
set_property(TARGET libtorch_autodiff PROPERTY CXX_STANDARD 17)

# The following code block is suggested to be used on Windows.
# According to https://github.com/pytorch/pytorch/issues/25457,
# the DLLs need to be copied to avoid memory errors.
if(MSVC)
    file(GLOB TORCH_DLLS "${TORCH_INSTALL_PREFIX}/lib/*.dll")
    add_custom_command(TARGET libtorch_autodiff
                       POST_BUILD
                       COMMAND ${CMAKE_COMMAND} -E copy_if_different
                       ${TORCH_DLLS}
                       $<TARGET_FILE_DIR:libtorch_autodiff>)
endif(MSVC)

# Install
install(TARGETS libtorch_autodiff DESTINATION bin)

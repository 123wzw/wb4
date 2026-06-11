cmake_minimum_required(VERSION 3.18)
project(LightFieldSH LANGUAGES CXX CUDA)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CUDA_STANDARD 17)
set(CMAKE_CUDA_ARCHITECTURES 75 86 89)

option(BUILD_CUDA "Build with CUDA acceleration" ON)

find_package(CUDA REQUIRED)
find_package(OpenGL REQUIRED)
find_package(GLEW REQUIRED)
find_package(glfw3 REQUIRED)
find_package(Threads REQUIRED)

include_directories(
    ${CMAKE_SOURCE_DIR}/include
    ${CMAKE_SOURCE_DIR}/thirdparty
    ${CUDA_INCLUDE_DIRS}
)

set(SOURCES
    src/main.cpp
    src/core/scene.cpp
    src/core/photon_map.cpp
    src/core/spherical_harmonics.cpp
    src/core/path_tracer.cpp
    src/core/light_manager.cpp
    src/core/incremental_update.cpp
    src/core/camera_path.cpp
    src/io/gltf_loader.cpp
    src/io/sh_export.cpp
    src/io/video_exporter.cpp
    src/server/http2_server.cpp
    src/server/ws_server.cpp
    src/renderer/irradiance_renderer.cpp
    src/renderer/parallel_renderer.cpp
    src/renderer/animation_renderer.cpp
    src/cuda/multi_gpu_manager.cpp
)

set(CUDA_SOURCES
    src/cuda/photon_map_cuda.cu
    src/cuda/sh_project_cuda.cu
    src/cuda/path_tracer_cuda.cu
    src/cuda/multi_gpu.cu
)

add_executable(lightfield_sh ${SOURCES} ${CUDA_SOURCES})
set_target_properties(lightfield_sh PROPERTIES CUDA_SEPARABLE_COMPILATION ON)
target_link_libraries(lightfield_sh
    ${CUDA_LIBRARIES}
    ${OPENGL_LIBRARIES}
    ${GLEW_LIBRARIES}
    glfw
    nghttp2
    ssl
    crypto
    Threads::Threads
)

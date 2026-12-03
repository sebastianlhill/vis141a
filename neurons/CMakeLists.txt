cmake_minimum_required(VERSION 3.14)
project(my_viz LANGUAGES C CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

# ---- ggml options (set BEFORE add_subdirectory) ----
# Build ggml's example binaries? You don't need them -> off, faster builds.
set(GGML_BUILD_EXAMPLES OFF CACHE BOOL "" FORCE)
# Build tests? off for speed.
set(GGML_BUILD_TESTS   OFF CACHE BOOL "" FORCE)
# CPU-only is fine for GPT-2 small. Turn off GPU backends to keep it simple.
set(GGML_CUDA   OFF CACHE BOOL "" FORCE)
set(GGML_METAL  OFF CACHE BOOL "" FORCE)   # flip ON if you're on Apple Silicon and want it
set(GGML_VULKAN OFF CACHE BOOL "" FORCE)
# Shared vs static: static is simplest for a single executable.
set(BUILD_SHARED_LIBS OFF CACHE BOOL "" FORCE)

# ---- bring in ggml ----
add_subdirectory(ggml)

# ---- your target ----
add_executable(my_viz
    main.cpp
)

target_link_libraries(my_viz PRIVATE ggml)

# viz_data.h lives next to main.cpp, so no extra include path needed,
# but add it explicitly for clarity if you later move things around.
target_include_directories(my_viz PRIVATE ${CMAKE_CURRENT_SOURCE_DIR})

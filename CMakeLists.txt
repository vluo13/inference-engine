# CMake version
cmake_minimum_required(VERSION 4.1)

# project name
project(inference-engine LANGUAGES CXX)

# set to C++20
set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

# default to an optimized build
if(NOT CMAKE_BUILD_TYPE)
  set(CMAKE_BUILD_TYPE Release CACHE STRING "Build type" FORCE)
endif()

option(ENABLE_SANITIZERS "Build with AddressSanitizer + UndefinedBehaviorSanitizer" OFF)
if(ENABLE_SANITIZERS)
  set(SANITIZER_FLAGS
    -fsanitize=address,undefined
    -fsanitize-address-use-after-scope
    -fno-omit-frame-pointer
    -fno-sanitize-recover=all
    -g)
  add_compile_options(${SANITIZER_FLAGS})
  add_link_options(-fsanitize=address,undefined)
endif()

option(ENABLE_CUDA "Build the CUDA backend" OFF)
if(ENABLE_CUDA)
  # has to come before add_library, targets pick up the CUDA architectures when they're created
  enable_language(CUDA)
endif()

if(APPLE)
  execute_process(COMMAND brew --prefix libomp
                  OUTPUT_VARIABLE LIBOMP_PREFIX
                  OUTPUT_STRIP_TRAILING_WHITESPACE)
  set(OpenMP_CXX_FLAGS "-Xpreprocessor -fopenmp -I${LIBOMP_PREFIX}/include")
  set(OpenMP_CXX_LIB_NAMES "omp")
  set(OpenMP_omp_LIBRARY "${LIBOMP_PREFIX}/lib/libomp.dylib")
endif()

find_package(OpenMP REQUIRED)

set(HERMES_WARNINGS
  -Wall
  -Wextra
  -Wpedantic
  -Wshadow
  -Wconversion
  -Wsign-conversion
  -Wnull-dereference
  -Wdouble-promotion
  -Wformat=2
  -Wcast-align
  -Wunused
  -Wold-style-cast
  -Woverloaded-virtual
  -Wnon-virtual-dtor)

# create tensor library
add_library(hermes
  # Public API
  include/hermes/Tensor.h
  include/hermes/ops.h
  include/hermes/kernels.h
  include/hermes/model.h
  include/hermes/KVCache.h
  include/hermes/DeviceType.h

  # Core
  src/Tensor.cpp
  src/ops.cpp
  src/model.cpp
  src/KVCache.cpp
  src/internal/utils.h
  src/internal/utils.cpp

  # Storage + allocators
  src/internal/Storage.h
  src/internal/Storage.cpp
  src/internal/Allocator.h
  src/internal/Allocator.cpp
  src/internal/CPUAllocator.h
  src/internal/CPUAllocator.cpp

  # Backends
  src/internal/Backend.h
  src/internal/Backend.cpp
  src/internal/CPUBackend.cpp

  # CPU implementations
  src/internal/cpu_kernels.h
  src/internal/cpu_kernels.cpp
  src/internal/cpu_binary_ops.cpp
)
target_include_directories(hermes
  PUBLIC include
  PRIVATE src
)
# nvcc's generated code is noisy under these, so skip them for .cu files
target_compile_options(hermes PRIVATE "$<$<NOT:$<COMPILE_LANGUAGE:CUDA>>:${HERMES_WARNINGS}>")
target_link_libraries(hermes PRIVATE OpenMP::OpenMP_CXX)

# Metal (Apple only)
if(APPLE)
  enable_language(OBJCXX)
  target_sources(hermes PRIVATE
    src/internal/MetalAllocator.mm
    src/internal/MetalBackend.mm
  )
  # ARC for Objective-C++ files; __bridge casts are C-style by necessity
  target_compile_options(hermes PRIVATE
    $<$<COMPILE_LANGUAGE:OBJCXX>:-fobjc-arc>
    $<$<COMPILE_LANGUAGE:OBJCXX>:-Wno-old-style-cast>
  )
  # PUBLIC so executables linking the static library also link the frameworks
  target_link_libraries(hermes PUBLIC
    "-framework Metal"
    "-framework MetalPerformanceShaders"
    "-framework Foundation"
  )
endif()

# CUDA (opt in with -DENABLE_CUDA=ON)
if(ENABLE_CUDA)
  find_package(CUDAToolkit REQUIRED)
  target_sources(hermes PRIVATE
    src/internal/CUDAAllocator.cpp
    src/internal/CUDABackend.cpp
    src/internal/cuda_kernels.cu
  )
  target_compile_definitions(hermes PRIVATE ENABLE_CUDA)
  # allows __device__ lambdas
  target_compile_options(hermes PRIVATE $<$<COMPILE_LANGUAGE:CUDA>:--extended-lambda>)
  target_link_libraries(hermes PRIVATE CUDA::cudart)
endif()

# Download GTest
include(FetchContent)
FetchContent_Declare(
  googletest
  URL https://github.com/google/googletest/archive/03597a01ee50ed33e9dfd640b249b4be3799d395.zip
)
FetchContent_MakeAvailable(googletest)

# Testing
enable_testing()

add_executable(
  hermes_test
  tests/tensor_test.cpp
  tests/binary_ops_test.cpp
  tests/kernels_test.cpp
  tests/test_utils.h
  tests/model_test.cpp
  tests/kvcache_test.cpp
)
if(ENABLE_CUDA)
  target_sources(hermes_test PRIVATE tests/cuda_kernels_test.cpp)
  target_include_directories(hermes_test PRIVATE src) # for internal/cuda_kernels.h
  target_link_libraries(hermes_test CUDA::cudart)
endif()
target_link_libraries(
  hermes_test
  GTest::gtest_main
  hermes
)
target_compile_definitions(hermes_test PRIVATE TENSOR_DIR="${CMAKE_CURRENT_SOURCE_DIR}/tests/data/")
target_compile_options(hermes_test PRIVATE ${HERMES_WARNINGS})

add_executable(
  generate
  run_gpt2.cpp
)
target_link_libraries(
  generate
  hermes
)
target_compile_options(generate PRIVATE ${HERMES_WARNINGS})

# keeps the model loaded for frontend/server.py
add_executable(
  serve
  serve.cpp
)
target_link_libraries(
  serve
  hermes
)
target_compile_options(serve PRIVATE ${HERMES_WARNINGS})

include(GoogleTest)
gtest_discover_tests(hermes_test)
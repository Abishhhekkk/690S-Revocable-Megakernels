cmake_minimum_required(VERSION 3.18)

if(NOT DEFINED CMAKE_CUDA_ARCHITECTURES)
    set(CMAKE_CUDA_ARCHITECTURES 80)
endif()

project(RevocableMegakernels LANGUAGES CXX CUDA)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

set(CMAKE_CUDA_STANDARD 17)
set(CMAKE_CUDA_STANDARD_REQUIRED ON)

option(ENABLE_TASK_LOG "Record per-task execution logs" ON)

add_executable(toy_megakernel
    src/main.cu
)

target_include_directories(toy_megakernel PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}/include
)

if(ENABLE_TASK_LOG)
    target_compile_definitions(toy_megakernel PRIVATE ENABLE_TASK_LOG)
endif()

set_target_properties(toy_megakernel PROPERTIES
    CUDA_SEPARABLE_COMPILATION ON
)

if(ENABLE_TASK_LOG)
    add_executable(toy_partial_yield src/partial_yield_test.cu)
    target_include_directories(toy_partial_yield PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/include)
    target_compile_definitions(toy_partial_yield PRIVATE ENABLE_TASK_LOG)
    set_target_properties(toy_partial_yield PROPERTIES CUDA_SEPARABLE_COMPILATION ON)

    add_executable(toy_partial_yield_b2 src/partial_yield_test.cu)
    target_include_directories(toy_partial_yield_b2 PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/include)
    target_compile_definitions(toy_partial_yield_b2 PRIVATE
        ENABLE_TASK_LOG B2_INJECTION WATCHDOG_TIMEOUT_NS=300000000ULL)
    set_target_properties(toy_partial_yield_b2 PROPERTIES CUDA_SEPARABLE_COMPILATION ON)
endif()

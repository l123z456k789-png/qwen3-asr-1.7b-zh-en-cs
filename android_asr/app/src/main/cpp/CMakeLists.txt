cmake_minimum_required(VERSION 3.22)
project(qwen3asr_native LANGUAGES C CXX)

set(CMAKE_C_STANDARD 11)
set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_POSITION_INDEPENDENT_CODE ON)

if(NOT DEFINED LLAMA_CPP_DIR)
    set(LLAMA_CPP_DIR "${CMAKE_CURRENT_LIST_DIR}/../../../../../.work/tools/llama.cpp")
endif()
get_filename_component(LLAMA_CPP_DIR "${LLAMA_CPP_DIR}" ABSOLUTE)
if(NOT EXISTS "${LLAMA_CPP_DIR}/CMakeLists.txt")
    message(FATAL_ERROR "llama.cpp source not found at: ${LLAMA_CPP_DIR}")
endif()
message(STATUS "Using llama.cpp source: ${LLAMA_CPP_DIR}")

# Static, self-contained, zero-network configuration for Android arm64-v8a
set(BUILD_SHARED_LIBS OFF CACHE BOOL "" FORCE)
set(GGML_STATIC ON CACHE BOOL "" FORCE)
set(GGML_BACKEND_DL OFF CACHE BOOL "" FORCE)
set(GGML_OPENMP OFF CACHE BOOL "" FORCE)
set(GGML_CPU_KLEIDIAI OFF CACHE BOOL "" FORCE)
set(GGML_LLAMAFILE OFF CACHE BOOL "" FORCE)
set(GGML_NATIVE OFF CACHE BOOL "" FORCE)
set(GGML_CCACHE OFF CACHE BOOL "" FORCE)
set(GGML_CPU_REPACK ON CACHE BOOL "" FORCE)

if(ANDROID_ABI STREQUAL "arm64-v8a")
    set(GGML_SYSTEM_ARCH "ARM" CACHE STRING "" FORCE)
    # Snapdragon 8 Elite (Oryon v2): ARMv8.2+ with NEON, dotprod, FP16 vector arithmetic, and i8mm
    set(GGML_CPU_ARM_ARCH "armv8.2-a+dotprod+fp16+i8mm" CACHE STRING "" FORCE)
endif()

set(LLAMA_BUILD_COMMON OFF CACHE BOOL "" FORCE)
set(LLAMA_BUILD_TOOLS OFF CACHE BOOL "" FORCE)
set(LLAMA_BUILD_TESTS OFF CACHE BOOL "" FORCE)
set(LLAMA_BUILD_EXAMPLES OFF CACHE BOOL "" FORCE)
set(LLAMA_BUILD_SERVER OFF CACHE BOOL "" FORCE)
set(LLAMA_BUILD_APP OFF CACHE BOOL "" FORCE)
set(LLAMA_BUILD_UI OFF CACHE BOOL "" FORCE)
set(LLAMA_USE_PREBUILT_UI OFF CACHE BOOL "" FORCE)
set(LLAMA_CONNECT OFF CACHE BOOL "" FORCE)
set(LLAMA_BUILD_MTMD ON CACHE BOOL "" FORCE)
set(LLAMA_SUBPROCESS OFF CACHE BOOL "" FORCE)
set(LLAMA_OPENSSL OFF CACHE BOOL "" FORCE)
set(LLAMA_TOOLS_INSTALL OFF CACHE BOOL "" FORCE)
set(LLAMA_TESTS_INSTALL OFF CACHE BOOL "" FORCE)
set(MTMD_VIDEO OFF CACHE BOOL "" FORCE)

add_subdirectory("${LLAMA_CPP_DIR}" "${CMAKE_CURRENT_BINARY_DIR}/llama.cpp")

set(QWEN3ASR_INCLUDES
    "${LLAMA_CPP_DIR}/include"
    "${LLAMA_CPP_DIR}/ggml/include"
    "${LLAMA_CPP_DIR}/tools/mtmd"
    "${CMAKE_CURRENT_LIST_DIR}"
)

# JNI shared library for the Android APK
add_library(qwen3asr_jni SHARED
    asr_engine.cpp
    asr_jni.cpp
)
target_include_directories(qwen3asr_jni PRIVATE ${QWEN3ASR_INCLUDES})
target_compile_options(qwen3asr_jni PRIVATE -O3 -fvisibility=hidden -Wall -Wextra -Wno-unused-parameter)
target_link_options(qwen3asr_jni PRIVATE
    -Wl,-z,max-page-size=16384
    -Wl,-z,common-page-size=16384
    -Wl,--exclude-libs,ALL
)
target_link_libraries(qwen3asr_jni PRIVATE mtmd llama ggml log android)

# Optional native CLI for direct adb shell thread/latency benchmarking on device
option(BUILD_QWEN3ASR_CLI "Build standalone arm64 CLI benchmark binary" ON)
if(BUILD_QWEN3ASR_CLI)
    add_executable(qwen3asr_cli_arm64
        asr_engine.cpp
        asr_cli.cpp
    )
    target_include_directories(qwen3asr_cli_arm64 PRIVATE ${QWEN3ASR_INCLUDES})
    target_compile_options(qwen3asr_cli_arm64 PRIVATE -O3 -Wall -Wextra -Wno-unused-parameter)
    target_link_options(qwen3asr_cli_arm64 PRIVATE -Wl,-z,max-page-size=16384)
    target_link_libraries(qwen3asr_cli_arm64 PRIVATE mtmd llama ggml log)
endif()

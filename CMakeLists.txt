cmake_minimum_required(VERSION 3.20)
project(nimblechonk LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

if(NOT CMAKE_BUILD_TYPE)
    set(CMAKE_BUILD_TYPE Release)
endif()

# Include paths: clean core/ + core/platform/ + handling/ + third_party/ separation
set(NC_INCLUDES
    ${CMAKE_SOURCE_DIR}/core/platform
    ${CMAKE_SOURCE_DIR}/core
    ${CMAKE_SOURCE_DIR}/core/kernels/cpu
    ${CMAKE_SOURCE_DIR}/core/kernels/gpu
    ${CMAKE_SOURCE_DIR}/handling
    ${CMAKE_SOURCE_DIR}/core/prefill
    ${CMAKE_SOURCE_DIR}/third_party
)

# Capture short git commit hash when building inside a git checkout
execute_process(
    COMMAND git rev-parse --short HEAD
    WORKING_DIRECTORY ${CMAKE_SOURCE_DIR}
    OUTPUT_VARIABLE NC_GIT_COMMIT
    OUTPUT_STRIP_TRAILING_WHITESPACE
    ERROR_QUIET
)
if(NOT NC_GIT_COMMIT)
    set(NC_GIT_COMMIT "linux")
endif()

execute_process(
    COMMAND git status --porcelain
    WORKING_DIRECTORY ${CMAKE_SOURCE_DIR}
    OUTPUT_VARIABLE NC_GIT_STATUS
    OUTPUT_STRIP_TRAILING_WHITESPACE
    ERROR_QUIET
)
if(NC_GIT_STATUS)
    set(NC_GIT_DIRTY 1)
else()
    set(NC_GIT_DIRTY 0)
endif()

# Common compiler flags
set(NC_COMMON_FLAGS
    -O3
    -ffp-contract=off
    -Wno-unused-function
    -Wno-unknown-pragmas
    -Wno-sign-compare
    -DNC_COMMIT="${NC_GIT_COMMIT}"
    -DNC_DIRTY=${NC_GIT_DIRTY}
    -DNC_BUILD_TIME="2026-12-30"
    -include ${CMAKE_SOURCE_DIR}/core/platform/crt_compat.h
)

# Apply per-file SIMD flags: cpu/avx2/* -> -march=x86-64-v3, cpu/avxvnni/* -> x86-64-v3 + AVX-VNNI, cpu/avx512/* -> -march=x86-64-v4 + VBMI/VNNI/BF16, else -march=native
function(nc_apply_arch_flags target)
    get_target_property(srcs ${target} SOURCES)
    foreach(src ${srcs})
        get_filename_component(fname "${src}" NAME)
        if(src MATCHES "/avx2/" OR fname MATCHES "_avx2\\.cpp$")
            set_source_files_properties("${src}" PROPERTIES COMPILE_OPTIONS "-march=x86-64-v3")
        elseif(src MATCHES "/avxvnni/")
            set_source_files_properties("${src}" PROPERTIES COMPILE_OPTIONS "-march=x86-64-v3;-mavxvnni")
        elseif(fname MATCHES "bf16_gemm_avx512\\.cpp$")
            set_source_files_properties("${src}" PROPERTIES COMPILE_OPTIONS "-march=x86-64-v4;-mavx512bf16")
        elseif(src MATCHES "/avx512/" OR fname MATCHES "_avx512\\.cpp$")
            set_source_files_properties("${src}" PROPERTIES COMPILE_OPTIONS "-march=x86-64-v4;-mavx512vbmi;-mavx512vnni")
        else()
            set_source_files_properties("${src}" PROPERTIES COMPILE_OPTIONS "-march=native")
        endif()
    endforeach()
endfunction()

# Shared platform library (isolated Linux io_uring/THP/CUDA/NVML/NVRTC dlopen shim)
add_library(nc_platform STATIC
    core/platform/win_compat.cpp
)
target_include_directories(nc_platform PUBLIC ${NC_INCLUDES})
target_compile_options(nc_platform PRIVATE ${NC_COMMON_FLAGS})
nc_apply_arch_flags(nc_platform)
target_link_libraries(nc_platform PUBLIC pthread dl uring)

# Core library sources
file(GLOB NC_CORE_SRCS CONFIGURE_DEPENDS
    core/common/*.cpp
    core/load/*.cpp
    core/kernels/gpu/*.cpp
    core/kernels/gpu/blackwell/*.cpp
    core/kernels/gpu/ada/*.cpp
    core/kernels/gpu/ampere/*.cpp
    core/kernels/cpu/*.cpp
    core/kernels/cpu/avx512/*.cpp
    core/kernels/cpu/avxvnni/*.cpp
    core/kernels/cpu/avx2/*.cpp
    core/expfile/*.cpp
    core/tier/*.cpp
    core/prefill/*.cpp
    core/spec/*.cpp
    core/vision/*.cpp
    core/engine/*.cpp
)

add_library(nc_core STATIC ${NC_CORE_SRCS})
target_include_directories(nc_core PUBLIC ${NC_INCLUDES})
target_compile_options(nc_core PRIVATE ${NC_COMMON_FLAGS})
nc_apply_arch_flags(nc_core)
target_link_libraries(nc_core PUBLIC nc_platform png jpeg webp)

# Handling library sources (excluding cli/main.cpp)
set(NC_HANDLING_SRCS
    handling/config/yaml_config.cpp
    handling/radix/radix_cache.cpp
    handling/tokenizer/tekken.cpp
    handling/tokenizer/chat.cpp
    handling/telemetry/reporter.cpp
    handling/update/updater.cpp
    handling/api/telemetry.cpp
    handling/api/http_proto.cpp
    handling/api/runtime.cpp
    handling/api/http_server.cpp
)

add_library(nc_handling STATIC ${NC_HANDLING_SRCS})
target_include_directories(nc_handling PUBLIC ${NC_INCLUDES})
target_compile_options(nc_handling PRIVATE ${NC_COMMON_FLAGS})
nc_apply_arch_flags(nc_handling)
target_link_libraries(nc_handling PUBLIC nc_core)

# Main executable: nimblechonk
add_executable(nimblechonk handling/cli/main.cpp)
target_include_directories(nimblechonk PRIVATE ${NC_INCLUDES})
target_compile_options(nimblechonk PRIVATE ${NC_COMMON_FLAGS})
nc_apply_arch_flags(nimblechonk)
target_link_libraries(nimblechonk PRIVATE nc_handling)

# Tools
add_executable(xf_expfile tools/xf_expfile.cpp)
target_include_directories(xf_expfile PRIVATE ${NC_INCLUDES})
target_compile_options(xf_expfile PRIVATE ${NC_COMMON_FLAGS})
nc_apply_arch_flags(xf_expfile)
target_link_libraries(xf_expfile PRIVATE nc_core)

add_executable(xf_expfile2 tools/xf_expfile2.cpp)
target_include_directories(xf_expfile2 PRIVATE ${NC_INCLUDES})
target_compile_options(xf_expfile2 PRIVATE ${NC_COMMON_FLAGS})
nc_apply_arch_flags(xf_expfile2)
target_link_libraries(xf_expfile2 PRIVATE nc_core)

add_executable(ncx_stream_pack tools/ncx_stream_pack.cpp)
target_include_directories(ncx_stream_pack PRIVATE ${NC_INCLUDES})
target_compile_options(ncx_stream_pack PRIVATE ${NC_COMMON_FLAGS})
nc_apply_arch_flags(ncx_stream_pack)
target_link_libraries(ncx_stream_pack PRIVATE nc_core)

add_executable(bench_dflash2 tools/bench_dflash2.cpp)
target_include_directories(bench_dflash2 PRIVATE ${NC_INCLUDES})
target_compile_options(bench_dflash2 PRIVATE ${NC_COMMON_FLAGS})
nc_apply_arch_flags(bench_dflash2)
target_link_libraries(bench_dflash2 PRIVATE nc_handling)

# Linux io_uring + O_DIRECT + IOCP unit test
add_executable(t_linux_uring tests/t_linux_uring.cpp)
target_include_directories(t_linux_uring PRIVATE ${NC_INCLUDES})
target_compile_options(t_linux_uring PRIVATE ${NC_COMMON_FLAGS})
nc_apply_arch_flags(t_linux_uring)
target_link_libraries(t_linux_uring PRIVATE nc_platform)

# Compact expert kernels (AVX2 / AVX-VNNI / AVX-512) against the scalar canonical evaluator
add_executable(t_compact tests/t_compact.cpp)
target_include_directories(t_compact PRIVATE ${NC_INCLUDES})
target_compile_options(t_compact PRIVATE ${NC_COMMON_FLAGS})
nc_apply_arch_flags(t_compact)
target_link_libraries(t_compact PRIVATE nc_core)

# GPU KV window compaction + YAML config unit test
add_executable(t_radix_kv tests/t_radix_kv.cpp)
target_include_directories(t_radix_kv PRIVATE ${NC_INCLUDES})
target_compile_options(t_radix_kv PRIVATE ${NC_COMMON_FLAGS})
nc_apply_arch_flags(t_radix_kv)
target_link_libraries(t_radix_kv PRIVATE nc_handling)

# CPU-only HTTP/JSON/SSE handling layer unit & localhost integration tests
add_executable(t_handling tests/t_handling.cpp)
target_include_directories(t_handling PRIVATE ${NC_INCLUDES})
target_compile_options(t_handling PRIVATE ${NC_COMMON_FLAGS})
nc_apply_arch_flags(t_handling)
target_link_libraries(t_handling PRIVATE nc_handling)

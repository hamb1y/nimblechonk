cmake_minimum_required(VERSION 3.20)
project(nimblechonk LANGUAGES CXX)
string(TIMESTAMP NC_BUILD_DATE "%Y-%m-%d" UTC)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

if(NOT CMAKE_BUILD_TYPE AND NOT CMAKE_CONFIGURATION_TYPES)
    set(CMAKE_BUILD_TYPE Release)
endif()

# Include paths: clean core/ + handling/ + third_party/ separation
set(NC_INCLUDES
    ${CMAKE_SOURCE_DIR}/core
    ${CMAKE_SOURCE_DIR}/core/kernels/cpu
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
    set(NC_GIT_COMMIT "${CMAKE_SYSTEM_NAME}")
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

if(MSVC)
    set(NC_COMMON_FLAGS /utf-8 /EHsc /fp:precise /Zc:__cplusplus /bigobj)
    if(CMAKE_CXX_COMPILER_ID MATCHES "Clang")
        list(APPEND NC_COMMON_FLAGS /clang:-ffp-contract=off)
    endif()
else()
    set(NC_COMMON_FLAGS -O3 -ffp-contract=off -Wno-unused-function -Wno-unknown-pragmas -Wno-sign-compare)
endif()

# Keep AVX-512 out of baseline code on Windows, including when built on an AVX-512 host.
function(nc_apply_arch_flags target)
    get_target_property(srcs ${target} SOURCES)
    foreach(src IN LISTS srcs)
        if(src MATCHES "/avx512/|_avx512[.]cpp$")
            set(arch /arch:AVX512)
            if(src MATCHES "bf16_gemm_avx512[.]cpp$")
                set(flags -march=x86-64-v4 -mavx512bf16)
            else()
                set(flags -march=x86-64-v4 -mavx512vbmi -mavx512vnni)
            endif()
        else()
            set(arch /arch:AVX2)
            if(src MATCHES "/avxvnni/")
                set(flags -march=x86-64-v3 -mavxvnni)
            elseif(WIN32 OR src MATCHES "/avx2/|_avx2[.]cpp$")
                set(flags -march=x86-64-v3)
            else()
                set(flags -march=native)
            endif()
        endif()
        if(MSVC AND CMAKE_CXX_COMPILER_ID MATCHES "Clang")
            list(TRANSFORM flags PREPEND "/clang:")
        elseif(MSVC)
            set(flags ${arch})
        endif()
        set_source_files_properties("${src}" PROPERTIES COMPILE_OPTIONS "${flags}")
    endforeach()
endfunction()

# Cross-platform OS handler (explicit Linux vs Win32 backends)
if(WIN32)
    set(NC_PLATFORM_SRCS
        core/platform/win32/io_win32.cpp
        core/platform/win32/mem_win32.cpp
        core/platform/win32/cpu_win32.cpp
        core/platform/win32/dl_win32.cpp
        core/platform/win32/fs_win32.cpp
    )
else()
    set(NC_PLATFORM_SRCS
        core/platform/linux/io_linux.cpp
        core/platform/linux/mem_linux.cpp
        core/platform/linux/cpu_linux.cpp
        core/platform/linux/dl_linux.cpp
        core/platform/linux/fs_linux.cpp
    )
endif()

add_library(nc_platform STATIC ${NC_PLATFORM_SRCS})
target_include_directories(nc_platform PUBLIC ${NC_INCLUDES})
target_compile_definitions(nc_platform PUBLIC
    NC_COMMIT="${NC_GIT_COMMIT}" NC_DIRTY=${NC_GIT_DIRTY} NC_BUILD_TIME="${NC_BUILD_DATE}")
target_compile_options(nc_platform PRIVATE ${NC_COMMON_FLAGS})
nc_apply_arch_flags(nc_platform)
if(WIN32)
    if(NOT CMAKE_SIZEOF_VOID_P EQUAL 8)
        message(FATAL_ERROR "Windows requires an x64 toolchain")
    endif()
    target_compile_definitions(nc_platform PUBLIC
        WIN32_LEAN_AND_MEAN NOMINMAX _CRT_SECURE_NO_WARNINGS _WIN32_WINNT=0x0A00)
    target_link_libraries(nc_platform PUBLIC bcrypt shell32 ws2_32 psapi)
else()
    target_link_libraries(nc_platform PUBLIC pthread dl uring)
endif()

# Core library sources
file(GLOB NC_CORE_SRCS CONFIGURE_DEPENDS
    core/common/*.cpp
    core/load/*.cpp
    core/gpu/*.cpp
    core/gpu/kernels/*.cpp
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
include(cmake/Gpu.cmake)
nc_apply_arch_flags(nc_core)
if(WIN32)
    find_package(PNG REQUIRED)
    find_package(JPEG REQUIRED)
    find_package(WebP CONFIG REQUIRED)
    target_link_libraries(nc_core PUBLIC nc_platform PNG::PNG JPEG::JPEG WebP::webp)
else()
    target_link_libraries(nc_core PUBLIC nc_platform png jpeg webp)
endif()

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

# Direct and batched I/O on Linux and Windows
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

# POSIX tools and tests
if(NOT WIN32)
    # Tools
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

    # GPU KV window compaction + YAML config unit test
    add_executable(t_radix_kv tests/t_radix_kv.cpp)
    target_include_directories(t_radix_kv PRIVATE ${NC_INCLUDES})
    target_compile_options(t_radix_kv PRIVATE ${NC_COMMON_FLAGS})
    nc_apply_arch_flags(t_radix_kv)
    target_link_libraries(t_radix_kv PRIVATE nc_handling)

    # CPU-only HTTP/JSON/SSE handling layer unit & localhost integration tests
    add_executable(t_handling_audit tests/t_handling_audit.cpp)
    target_link_libraries(t_handling_audit PRIVATE nc_handling)

    add_executable(t_handling tests/t_handling.cpp)
    target_include_directories(t_handling PRIVATE ${NC_INCLUDES})
    target_compile_options(t_handling PRIVATE ${NC_COMMON_FLAGS})
    nc_apply_arch_flags(t_handling)
    target_link_libraries(t_handling PRIVATE nc_handling)
endif()

include(CTest)
if(BUILD_TESTING)
    add_test(NAME platform_io COMMAND t_linux_uring)
    add_test(NAME compact_cpu COMMAND t_compact)
    # Explicit hardware test, excluded from offline CTest.
    add_executable(t_gpu_experts tests/t_gpu_experts.cpp)
    target_compile_options(t_gpu_experts PRIVATE ${NC_COMMON_FLAGS})
    nc_apply_arch_flags(t_gpu_experts)
    target_link_libraries(t_gpu_experts PRIVATE nc_core)
    add_executable(t_gpu_backend tests/t_gpu_backend.cpp)
    target_link_libraries(t_gpu_backend PRIVATE nc_core)
    target_compile_options(t_gpu_backend PRIVATE ${NC_COMMON_FLAGS})
    nc_apply_arch_flags(t_gpu_backend)
    add_test(NAME gpu_backend COMMAND t_gpu_backend ${NC_VENDOR})
    add_test(NAME hip_targets COMMAND t_hip_target)
    if(NOT WIN32)
        add_test(NAME handling_unit COMMAND t_handling --no-network)
        add_test(NAME handling_audit COMMAND t_handling_audit)
        add_test(NAME radix_cpu COMMAND t_radix_kv --cpu-only)
        add_test(NAME handling_live COMMAND t_handling)
        set_tests_properties(handling_live PROPERTIES LABELS "network")
    endif()
endif()

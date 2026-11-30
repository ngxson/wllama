cmake_minimum_required(VERSION 3.14)
project("wllama")

option(WLLAMA_TEST_BACKEND "Build wllama with test-backend-ops included" OFF)

set(MTMD_VIDEO OFF CACHE BOOL "" FORCE)

set(CMAKE_THREAD_LIBS_INIT "-lpthread")
set(CMAKE_HAVE_THREADS_LIBRARY 1)
set(CMAKE_USE_WIN32_THREADS_INIT 0)
set(CMAKE_USE_PTHREADS_INIT 1)
set(THREADS_PREFER_PTHREAD_FLAG ON)

set(WLLAMA_COMPILE_OPTIONS
    -O3 -msimd128 -DNDEBUG
    # -flto=full # note: this breaks things, better to disable
    -frtti
    -pthread
    -gsource-map
)
set(WLLAMA_LINK_OPTIONS
    # -flto=full # note: this breaks things, better to disable
    --no-entry
    -sEXPORT_ES6=0
    -sMODULARIZE=0
    -sINITIAL_MEMORY=128MB
    -sSTACK_SIZE=5MB
    -sALLOW_MEMORY_GROWTH=1
    -sFORCE_FILESYSTEM=1
    -sEXPORTED_FUNCTIONS=_main,_wllama_malloc,_wllama_start,_wllama_action,_wllama_exit,_wllama_debug,_wllama_rpc_serve
    -sEXPORTED_RUNTIME_METHODS=ccall,cwrap,HEAPU8,MEMFS,FS,mmapAlloc,ENV,wasmMemory
    -sNO_EXIT_RUNTIME=1
    -sIMPORTED_MEMORY=1
    -sPTHREAD_POOL_SIZE=Module[\"pthreadPoolSize\"]
    -sUSE_PTHREADS=1
    -pthread
    -gsource-map
    --emit-symbol-map
    -Wl,--wrap,fopen
    -Wl,--wrap,fclose
    -Wl,--wrap,fread
    -Wl,--wrap,fseek
    -Wl,--wrap,ftell
    -Wl,--wrap,abort
    -Wl,--wrap,ggml_graph_plan # for test-backend-ops
    -Wl,--wrap,ggml_threadpool_new
    -Wl,--wrap,ggml_threadpool_free
    -Wl,--wrap,mtmd_init_from_file
    -Wl,--wrap,llama_model_load_from_file
    -Wl,--wrap,llama_model_load_from_splits
    -Wl,--wrap,ggml_backend_dev_get_props
    -Wl,--wrap,ggml_backend_dev_host_buffer_type
    -Wl,--wrap,ggml_backend_dev_memory
    -Wl,--wrap,ggml_backend_alloc_ctx_tensors_from_buft_size
    -Wl,--wrap,ggml_backend_sched_reserve_size
)

if (WLLAMA_COMPAT)
    # wasm exception + asyncify needs a patched binaryen (asyncify support for try)
    list(APPEND WLLAMA_COMPILE_OPTIONS
        -fwasm-exceptions
        -pthread
    )
    list(APPEND WLLAMA_LINK_OPTIONS
        -fwasm-exceptions
        -sMAXIMUM_MEMORY=4096MB
        -sASYNCIFY=1
        -sASYNCIFY_ADD=['wllama_start','wllama_action','wllama_rpc_serve']
    )
else()
    # 32-bit memory like compat: about 12% faster on CPU than Memory64
    list(APPEND WLLAMA_COMPILE_OPTIONS
        -fwasm-exceptions
    )
    list(APPEND WLLAMA_LINK_OPTIONS
        -sMAXIMUM_MEMORY=4096MB
        -fwasm-exceptions
        -sJSPI
        -sJSPI_EXPORTS=['wllama_start','wllama_action','wllama_rpc_serve']
    )
endif()

add_compile_options(${WLLAMA_COMPILE_OPTIONS})
add_link_options(${WLLAMA_LINK_OPTIONS})

add_subdirectory(llama.cpp)

# rpc workers: ggml-rpc talks to the wasm instances of other workers (cpp/wllama-rpc-transport.cpp), not to TCP sockets
if (TARGET ggml-rpc)
    set_source_files_properties(${CMAKE_CURRENT_SOURCE_DIR}/llama.cpp/ggml/src/ggml-rpc/transport.cpp
        TARGET_DIRECTORY ggml-rpc
        PROPERTIES HEADER_FILE_ONLY ON)
    target_sources(ggml-rpc PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/cpp/wllama-rpc-transport.cpp)
endif()

if (NOT WLLAMA_COMPAT)
    # relaxed SIMD only for the hand-written ggml kernels; on the whole build, clang also emits relaxed madd/min/max, which give different results on x86 and ARM
    set_source_files_properties(${CMAKE_CURRENT_SOURCE_DIR}/llama.cpp/ggml/src/ggml-cpu/arch/wasm/quants.c
        TARGET_DIRECTORY ggml-cpu
        PROPERTIES COMPILE_OPTIONS -mrelaxed-simd)
endif()

set(LLAMA_INSTALL_VERSION 0.0.${LLAMA_BUILD_NUMBER})
add_subdirectory(llama.cpp/tools/mtmd)

file(GLOB_RECURSE LLAMA_COMMON_SRC
    CONFIGURE_DEPENDS
    llama.cpp/common/*.cpp
    llama.cpp/common/*.h
    llama.cpp/common/*.hpp
    llama.cpp/common/jinja/*.cpp
    llama.cpp/common/jinja/*.h
)

list(REMOVE_ITEM LLAMA_COMMON_SRC
    ${CMAKE_CURRENT_SOURCE_DIR}/llama.cpp/common/arg.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/llama.cpp/common/console.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/llama.cpp/common/debug.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/llama.cpp/common/hf-cache.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/llama.cpp/common/log.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/llama.cpp/common/preset.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/llama.cpp/common/download.cpp
)

set(LLAMA_SERVER_SRC llama.cpp/tools/server/server-context.cpp
    llama.cpp/tools/server/server-task.cpp
    llama.cpp/tools/server/server-chat.cpp
    llama.cpp/tools/server/server-common.cpp
    llama.cpp/tools/server/server-decision.cpp
    llama.cpp/tools/server/server-schema.cpp
    llama.cpp/tools/server/server-slot-sched.cpp
    llama.cpp/tools/server/server-stream.cpp
    llama.cpp/vendor/cpp-httplib/httplib.cpp
)

set(WLLAMA_SRC ${LLAMA_COMMON_SRC} ${LLAMA_SERVER_SRC}
    cpp/wllama.cpp
    cpp/wllama-patch.cpp
    cpp/glue.hpp
    llama.cpp/include/llama.h)

if(WLLAMA_TEST_BACKEND)
    message(WARNING "Building wllama with test-backend-ops included")
    set(TEST_BACKEND_OPS_SRC ${CMAKE_CURRENT_BINARY_DIR}/test-backend-ops.cpp)
    file(READ ${CMAKE_CURRENT_SOURCE_DIR}/llama.cpp/tests/test-backend-ops.cpp TEST_BACKEND_OPS_CONTENT)
    string(REPLACE "int main(" "int main_test_backend_ops(" TEST_BACKEND_OPS_CONTENT "${TEST_BACKEND_OPS_CONTENT}")
    file(WRITE ${TEST_BACKEND_OPS_SRC} "${TEST_BACKEND_OPS_CONTENT}")
    list(APPEND WLLAMA_SRC ${TEST_BACKEND_OPS_SRC})
    add_compile_definitions(WLLAMA_TEST_BACKEND)
endif()

include_directories(${CMAKE_CURRENT_SOURCE_DIR}/cpp)
include_directories(${CMAKE_CURRENT_SOURCE_DIR}/llama.cpp/include)
include_directories(${CMAKE_CURRENT_SOURCE_DIR}/llama.cpp/common)
include_directories(${CMAKE_CURRENT_SOURCE_DIR}/llama.cpp/vendor)
include_directories(${CMAKE_CURRENT_SOURCE_DIR}/llama.cpp/tools/server)
include_directories(${CMAKE_CURRENT_SOURCE_DIR}/llama.cpp/tools/mtmd)

add_executable(wllama ${WLLAMA_SRC})

# must match LIBLLAMA_VERSION in scripts/build_worker.sh
execute_process(COMMAND git rev-list --count HEAD
    WORKING_DIRECTORY ${CMAKE_CURRENT_SOURCE_DIR}/llama.cpp
    OUTPUT_VARIABLE LIBLLAMA_BUILD_NUMBER OUTPUT_STRIP_TRAILING_WHITESPACE
    COMMAND_ERROR_IS_FATAL ANY)
execute_process(COMMAND git rev-parse --short=7 HEAD
    WORKING_DIRECTORY ${CMAKE_CURRENT_SOURCE_DIR}/llama.cpp
    OUTPUT_VARIABLE LIBLLAMA_COMMIT OUTPUT_STRIP_TRAILING_WHITESPACE
    COMMAND_ERROR_IS_FATAL ANY)
set_source_files_properties(cpp/wllama.cpp PROPERTIES
    COMPILE_DEFINITIONS "LIBLLAMA_VERSION=\"b${LIBLLAMA_BUILD_NUMBER}-${LIBLLAMA_COMMIT}\"")
target_link_libraries(wllama PRIVATE ggml llama mtmd ${CMAKE_THREAD_LIBS_INIT})

# optimize for size outside of ggml: the hot path is in the ggml kernels, they keep -O3
target_compile_options(llama PRIVATE -Os)
target_compile_options(mtmd PRIVATE -Os)
target_compile_options(wllama PRIVATE -Os)
# samplers loop over the whole vocab on each token
set_source_files_properties(llama.cpp/src/llama-sampler.cpp TARGET_DIRECTORY llama PROPERTIES COMPILE_OPTIONS -O3)
set_source_files_properties(llama.cpp/common/sampling.cpp PROPERTIES COMPILE_OPTIONS -O3)
# image resize
set_source_files_properties(llama.cpp/tools/mtmd/mtmd-image.cpp TARGET_DIRECTORY mtmd PROPERTIES COMPILE_OPTIONS -O3)

if (GGML_WEBGPU)
    # patches for ggml-webgpu, see "Patches" in README-dev.md
    if (EMDAWNWEBGPU_DIR)
        set(WLLAMA_EMDAWN_PORT ${EMDAWNWEBGPU_DIR}/emdawnwebgpu.port.py)
    else()
        set(WLLAMA_EMDAWN_PORT emdawnwebgpu)
    endif()
    set_source_files_properties(cpp/wllama-patch.cpp PROPERTIES
        COMPILE_OPTIONS "--use-port=${WLLAMA_EMDAWN_PORT}"
        COMPILE_DEFINITIONS WLLAMA_PATCH_WEBGPU)
    target_link_options(wllama PRIVATE
        -Wl,--wrap,wgpuQueueSubmit
        -Wl,--wrap,wgpuQueueOnSubmittedWorkDone
        -Wl,--wrap,wgpuBufferMapAsync
        -Wl,--wrap,wgpuInstanceWaitAny
        -Wl,--wrap,wgpuAdapterGetLimits
    )
endif()

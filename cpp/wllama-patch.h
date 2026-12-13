#pragma once

// state of the patches in wllama-patch.cpp, used by the rest of the glue

#include <cstddef>

struct mtmd_context;

// mtmd context of the server, recorded by __wrap_mtmd_init_from_file
extern mtmd_context *shared_mctx;

// if true, __wrap_ggml_graph_plan runs graphs on 1 thread
extern bool force_single_thread;

// true if model files are read from JS (async file read)
bool wllama_fs_use_async();

// if true, the memory sizes that the fit reads are in KiB instead of bytes, see "Fit on wasm32" in README-dev.md
extern bool wllama_mem_kib;

// memory that the fit can use on WebGPU in KiB, 0 = what the device reports
extern size_t wllama_fit_gpu_mem;

#include <string>
#include <vector>

struct ggml_backend_buffer_type;

// buffer type of the MoE experts read from the model files on demand (moe_disk), it holds no memory
// the MoE cache reads the experts with ggml_backend_tensor_get
ggml_backend_buffer_type *wllama_moe_disk_buft(const std::vector<std::string> &model_paths);

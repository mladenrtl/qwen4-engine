#pragma once

#include "q4e_cache.h"
#include "q4e_gguf.h"
#include "q4e_metal.h"

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

// tokens per prompt chunk with the GPU: q4e_params.gpu_chunk, from 64 to Q4E_GPU_CHUNK_MAX (the size of the per-chunk arrays);
// a larger chunk reads each expert from the SSD for more tokens, so prompts get faster, but its buffers come out of the expert
// cache, so generation gets a little slower (TASKS.md 4.3)
#define Q4E_GPU_CHUNK_DEFAULT 1024
#define Q4E_GPU_CHUNK_MAX     2048

typedef struct {
    uint64_t     mem_limit;       // hard cap for the whole process, bytes
    uint64_t     runtime_reserve; // kept free of weights: attention cache, layer state, scratch
    int          n_io_threads;
    bool         wire;            // wire the dense weights and the expert cache
    bool         gpu;             // long prompts on the GPU (Metal), if there is one
    int          gpu_chunk;       // tokens per prompt chunk with the GPU, 64 .. Q4E_GPU_CHUNK_MAX
    const char * trace_path;      // expert request trace, or NULL
} q4e_params;

typedef struct {
    q4e_gguf *      gguf;     // body: dense weights and experts
    q4e_gguf *      gguf_ple; // Engram table
    const uint8_t * map;      // whole body file; only the dense tensors are touched
    size_t          map_size;
    int             fd_dio;     // body, direct I/O
    int             fd_ple_dio; // Engram, direct I/O

    uint32_t n_layer; // with the MTP block
    uint32_t n_embd;
    uint32_t n_expert;
    uint32_t n_expert_used;

    const q4e_tensor * token_embd;
    const q4e_tensor * ple;

    q4e_cache * cache;
    q4e_metal * gpu;         // NULL: everything on the CPU
    bool        gpu_experts; // the expert cache is shared with the GPU too
    int         gpu_chunk;   // tokens per prompt chunk with the GPU (0 without one)
    uint64_t    dense_bytes; // wired
    uint64_t    runtime_reserve;
} q4e_model;

q4e_params q4e_params_default(void);

// the runtime reserve that a context of n_ctx tokens needs; a smaller reserve leaves more memory for the expert cache
uint64_t q4e_reserve_for_ctx(int n_ctx);

// ple_path may be NULL: then the name of the second split is derived from path
q4e_model * q4e_model_open(const char * path, const char * ple_path, const q4e_params * params, char * err, size_t err_size);
void        q4e_model_close(q4e_model * m);

// a dense tensor of the body and its data; NULL if missing
const q4e_tensor * q4e_model_tensor(const q4e_model * m, const char * name);
const void *       q4e_model_data(const q4e_model * m, const q4e_tensor * t);

// reads one row (dims[0] values) of the token embedding or the Engram table from the disk and decodes it
bool q4e_model_read_row(const q4e_model * m, const q4e_tensor * t, uint64_t row, float * dst);

#pragma once

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

// GGUF value types
enum {
    Q4E_KV_U8, Q4E_KV_I8, Q4E_KV_U16, Q4E_KV_I16, Q4E_KV_U32, Q4E_KV_I32, Q4E_KV_F32,
    Q4E_KV_BOOL, Q4E_KV_STR, Q4E_KV_ARR, Q4E_KV_U64, Q4E_KV_I64, Q4E_KV_F64,
    Q4E_KV_COUNT,
};

// ggml tensor types used by Qwen4 files
enum {
    Q4E_T_F32 = 0, Q4E_T_F16 = 1, Q4E_T_Q8_0 = 8, Q4E_T_Q4_K = 12, Q4E_T_Q5_K = 13,
    Q4E_T_Q6_K = 14, Q4E_T_IQ4_NL = 20, Q4E_T_IQ4_XS = 23, Q4E_T_BF16 = 30,
};

typedef struct {
    char *          key;
    uint32_t        type;
    uint32_t        arr_type;  // element type if type is Q4E_KV_ARR
    uint64_t        arr_count;
    const uint8_t * data;      // value bytes in the mapped file; for strings: u64 length, then bytes
} q4e_kv;

typedef struct {
    char *   name;
    uint32_t n_dims;
    uint64_t dims[4];
    uint32_t type;
    uint64_t offset; // from the start of the file
    uint64_t size;   // bytes
} q4e_tensor;

typedef struct {
    int             fd;
    const uint8_t * map; // header only; tensor data is read with pread
    size_t          map_size;
    uint64_t        file_size;
    uint64_t        data_offset;
    uint64_t        n_kv;
    uint64_t        n_tensors;
    q4e_kv *        kv;
    q4e_tensor *    tensors;
} q4e_gguf;

// returns NULL and writes a message to err on failure
q4e_gguf * q4e_gguf_open(const char * path, char * err, size_t err_size);
void       q4e_gguf_close(q4e_gguf * g);

const q4e_kv *     q4e_gguf_find_kv(const q4e_gguf * g, const char * key);
const q4e_tensor * q4e_gguf_find_tensor(const q4e_gguf * g, const char * name);

// scalar getters convert any integer type; they return false if the key is missing or not a number
bool q4e_kv_u64(const q4e_kv * kv, uint64_t * out);
bool q4e_kv_f64(const q4e_kv * kv, double * out);
// element i of a numeric array
bool q4e_kv_arr_u64(const q4e_kv * kv, uint64_t i, uint64_t * out);
// string value, not NUL-terminated
const char * q4e_kv_str(const q4e_kv * kv, uint64_t * len);

const char * q4e_type_name(uint32_t type);
// bytes of n elements of a type, 0 if the type is unknown
uint64_t q4e_type_bytes(uint32_t type, uint64_t n_elements);

#pragma once

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

// the GPU, for the matrix products of long prompts; memory is shared with the CPU, so host memory is used in place
typedef struct q4e_metal q4e_metal;

// NULL if there is no usable GPU, or the engine was built without Metal (make METAL=0); err says why
q4e_metal * q4e_metal_create(char * err, size_t err_size);
void        q4e_metal_free(q4e_metal * g);

// makes host memory usable by the GPU without a copy; every pointer given to q4e_metal_matmul must lie in a registered
// range; the range is widened to whole pages, and must stay mapped until q4e_metal_free
bool q4e_metal_register(q4e_metal * g, const void * ptr, size_t len);
// releases a range registered with the same ptr and len; call it before the memory is freed
bool q4e_metal_unregister(q4e_metal * g, const void * ptr, size_t len);

// the weight types with a GPU kernel: Q8_0, Q4_K, Q5_K, IQ4_XS, BF16, F16, F32
bool q4e_metal_supports(uint32_t type);

// y[t * y_stride + r] = dot(row r of w, x + t * x_stride) for r < n_rows, t < n_in; n_cols must be a multiple of 32
// weights and inputs are rounded to half precision, the sums are float; an input row with values above 2^14 is first scaled
// by a power of two, so large inputs do not overflow; n_in is at most 4096; waits for the result
bool q4e_metal_matmul(q4e_metal * g, uint32_t type, const void * w, int n_cols, int n_rows, int n_in, const float * x, size_t x_stride,
                      float * y, size_t y_stride);

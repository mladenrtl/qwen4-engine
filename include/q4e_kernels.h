#pragma once

#include <stdbool.h>
#include <stdint.h>

// an input vector as int8 with one scale per 256 values, shared by all rows of a matvec
// with fine set, a second int8 vector holds the rounding rest of the first: about 15 bits in all, for twice the work
typedef struct q4e_xq {
    int             n;
    int             n_max;
    int8_t *        q;
    float *         scale; // per 256 values
    int16_t *       bsums; // sums of q per 32 values, for the min term of Q4_K and Q5_K
    float *         xmin;  // the sums of the input per 32 values, as float, for q4e_matmul
    bool            fine;
    struct q4e_xq * lo;    // the rest, same layout
} q4e_xq;

bool q4e_xq_init(q4e_xq * xq, int n_max);
void q4e_xq_free(q4e_xq * xq);
// n must be a multiple of 256
void q4e_xq_set(q4e_xq * xq, const float * x, int n);

// F32, F16 and BF16 weights take the float input x; all other types take xq
bool q4e_type_is_float(uint32_t type);

// y[r] = dot(row r of w, x) for rows [row0, row1), so that callers can split the rows over threads
// w is the tensor data, n_cols values per row; returns false if the type is not supported
bool q4e_matvec(uint32_t type, const void * w, int n_cols, int row0, int row1, const float * x, const q4e_xq * xq, float * y);

// the same products for n_in inputs at once: y[t][r] = dot(row r of w, input t), for rows [row0, row1)
// a row is decoded once and used for all inputs, so this is faster than n_in calls of q4e_matvec
// x holds the float inputs (F32, F16, BF16 weights), xq the quantized ones (all other types)
bool q4e_matmul(uint32_t type, const void * w, int n_cols, int row0, int row1, int n_in, const float * const * x, const q4e_xq * const * xq,
                float * const * y);

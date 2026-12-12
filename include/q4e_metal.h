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

// the weight types with a GPU kernel: Q8_0, Q4_K, Q5_K, Q6_K, IQ4_XS, BF16, F16, F32
bool q4e_metal_supports(uint32_t type);

// y[t * y_stride + r] = dot(row r of w, x + t * x_stride) for r < n_rows, t < n_in; n_cols must be a multiple of 32
// weights and inputs are rounded to half precision, the sums are float; an input row with values above 2^14 is first scaled
// by a power of two, so large inputs do not overflow; n_in is at most 4096; waits for the result
bool q4e_metal_matmul(q4e_metal * g, uint32_t type, const void * w, int n_cols, int n_rows, int n_in, const float * x, size_t x_stride,
                      float * y, size_t y_stride);

// one expert of a layer for q4e_metal_moe: its gate, up and down weights as byte offsets from w, and its pairs
typedef struct {
    uint64_t w_off[3];
    int32_t  first; // pairs first .. first + count - 1, in the pair order of idx
    int32_t  count;
} q4e_metal_expert;

// the experts of one layer for a chunk of T tokens, on the GPU:
//   gate[p] = W_gate(e) x[tok(p)], up[p] = W_up(e) x[tok(p)], gate[p] = silu(gate[p]) * up[p], out[slot(p)] = W_down(e) gate[p]
// for every pair p of every expert e in table; idx holds three arrays of n_pairs: tok(p), p itself, and slot(p) (the output row,
// t * n_used + k); type[3] are the weight types of gate, up and down; x has rows of n_embd floats, gate and up rows of n_ff,
// out rows of n_embd; w, table, idx, x, gate, up and out must lie in registered memory; max_count is the most pairs of one
// expert; with wait false the work is committed and the call returns at once (see q4e_metal_wait)
bool q4e_metal_moe(q4e_metal * g, const uint32_t type[3], const void * w, int n_embd, int n_ff, const q4e_metal_expert * table, int n_exp,
                   int max_count, const int32_t * idx, int n_pairs, const float * x, int T, float * gate, float * up, float * out, bool wait);

// waits for the work q4e_metal_moe committed without waiting; true if there was none or it succeeded
bool q4e_metal_wait(q4e_metal * g);

// the Gated DeltaNet recurrence of one layer for T tokens, in float: per value head h a ds x ds state (state, [n_heads][ds][ds],
// updated in place), per token M = decay M, delta = (v - M k) beta, M += delta k^T, y = M q / sqrt(ds); x holds per token q and k
// of the k_heads key heads (head h uses key head h % k_heads) and then v of the value heads; bg holds per token beta[h] and,
// from index 128, the log of the decay; all four must lie in registered memory; ds must be 128 (else false); waits for the result
bool q4e_metal_gdn(q4e_metal * g, float * state, int n_heads, int k_heads, int ds, int T, const float * x, size_t x_stride, const float * bg,
                   size_t bg_stride, float * y, size_t y_stride);

// attention of T tokens over the cache, for heads of d_head = 256 with 8 query heads per key head (else false): token t
// (position pos0 + t) reads the positions sel[t * sel_w + j] for j < cnt[t], or all positions 0 .. pos0 + t if cnt[t] is 0;
// the query of head h is at q + t * q_stride + h * q_head, its output goes to o + t * o_stride + h * d_head; kc and vc are
// the keys and values in half precision, rows of n_head_kv * d_head; queries (scaled by 1 / sqrt(d_head)) and the
// softmax weights are rounded to half, the sums are float; all buffers must lie in registered memory; waits for the result
bool q4e_metal_attn(q4e_metal * g, int n_head, int n_head_kv, int d_head, int T, int pos0, const float * q, size_t q_stride, size_t q_head,
                    const void * kc, const void * vc, const int32_t * sel, int sel_w, const int32_t * cnt, float * o, size_t o_stride);

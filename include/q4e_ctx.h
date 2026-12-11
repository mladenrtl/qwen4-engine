#pragma once

#include "q4e_model.h"

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>
#include <stdio.h>

typedef struct {
    int  n_ctx;     // max tokens of the sequence
    int  n_threads;
    bool exact;     // debug: decode the weights to float for every product; slow, no input rounding
    bool fine;      // inputs of the quantized products with about 15 bits instead of 8, see q4e_xq
} q4e_ctx_params;

// called with intermediate values, named like the graph tensors of llama.cpp; layer is -1 outside the layers
typedef void (*q4e_tap_fn)(void * user_data, const char * name, int layer, const float * data, int n);

typedef struct q4e_ctx q4e_ctx;

q4e_ctx_params q4e_ctx_params_default(void);

// the state of one sequence; its memory must fit in the runtime reserve of the model
q4e_ctx * q4e_ctx_create(q4e_model * m, const q4e_ctx_params * params, char * err, size_t err_size);
void      q4e_ctx_free(q4e_ctx * c);
void      q4e_ctx_set_tap(q4e_ctx * c, q4e_tap_fn fn, void * user_data);

// appends one token to the sequence and computes the logits of the next one
bool          q4e_eval(q4e_ctx * c, int32_t token);
// appends n tokens, processed in chunks, and computes the logits after the last one; much faster than n calls of q4e_eval
bool          q4e_eval_batch(q4e_ctx * c, const int32_t * tokens, int n);
// forgets the sequence: the next token is the first one again
void          q4e_ctx_reset(q4e_ctx * c);
const float * q4e_logits(const q4e_ctx * c);
int           q4e_n_vocab(const q4e_ctx * c);
int           q4e_n_past(const q4e_ctx * c);
uint64_t      q4e_ctx_bytes(const q4e_ctx * c);
// tokens per chunk of a prompt: 512 with the GPU, 32 without; a slice of this size is one chunk, a shorter piece (before a
// snapshot point, at the end) a smaller one, on the GPU from 16 tokens
int           q4e_ctx_chunk(const q4e_ctx * c);
// whether long prompt chunks run on the GPU (false with --no-gpu, in exact mode, or if the GPU could not be used)
bool          q4e_ctx_gpu(const q4e_ctx * c);

// the state of the sequence (its n_past tokens, recurrent states, attention cache and logits), to resume it later
// without evaluating the tokens again; a state is read back only by a context of the same model and the same input mode
// whose n_ctx holds its tokens. Both return false on any error; after a failed read the context is reset.
// where the time of q4e_eval / q4e_eval_batch went, in nanoseconds of wall time since the last reset; the phases
// (embed .. head) do not overlap and add up to about wall; matmul overlaps them: all time in matrix products
typedef struct {
    uint64_t tokens, wall;
    uint64_t embed, ple, hc;
    uint64_t gdn_proj, gdn_rec;              // Gated DeltaNet layers: projections, and conv + recurrence + norm
    uint64_t attn_proj, attn_sel, attn_core; // attention layers: projections, sparse block selection, attention itself
    uint64_t router, expert_wait, expert_compute, shared;
    uint64_t head;
    uint64_t matmul;
} q4e_profile;

void q4e_ctx_profile(const q4e_ctx * c, q4e_profile * out);
void q4e_ctx_profile_reset(q4e_ctx * c);

bool q4e_ctx_write(const q4e_ctx * c, FILE * f);
bool q4e_ctx_read(q4e_ctx * c, FILE * f);
const int32_t * q4e_ctx_tokens(const q4e_ctx * c);

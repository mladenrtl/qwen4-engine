#pragma once

#include <stdint.h>

typedef struct {
    float    temp;             // 0 or less: always the most likely token
    int      top_k;
    float    top_p;
    float    min_p;
    float    presence_penalty; // subtracted from the logit of every token seen in the last penalty_last_n tokens
    int      penalty_last_n;
    uint64_t seed;
} q4e_sample_params;

// the settings recommended for the model without thinking
q4e_sample_params q4e_sample_params_default(void);

// picks the next token: penalty, top-k, top-p, min-p, temperature, then a random draw
// last holds the n_last most recent tokens; rng is the state of the generator, updated on every call
int32_t q4e_sample(const float * logits, int n_vocab, const q4e_sample_params * params, const int32_t * last, int n_last, uint64_t * rng);

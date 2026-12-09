#include "q4e_sample.h"

#include <math.h>
#include <stdlib.h>

#define MAX_K 256

q4e_sample_params q4e_sample_params_default(void) {
    return (q4e_sample_params) {
        .temp             = 0.7f,
        .top_k            = 20,
        .top_p            = 0.8f,
        .min_p            = 0.0f,
        .presence_penalty = 1.5f,
        .penalty_last_n   = 64,
        .seed             = 0,
    };
}

static double next_uniform(uint64_t * s) {
    // xorshift64*; a zero state would stay zero
    uint64_t x = *s ? *s : 0x9E3779B97F4A7C15ull;
    x ^= x >> 12;
    x ^= x << 25;
    x ^= x >> 27;
    *s = x;
    return (double) ((x * 0x2545F4914F6CDD1Dull) >> 11) / 9007199254740992.0;
}

int32_t q4e_sample(const float * logits, int n_vocab, const q4e_sample_params * p, const int32_t * last, int n_last, uint64_t * rng) {
    int k_max = p->temp <= 0 ? 1 : p->top_k <= 0 || p->top_k > MAX_K ? MAX_K : p->top_k;
    if (k_max > n_vocab) {
        k_max = n_vocab;
    }
    const int n_pen = p->presence_penalty != 0 ? (n_last < p->penalty_last_n ? n_last : p->penalty_last_n) : 0;

    // the k_max largest logits after the penalty, largest first
    int32_t ids[MAX_K];
    float   val[MAX_K];
    int     k = 0;
    for (int v = 0; v < n_vocab; v++) {
        float x = logits[v];
        if (k == k_max && x <= val[k - 1] ) {
            continue;
        }
        for (int i = 0; i < n_pen; i++) {
            if (last[n_last - 1 - i] == v) {
                x -= p->presence_penalty;
                break;
            }
        }
        if (k == k_max && x <= val[k - 1]) {
            continue;
        }
        int pos = k < k_max ? k++ : k - 1;
        while (pos > 0 && val[pos - 1] < x) {
            val[pos] = val[pos - 1];
            ids[pos] = ids[pos - 1];
            pos--;
        }
        val[pos] = x;
        ids[pos] = v;
    }
    if (k <= 1 || p->temp <= 0) {
        return ids[0];
    }

    // top-p and min-p on the probabilities at temperature 1
    double prob[MAX_K], sum = 0;
    for (int i = 0; i < k; i++) {
        prob[i] = exp((double) val[i] - val[0]);
        sum    += prob[i];
    }
    int    n   = k;
    double cum = 0;
    if (p->top_p < 1.0f) {
        for (int i = 0; i < k; i++) {
            cum += prob[i] / sum;
            if (cum >= p->top_p) {
                n = i + 1;
                break;
            }
        }
    }
    if (p->min_p > 0) {
        while (n > 1 && prob[n - 1] < (double) p->min_p * prob[0]) {
            n--;
        }
    }

    sum = 0;
    for (int i = 0; i < n; i++) {
        prob[i] = exp(((double) val[i] - val[0]) / p->temp);
        sum    += prob[i];
    }
    double r = next_uniform(rng) * sum;
    for (int i = 0; i < n; i++) {
        r -= prob[i];
        if (r <= 0) {
            return ids[i];
        }
    }
    return ids[n - 1];
}

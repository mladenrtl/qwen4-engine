#include "q4e_ctx.h"

#include "q4e_kernels.h"
#include "q4e_metal.h"
#include "q4e_pool.h"
#include "q4e_quant.h"

#include <arm_neon.h>
#include <math.h>
#include <stdatomic.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

#define MAX_HC      8
#define MAX_PLE     32
#define MAX_USED    16
#define MAX_COLS    8192
#ifndef MAX_BATCH
#define MAX_BATCH 32 // tokens per chunk of a prompt on the CPU
#endif
#define MAX_CHUNK Q4E_GPU_CHUNK_MAX // most tokens per chunk with the GPU (the chunk is m->gpu_chunk): nearly every expert of a layer is used once per chunk
_Static_assert(MAX_BATCH <= MAX_CHUNK, "the per-chunk arrays are sized MAX_CHUNK, so MAX_BATCH must not be larger");
#ifndef GPU_MIN
#define GPU_MIN 16 // matrix products with fewer inputs stay on the CPU (from 16 tokens the GPU is faster: TASKS.md 4.2)
#endif
#define MAX_GBUF    24 // buffers of a context shared with the GPU
#define BIG         16384
#define SMALL       256

// a weight matrix: rows of cols values
typedef struct {
    uint32_t     type;
    const void * data;
    int          rows;
    int          cols;
} wt;

typedef struct {
    bool recr; // Gated DeltaNet layer, else attention
    bool ple;

    wt hc_attn_norm, hc_attn_down, hc_attn_up;
    wt hc_ffn_norm, hc_ffn_down, hc_ffn_up;

    wt qkv_gate, beta_alpha, conv1d, ssm_dt, ssm_a, ssm_norm, ssm_out;
    wt attn_q, attn_k, attn_v, attn_o, attn_q_norm, attn_k_norm;
    wt idx_k, idx_q, idx_k_norm, idx_q_norm;
    wt gate_inp, gate_inp_shexp, sh_gate, sh_up, sh_down;
    wt ple_key, ple_value, ple_norm_key, ple_norm_query, ple_norm_conv;
    float * ple_conv1d; // decoded, [kernel] per channel

    float * gdn_state; // [v_heads][d_state rows][d_state]
    float * conv_hist; // [kernel - 1][channels], oldest first
    float * ple_hist;  // [(kernel - 1) * ngram][hc * n_embd], oldest first
    // the attention cache is kept as 16-bit floats
    float16_t * kv_k;     // [n_ctx][n_head_kv * d_head]
    float16_t * kv_v;
    float16_t * idx_raw;  // [n_ctx][idx_dim] indexer key of every token
    float16_t * idx_pool; // [n_ctx / kpool][idx_dim] one key per complete block of kpool tokens
} layer_t;

// scratch of one thread for the experts of a chunk
typedef struct {
    float * gate; // [chunk][n_ff]
    float * up;
    q4e_xq  xq[MAX_CHUNK]; // the inputs of the down projections
} expert_scratch;

struct q4e_ctx {
    q4e_model *    m;
    q4e_pool *     pool;
    q4e_ctx_params params;
    q4e_tap_fn     tap;
    void *         tap_ud;
    uint64_t       bytes;

    int   n_layer; // without the MTP block
    int   n_embd, hc, hc_dim;
    int   n_head, n_head_kv, d_head, n_rot;
    int   d_state, k_heads, v_heads, conv_k, conv_ch;
    int   n_expert, n_used, n_ff;
    int   idx_heads, idx_dim, idx_top_k, kpool;
    int   n_vocab;
    float eps, freq_base;

    int      ple_n_heads, ple_dim, ple_ngram, ple_per_gram, ple_conv_k;
    int64_t  ple_eos;
    uint64_t ple_mult[8];
    uint64_t ple_off[MAX_PLE], ple_vocab[MAX_PLE];

    layer_t * layers;
    wt        head_norm, head_down, head_up, output;

    int       n_past;
    int32_t * tokens;

    // the chunk in work: T tokens from position pos0
    int pos0;
    int T;

    // scratch, one row per token of the chunk
    float *   res;        // [hc_dim] the residual streams
    float *   xn;         // [hc_dim]
    float *   gate;       // [hc_dim]
    float *   mixed;      // [n_embd] input of a block
    float *   blk;        // [n_embd] output of a block
    float *   big;        // [BIG]
    float *   big2;       // [BIG]
    float *   small;      // [SMALL]
    float *   exy;        // [n_used][n_embd] outputs of the experts of the token
    int32_t * sel;        // [chunk][sel_w] the tokens the attention reads, when not all; shared with the GPU
    int32_t * n_sel;      // [chunk], in the same buffer after sel
    int       sel_w;      // row length of c->sel: the most tokens a selection holds
    q4e_xq    xq[MAX_CHUNK];

    // per chunk, too large for the stack
    int32_t *  r_ids;    // [chunk][MAX_USED] experts of each token
    float *    r_w;      // [chunk][MAX_USED] their weights
    int16_t *  pair_t;   // [chunk * MAX_USED] token of a (token, expert) pair, grouped by expert
    int16_t *  pair_k;   // its place among the experts of the token
    uint64_t * ple_rows; // [chunk][MAX_PLE]
    float *    inject;   // [chunk][MAX_HC]

    q4e_metal * gpu;   // NULL: all on the CPU
    int         chunk; // tokens per chunk of a prompt
    float *     gdn_block; // the recurrent states of all DeltaNet layers, shared with the GPU
    float16_t * kv_block;  // the attention caches of all attention layers, shared with the GPU

    // experts on the GPU (with a GPU only): per (token, expert) pair its gate and up rows, three index arrays (token, pair,
    // output row), and the table of the experts of the layer in work
    float *            moe_g;   // [chunk * n_used][n_ff]
    float *            moe_u;
    int32_t *          moe_idx; // [3][chunk * n_used]
    q4e_metal_expert * moe_tab; // [256]
    void *      gbuf[MAX_GBUF]; // buffers shared with the GPU, unregistered before they are freed
    size_t      gbytes[MAX_GBUF];
    int         n_gbuf;

    float *          scores;     // [n_threads][n_ctx]
    float *          pool_score; // [n_ctx / kpool], twice
    float *          logits;
    expert_scratch * ex;         // [n_threads]
    int              n_threads;

    q4e_profile prof;
};

static inline uint64_t tnow(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC_RAW, &ts);
    return (uint64_t) ts.tv_sec * 1000000000ull + (uint64_t) ts.tv_nsec;
}

q4e_ctx_params q4e_ctx_params_default(void) {
    return (q4e_ctx_params) { .n_ctx = 4096, .n_threads = 6, .exact = false, .fine = true };
}

//
// small vector ops
//

static inline float dotf(const float * a, const float * b, int n) {
    float32x4_t s0 = vdupq_n_f32(0), s1 = s0;
    int         i  = 0;
    for (; i + 8 <= n; i += 8) {
        s0 = vfmaq_f32(s0, vld1q_f32(a + i), vld1q_f32(b + i));
        s1 = vfmaq_f32(s1, vld1q_f32(a + i + 4), vld1q_f32(b + i + 4));
    }
    float s = vaddvq_f32(vaddq_f32(s0, s1));
    for (; i < n; i++) {
        s += a[i] * b[i];
    }
    return s;
}

static inline void axpy(float * y, float a, const float * x, int n) {
    int i = 0;
    for (; i + 4 <= n; i += 4) {
        vst1q_f32(y + i, vfmaq_n_f32(vld1q_f32(y + i), vld1q_f32(x + i), a));
    }
    for (; i < n; i++) {
        y[i] += a * x[i];
    }
}

// the same with one side in 16-bit floats; n is a multiple of 8
static inline float dotf_h(const float * a, const float16_t * b, int n) {
    float32x4_t s0 = vdupq_n_f32(0), s1 = s0;
    for (int i = 0; i < n; i += 8) {
        const float16x8_t h = vld1q_f16(b + i);
        s0 = vfmaq_f32(s0, vld1q_f32(a + i), vcvt_f32_f16(vget_low_f16(h)));
        s1 = vfmaq_f32(s1, vld1q_f32(a + i + 4), vcvt_f32_f16(vget_high_f16(h)));
    }
    return vaddvq_f32(vaddq_f32(s0, s1));
}

static inline void axpy_h(float * y, float a, const float16_t * x, int n) {
    for (int i = 0; i < n; i += 8) {
        const float16x8_t h = vld1q_f16(x + i);
        vst1q_f32(y + i, vfmaq_n_f32(vld1q_f32(y + i), vcvt_f32_f16(vget_low_f16(h)), a));
        vst1q_f32(y + i + 4, vfmaq_n_f32(vld1q_f32(y + i + 4), vcvt_f32_f16(vget_high_f16(h)), a));
    }
}

static inline void to_half(float16_t * dst, const float * src, int n) {
    for (int i = 0; i < n; i += 4) {
        vst1_f16(dst + i, vcvt_f16_f32(vld1q_f32(src + i)));
    }
}

static inline float sigmoidf(float x) {
    return 1.0f / (1.0f + expf(-x));
}

static inline float siluf(float x) {
    return x / (1.0f + expf(-x));
}

static inline float softplusf(float x) {
    return x > 20.0f ? x : log1pf(expf(x));
}

// y = x / sqrt(mean(x^2) + eps) * w
static void rms_norm(const float * x, const float * w, float * y, int n, float eps) {
    double sum = 0;
    for (int i = 0; i < n; i++) {
        sum += (double) (x[i] * x[i]);
    }
    const float scale = 1.0f / sqrtf((float) (sum / n) + eps);
    for (int i = 0; i < n; i++) {
        y[i] = x[i] * scale * (w ? w[i] : 1.0f);
    }
}

// x / sqrt(sum(x^2) + eps)
static void l2_norm(float * x, int n, float eps) {
    double sum = 0;
    for (int i = 0; i < n; i++) {
        sum += (double) (x[i] * x[i]);
    }
    const float scale = 1.0f / sqrtf((float) (sum / n) + eps / (float) n) / sqrtf((float) n);
    for (int i = 0; i < n; i++) {
        x[i] *= scale;
    }
}

// rotates pair (x[k], x[k + n_rot/2]) by pos * freq_base^(-2k/n_rot)
static void rope(float * x, int pos, int n_rot, float freq_base) {
    const int   half        = n_rot / 2;
    const float theta_scale = powf(freq_base, -2.0f / (float) n_rot);
    float       theta       = (float) pos;
    for (int k = 0; k < half; k++, theta *= theta_scale) {
        const float c = cosf(theta), s = sinf(theta);
        const float x0 = x[k], x1 = x[k + half];
        x[k]        = x0 * c - x1 * s;
        x[k + half] = x0 * s + x1 * c;
    }
}

static inline void tap(q4e_ctx * c, const char * name, int layer, const float * data, int n) {
    // taps show the first token of a chunk, so they are for chunks of one token
    if (c->tap && c->T == 1) {
        c->tap(c->tap_ud, name, layer, data, n);
    }
}

//
// matrix times vectors
//

typedef struct {
    const wt *    w;
    const float * x;
    float *       y;
} exact_ctx;

static void exact_rows(uint32_t type, const void * data, int cols, int row0, int row1, const float * x, float * y) {
    float          wf[MAX_COLS];
    const uint64_t row_bytes = q4e_type_bytes(type, (uint64_t) cols);
    for (int r = row0; r < row1; r++) {
        q4e_dequant(type, (const uint8_t *) data + (uint64_t) r * row_bytes, wf, (uint64_t) cols);
        double s = 0;
        for (int i = 0; i < cols; i++) {
            s += (double) wf[i] * x[i];
        }
        y[r] = (float) s;
    }
}

static void exact_task(void * vctx, int begin, int end, int thread) {
    (void) thread;
    exact_ctx * e = vctx;
    exact_rows(e->w->type, e->w->data, e->w->cols, begin, end, e->x, e->y);
}

// y[t] = w x[t] for the T tokens of the chunk, on all threads; x and y are rows of sx and sy floats
static void mvb_(q4e_ctx * c, const wt * w, const float * x, size_t sx, float * y, size_t sy, int T) {
    if (c->gpu && T >= GPU_MIN && q4e_metal_supports(w->type) && w->cols % 32 == 0) {
        if (q4e_metal_matmul(c->gpu, w->type, w->data, w->cols, w->rows, T, x, sx, y, sy)) {
            return;
        }
        static bool warned = false;
        if (!warned) {
            fprintf(stderr, "q4e: a GPU matrix product failed, it runs on the CPU\n");
            warned = true;
        }
    }
    const float *  px[MAX_CHUNK];
    const q4e_xq * pq[MAX_CHUNK];
    float *        py[MAX_CHUNK];
    for (int t = 0; t < T; t++) {
        px[t] = x + (size_t) t * sx;
        py[t] = y + (size_t) t * sy;
        pq[t] = &c->xq[t];
    }
    if (c->params.exact) {
        for (int t = 0; t < T; t++) {
            exact_ctx e = { w, px[t], py[t] };
            q4e_pool_run(c->pool, w->rows, 8, exact_task, &e);
        }
    } else if (q4e_type_is_float(w->type)) {
        if (T == 1) {
            q4e_matvec_mt(c->pool, w->type, w->data, w->cols, w->rows, px[0], NULL, py[0]);
        } else {
            q4e_matmul_mt(c->pool, w->type, w->data, w->cols, w->rows, T, px, NULL, py);
        }
    } else {
        for (int t = 0; t < T; t++) {
            q4e_xq_set(&c->xq[t], px[t], w->cols);
        }
        if (T == 1) {
            q4e_matvec_mt(c->pool, w->type, w->data, w->cols, w->rows, NULL, pq[0], py[0]);
        } else {
            q4e_matmul_mt(c->pool, w->type, w->data, w->cols, w->rows, T, NULL, pq, py);
        }
    }
}

static void mvb(q4e_ctx * c, const wt * w, const float * x, size_t sx, float * y, size_t sy, int T) {
    const uint64_t t0 = tnow();
    mvb_(c, w, x, sx, y, sy, T);
    c->prof.matmul += tnow() - t0;
}

//
// hyper-connections: hc residual streams in place of layer norms
//

typedef struct {
    q4e_ctx *     c;
    const float * gamma;  // hc_mix: the norm weights
    const float * inject; // hc_combine: the stream weights
} hc_ctx;

// the per-token loops of the hyper-connections, split over the threads by (token, stream) or (token, block of HC_BLOCK
// values), so that one token (generation) uses every thread too; each value is computed exactly as in one loop
#define HC_BLOCK 256 // a multiple of 4: axpy takes the same vector path on a block as on the whole row

static void hc_norm_task(void * vctx, int begin, int end, int thread) {
    (void) thread;
    const hc_ctx * h  = vctx;
    q4e_ctx *      c  = h->c;
    const int      ne = c->n_embd, hd = c->hc_dim;
    for (int i = begin; i < end; i++) {
        const int t = i / c->hc, s = i % c->hc;
        rms_norm(c->res + (size_t) t * hd + s * ne, h->gamma + s * ne, c->xn + (size_t) t * hd + s * ne, ne, c->eps);
    }
}

static void hc_gate_task(void * vctx, int begin, int end, int thread) {
    (void) thread;
    const hc_ctx * h  = vctx;
    q4e_ctx *      c  = h->c;
    const int      ne = c->n_embd, hc = c->hc, hd = c->hc_dim, nb = (ne + HC_BLOCK - 1) / HC_BLOCK;
    for (int b = begin; b < end; b++) {
        const int     t = b / nb, i0 = (b % nb) * HC_BLOCK, i1 = i0 + HC_BLOCK < ne ? i0 + HC_BLOCK : ne;
        const float * xn = c->xn + (size_t) t * hd, * gate = c->gate + (size_t) t * hd;
        float *       mixed = c->mixed + (size_t) t * ne;
        for (int i = i0; i < i1; i++) {
            float sum = 0;
            for (int s = 0; s < hc; s++) {
                sum += xn[s * ne + i] * sigmoidf(gate[s * ne + i]);
            }
            mixed[i] = sum / (float) hc;
        }
    }
}

static void hc_combine_task(void * vctx, int begin, int end, int thread) {
    (void) thread;
    const hc_ctx * h  = vctx;
    q4e_ctx *      c  = h->c;
    const int      ne = c->n_embd, nb = (ne + HC_BLOCK - 1) / HC_BLOCK;
    for (int b = begin; b < end; b++) {
        const int t = b / (c->hc * nb), s = b / nb % c->hc, i0 = (b % nb) * HC_BLOCK, n = i0 + HC_BLOCK < ne ? HC_BLOCK : ne - i0;
        axpy(c->res + (size_t) t * c->hc_dim + s * ne + i0, 2.0f * sigmoidf(h->inject[t * MAX_HC + s]), c->blk + (size_t) t * ne + i0, n);
    }
}

static int hc_blocks(const q4e_ctx * c) {
    return (c->n_embd + HC_BLOCK - 1) / HC_BLOCK;
}

// mixes the streams of every token into one input in c->mixed; inject [T][MAX_HC] are the scatter weights of the block output, or NULL
static void hc_mix(q4e_ctx * c, const wt * w_norm, const wt * w_down, const wt * w_up, int T, float * inject, int il) {
    const int ne = c->n_embd, hc = c->hc, hd = c->hc_dim;
    hc_ctx    h  = { c, w_norm->data, NULL };
    q4e_pool_run(c->pool, T * c->hc, 1, hc_norm_task, &h);
    tap(c, "hc_norm", il, c->xn, hd);

    // the low-rank rows, then one inject row per stream
    const int n_lo = inject ? w_down->rows - hc : w_down->rows;
    mvb(c, w_down, c->xn, (size_t) hd, c->big, BIG, T);
    for (int t = 0; t < T; t++) {
        float * lo = c->big + (size_t) t * BIG;
        for (int i = 0; i < w_down->rows; i++) {
            lo[i] *= 1.0f / (float) hc;
        }
        if (inject) {
            memcpy(inject + t * MAX_HC, lo + n_lo, sizeof(float) * (size_t) hc);
        }
        for (int i = 0; i < n_lo; i++) {
            lo[i] = siluf(lo[i]);
        }
    }
    if (inject) {
        tap(c, "hc_inject", il, inject, hc);
    }
    mvb(c, w_up, c->big, BIG, c->gate, (size_t) hd, T);
    tap(c, "hc_gate", il, c->gate, hd);

    q4e_pool_run(c->pool, T * hc_blocks(c), 1, hc_gate_task, &h);
    tap(c, "hc_mixed", il, c->mixed, ne);
}

// every stream adds the block output in c->blk, scaled by its own weight
static void hc_combine(q4e_ctx * c, int T, const float * inject, int il) {
    hc_ctx h = { c, NULL, inject };
    q4e_pool_run(c->pool, T * c->hc * hc_blocks(c), 1, hc_combine_task, &h);
    tap(c, "hc_combine", il, c->res, c->hc_dim);
}

//
// Gated DeltaNet
//

typedef struct {
    q4e_ctx * c;
    layer_t * l;
    int       T;
} gdn_ctx;

// one head over the tokens of the chunk, in order: q, k, v are in c->big2, beta and the gate in c->small, the output goes to c->gate
static void gdn_task(void * vctx, int begin, int end, int thread) {
    (void) thread;
    gdn_ctx *   g  = vctx;
    q4e_ctx *   c  = g->c;
    const int   ds = c->d_state, n_k = c->k_heads * ds;
    const float scale = 1.0f / sqrtf((float) ds);
    float       delta[512];
    for (int h = begin; h < end; h++) {
        float * M = g->l->gdn_state + (size_t) h * (size_t) ds * (size_t) ds;
        for (int t = 0; t < g->T; t++) {
            const float * conv = c->big2 + (size_t) t * BIG;
            const float * qd   = conv + (h % c->k_heads) * ds;
            const float * kd   = conv + n_k + (h % c->k_heads) * ds;
            const float * vd   = conv + 2 * n_k + h * ds;
            const float * bg   = c->small + (size_t) t * SMALL;
            const float   beta = bg[h], decay = expf(bg[128 + h]);
            float *       out  = c->gate + (size_t) t * c->hc_dim + h * ds;
            for (int j = 0; j < ds; j++) {
                float * row = M + j * ds;
                for (int i = 0; i < ds; i++) {
                    row[i] *= decay;
                }
                delta[j] = (vd[j] - dotf(row, kd, ds)) * beta;
            }
            for (int j = 0; j < ds; j++) {
                float * row = M + j * ds;
                axpy(row, delta[j], kd, ds);
                out[j] = dotf(row, qd, ds) * scale;
            }
        }
    }
}

// the loops of a DeltaNet layer around the recurrence, split over the threads; each value is computed exactly as in one
// thread: the causal conv by channel (each channel keeps its own history, token after token), the rest by token
static void gdn_conv_task(void * vctx, int begin, int end, int thread) {
    (void) thread;
    gdn_ctx *     g  = vctx;
    q4e_ctx *     c  = g->c;
    layer_t *     l  = g->l;
    const int     ch = c->conv_ch, K = c->conv_k, nh = K - 1;
    const float * cw = l->conv1d.data;
    // a block of neighbouring channels, token after token: each token's inputs are read as one contiguous row (a token's
    // row is BIG floats away from the next, so walking one channel through all tokens would miss the cache every time)
    enum { BLOCK = 256 };
    float hist[16][BLOCK];
    for (int i0 = begin; i0 < end; i0 += BLOCK) {
        const int n = end - i0 < BLOCK ? end - i0 : BLOCK;
        for (int k = 0; k < nh; k++) {
            memcpy(hist[k], l->conv_hist + (size_t) k * ch + i0, sizeof(float) * (size_t) n);
        }
        for (int t = 0; t < g->T; t++) {
            const float * x = c->big + (size_t) t * BIG + i0;
            float *       y = c->big2 + (size_t) t * BIG + i0;
            for (int j = 0; j < n; j++) {
                const float * w   = cw + (size_t) (i0 + j) * K;
                float         sum = 0;
                for (int k = 0; k < nh; k++) {
                    sum += hist[k][j] * w[k];
                }
                y[j] = siluf(sum + x[j] * w[nh]);
            }
            // the history moves on by one
            for (int k = 0; k + 1 < nh; k++) {
                memcpy(hist[k], hist[k + 1], sizeof(float) * (size_t) n);
            }
            memcpy(hist[nh - 1], x, sizeof(float) * (size_t) n);
        }
        for (int k = 0; k < nh; k++) {
            memcpy(l->conv_hist + (size_t) k * ch + i0, hist[k], sizeof(float) * (size_t) n);
        }
    }
}

// per token: beta and the decay from c->blk into c->small, then the L2 norms of q and k in the conv output
static void gdn_prep_task(void * vctx, int begin, int end, int thread) {
    (void) thread;
    gdn_ctx *     g  = vctx;
    q4e_ctx *     c  = g->c;
    const int     ds = c->d_state, n_k = c->k_heads * ds, ne = c->n_embd;
    const float * dt = g->l->ssm_dt.data, * a = g->l->ssm_a.data;
    for (int t = begin; t < end; t++) {
        const float * ba = c->blk + (size_t) t * ne;
        float *       bg = c->small + (size_t) t * SMALL;
        for (int h = 0; h < c->v_heads; h++) {
            bg[h]       = sigmoidf(ba[h]);
            bg[128 + h] = softplusf(ba[c->v_heads + h] + dt[h]) * a[h];
        }
        float * conv = c->big2 + (size_t) t * BIG;
        for (int h = 0; h < c->k_heads; h++) {
            l2_norm(conv + h * ds, ds, c->eps);
            l2_norm(conv + n_k + h * ds, ds, c->eps);
        }
    }
}

// per token: the RMS norm of each head's output, gated by z
static void gdn_post_task(void * vctx, int begin, int end, int thread) {
    (void) thread;
    gdn_ctx *     g  = vctx;
    q4e_ctx *     c  = g->c;
    const int     ds = c->d_state, ch = c->conv_ch;
    const float * nw = g->l->ssm_norm.data;
    for (int t = begin; t < end; t++) {
        float *       attn = c->gate + (size_t) t * c->hc_dim;
        const float * z    = c->big + (size_t) t * BIG + ch;
        for (int h = 0; h < c->v_heads; h++) {
            rms_norm(attn + h * ds, nw, attn + h * ds, ds, c->eps);
            for (int j = 0; j < ds; j++) {
                attn[h * ds + j] *= sigmoidf(z[h * ds + j]);
            }
        }
    }
}

// input c->mixed, output c->blk
static void layer_gdn(q4e_ctx * c, layer_t * l, int T, int il) {
    const int ds = c->d_state, ch = c->conv_ch, n_v = c->v_heads * ds, n_k = c->k_heads * ds, ne = c->n_embd;

    // qkv and z in c->big, beta and alpha in c->blk for a moment
    mvb(c, &l->qkv_gate, c->mixed, (size_t) ne, c->big, BIG, T);
    mvb(c, &l->beta_alpha, c->mixed, (size_t) ne, c->blk, (size_t) ne, T);
    tap(c, "linear_attn_qkv_mixed", il, c->big, ch);
    tap(c, "z", il, c->big + ch, n_v);

    const uint64_t t_rec = tnow();
    gdn_ctx        g     = { c, l, T };
    // causal conv over the last conv_k inputs of each channel, the history moving on by one per token
    q4e_pool_run(c->pool, ch, 256, gdn_conv_task, &g);
    tap(c, "conv_output_silu", il, c->big2, ch);
    q4e_pool_run(c->pool, T, 4, gdn_prep_task, &g);
    tap(c, "beta_sigmoid", il, c->small, c->v_heads);
    tap(c, "gate", il, c->small + 128, c->v_heads);
    tap(c, "q_conv_predelta", il, c->big2, n_k);
    tap(c, "k_conv_predelta", il, c->big2 + n_k, n_k);

    // long chunks: the recurrence on the GPU, one simdgroup per state row (float, a different summation order than the CPU)
    if (!(c->gpu && T >= GPU_MIN &&
          q4e_metal_gdn(c->gpu, l->gdn_state, c->v_heads, c->k_heads, ds, T, c->big2, BIG, c->small, SMALL, c->gate, (size_t) c->hc_dim))) {
        q4e_pool_run(c->pool, c->v_heads, 2, gdn_task, &g);
    }
    tap(c, "attn_output", il, c->gate, n_v);

    q4e_pool_run(c->pool, T, 4, gdn_post_task, &g);
    tap(c, "final_output", il, c->gate, n_v);
    c->prof.gdn_rec += tnow() - t_rec;

    mvb(c, &l->ssm_out, c->gate, (size_t) c->hc_dim, c->blk, (size_t) ne, T);
    tap(c, "linear_attn_out", il, c->blk, ne);
}

//
// attention
//

typedef struct {
    q4e_ctx * c;
    layer_t * l;
} attn_ctx;

// one (token, head) pair: the query is in c->big, the output goes to c->big2
static void attn_task(void * vctx, int begin, int end, int thread) {
    attn_ctx *  a   = vctx;
    q4e_ctx *   c   = a->c;
    const int   dh  = c->d_head, kvw = c->n_head_kv * dh;
    const float kq_scale = 1.0f / sqrtf((float) dh);
    float *     sc  = c->scores + (size_t) thread * (size_t) c->params.n_ctx;
    for (int i = begin; i < end; i++) {
        const int       t    = i / c->n_head, h = i % c->n_head;
        const int       hk   = h / (c->n_head / c->n_head_kv);
        const int       n_kv = c->n_sel[t] > 0 ? c->n_sel[t] : c->pos0 + t + 1;
        const int32_t * sel  = c->n_sel[t] > 0 ? c->sel + (size_t) t * (size_t) c->sel_w : NULL;
        const float *   qh   = c->big + (size_t) t * BIG + h * 2 * dh;
        float           mx   = -INFINITY;
        for (int j = 0; j < n_kv; j++) {
            const int p = sel ? sel[j] : j;
            sc[j] = dotf_h(qh, a->l->kv_k + (size_t) p * (size_t) kvw + hk * dh, dh) * kq_scale;
            mx    = sc[j] > mx ? sc[j] : mx;
        }
        float sum = 0;
        for (int j = 0; j < n_kv; j++) {
            sc[j] = expf(sc[j] - mx);
            sum  += sc[j];
        }
        float * o = c->big2 + (size_t) t * BIG + h * dh;
        memset(o, 0, sizeof(float) * (size_t) dh);
        for (int j = 0; j < n_kv; j++) {
            const int p = sel ? sel[j] : j;
            axpy_h(o, sc[j] / sum, a->l->kv_v + (size_t) p * (size_t) kvw + hk * dh, dh);
        }
    }
}

static int cmp_float_desc(const void * a, const void * b) {
    const float x = *(const float *) a, y = *(const float *) b;
    return x > y ? -1 : x < y ? 1 : 0;
}

// sparse attention: the tokens are grouped in blocks of kpool, each block has one pooled key
// a token reads the best idx_top_k / kpool complete blocks, plus the tokens of its own unfinished block
// sets c->n_sel[t] and the rows of c->sel; n_sel is 0 for a token that reads all tokens before it
static void qsa_select(q4e_ctx * c, layer_t * l, int T, int il) {
    const int dim = c->idx_dim, kp = c->kpool, n_top = c->idx_top_k / kp, ne = c->n_embd;

    // c->gate is free between the mix and the block
    mvb(c, &l->idx_k, c->mixed, (size_t) ne, c->gate, (size_t) c->hc_dim, T);
    tap(c, "indexer_k_raw", il, c->gate, dim);
    for (int t = 0; t < T; t++) {
        to_half(l->idx_raw + (size_t) (c->pos0 + t) * (size_t) dim, c->gate + (size_t) t * c->hc_dim, dim);
    }

    bool need_q = c->tap && T == 1;
    for (int t = 0; t < T; t++) {
        const int pos = c->pos0 + t;
        // this token completes a block: its key is the mean of the raw keys, normed, rotated to its first token
        if ((pos + 1) % kp == 0) {
            const int b = pos / kp;
            float     pool[512];
            memset(pool, 0, sizeof(float) * (size_t) dim);
            for (int k = 0; k < kp; k++) {
                axpy_h(pool, 1.0f / (float) kp, l->idx_raw + (size_t) (b * kp + k) * (size_t) dim, dim);
            }
            rms_norm(pool, l->idx_k_norm.data, pool, dim, c->eps);
            rope(pool, b * kp, c->n_rot, c->freq_base);
            to_half(l->idx_pool + (size_t) b * (size_t) dim, pool, dim);
        }
        c->n_sel[t] = 0;
        need_q      = need_q || (pos + 1) / kp > n_top;
    }
    if (!need_q) {
        return;
    }

    mvb(c, &l->idx_q, c->mixed, (size_t) ne, c->big, BIG, T);
    for (int t = 0; t < T; t++) {
        const int pos = c->pos0 + t, n_blocks = (pos + 1) / kp, n_tail = (pos + 1) % kp;
        float *   q   = c->big + (size_t) t * BIG;
        for (int h = 0; h < c->idx_heads; h++) {
            rms_norm(q + h * dim, l->idx_q_norm.data, q + h * dim, dim, c->eps);
            rope(q + h * dim, pos, c->n_rot, c->freq_base);
        }
        if (t == 0) {
            tap(c, "indexer_q", il, q, c->idx_heads * dim);
        }
        if (n_blocks <= n_top) {
            continue;
        }
        // the score of a block: the rectified dot products of all heads
        float * score = c->pool_score;
        for (int b = 0; b < n_blocks; b++) {
            float sum = 0;
            for (int h = 0; h < c->idx_heads; h++) {
                const float d = dotf_h(q + h * dim, l->idx_pool + (size_t) b * (size_t) dim, dim);
                sum += d > 0 ? d : 0;
            }
            score[b] = sum / sqrtf((float) dim);
        }
        float * sorted = score + c->params.n_ctx / kp + 1;
        memcpy(sorted, score, sizeof(float) * (size_t) n_blocks);
        qsort(sorted, (size_t) n_blocks, sizeof(float), cmp_float_desc);
        const float cut = sorted[n_top - 1];
        int32_t *   sel = c->sel + (size_t) t * (size_t) c->sel_w;
        int         n = 0, n_picked = 0;
        // blocks above the cut, then blocks at the cut until n_top are picked
        for (int pass = 0; pass < 2; pass++) {
            for (int b = 0; b < n_blocks && n_picked < n_top; b++) {
                if (pass == 0 ? score[b] > cut : score[b] == cut) {
                    for (int k = 0; k < kp; k++) {
                        sel[n++] = b * kp + k;
                    }
                    n_picked++;
                }
            }
        }
        for (int k = 0; k < n_tail; k++) {
            sel[n++] = pos - k;
        }
        c->n_sel[t] = n;
    }
}

// input c->mixed, output c->blk
static void layer_attn(q4e_ctx * c, layer_t * l, int T, int il) {
    const int dh = c->d_head, kvw = c->n_head_kv * dh, ne = c->n_embd;

    uint64_t t0 = tnow();
    qsa_select(c, l, T, il);
    c->prof.attn_sel += tnow() - t0;

    // the keys and values of the chunk go straight into the cache; a token only reads up to itself
    // computed in c->xn (free between the mix and the next one): the keys of a token, then its values
    float * kc = c->xn, * vc = c->xn + kvw;
    const size_t hd = (size_t) c->hc_dim;
    mvb(c, &l->attn_q, c->mixed, (size_t) ne, c->big, BIG, T); // [n_head][query | gate]
    mvb(c, &l->attn_k, c->mixed, (size_t) ne, kc, hd, T);
    mvb(c, &l->attn_v, c->mixed, (size_t) ne, vc, hd, T);
    for (int t = 0; t < T; t++) {
        float * q = c->big + (size_t) t * BIG;
        for (int h = 0; h < c->n_head; h++) {
            rms_norm(q + h * 2 * dh, l->attn_q_norm.data, q + h * 2 * dh, dh, c->eps);
            rope(q + h * 2 * dh, c->pos0 + t, c->n_rot, c->freq_base);
        }
        for (int h = 0; h < c->n_head_kv; h++) {
            float * k = kc + (size_t) t * hd + h * dh;
            rms_norm(k, l->attn_k_norm.data, k, dh, c->eps);
            rope(k, c->pos0 + t, c->n_rot, c->freq_base);
        }
        to_half(l->kv_k + (size_t) (c->pos0 + t) * (size_t) kvw, kc + (size_t) t * hd, kvw);
        to_half(l->kv_v + (size_t) (c->pos0 + t) * (size_t) kvw, vc + (size_t) t * hd, kvw);
    }
    tap(c, "Vcur", il, vc, kvw);

    attn_ctx a = { c, l };
    t0         = tnow();
    if (!(c->gpu && T >= GPU_MIN &&
          q4e_metal_attn(c->gpu, c->n_head, c->n_head_kv, dh, T, c->pos0, c->big, BIG, (size_t) (2 * dh), l->kv_k, l->kv_v, c->sel, c->sel_w,
                         c->n_sel, c->big2, BIG))) {
        q4e_pool_run(c->pool, T * c->n_head, 1, attn_task, &a);
    }
    c->prof.attn_core += tnow() - t0;
    tap(c, "attn_pregate", il, c->big2, c->n_head * dh);

    for (int t = 0; t < T; t++) {
        const float * q = c->big + (size_t) t * BIG;
        float *       o = c->big2 + (size_t) t * BIG;
        for (int h = 0; h < c->n_head; h++) {
            for (int i = 0; i < dh; i++) {
                o[h * dh + i] *= sigmoidf(q[h * 2 * dh + dh + i]);
            }
        }
    }
    tap(c, "attn_gated", il, c->big2, c->n_head * dh);

    mvb(c, &l->attn_o, c->big2, BIG, c->blk, (size_t) ne, T);
    tap(c, "attn_output", il, c->blk, ne);
}

//
// mixture-of-experts feed-forward
//

typedef struct {
    q4e_ctx *               c;
    const q4e_cache_layer * info;
    const uint8_t **        slots;
    const int *             start;  // the pairs of expert u are start[u] .. start[u + 1]
    const int16_t *         pair_t; // token of a pair
    const int16_t *         pair_k; // its place among the experts of the token
    const int *             order;  // task i computes expert order[i]
} moe_ctx;

static void swiglu(float * gate, const float * up, int n) {
    for (int i = 0; i < n; i++) {
        gate[i] = siluf(gate[i]) * up[i];
    }
}

// one expert over the tokens that picked it; the outputs go to c->exy
static void moe_task(void * vctx, int begin, int end, int thread) {
    moe_ctx *               m  = vctx;
    q4e_ctx *               c  = m->c;
    expert_scratch *        s  = &c->ex[thread];
    const q4e_cache_layer * l  = m->info;
    const int               ne = c->n_embd, nf = c->n_ff;
    for (int i = begin; i < end; i++) {
        const int       u  = m->order[i];
        const int       n  = m->start[u + 1] - m->start[u];
        const uint8_t * wg = m->slots[u] + l->slot_off[0], * wu = m->slots[u] + l->slot_off[1], * wd = m->slots[u] + l->slot_off[2];
        const float *   px[MAX_CHUNK];
        const float *   ph[MAX_CHUNK];
        const q4e_xq *  pq[MAX_CHUNK];
        const q4e_xq *  pd[MAX_CHUNK];
        float *         pg[MAX_CHUNK];
        float *         pu[MAX_CHUNK];
        float *         po[MAX_CHUNK];
        for (int j = 0; j < n; j++) {
            const int t = m->pair_t[m->start[u] + j], k = m->pair_k[m->start[u] + j];
            px[j] = c->mixed + (size_t) t * ne;
            pq[j] = &c->xq[t];
            pg[j] = s->gate + (size_t) j * nf;
            pu[j] = s->up + (size_t) j * nf;
            ph[j] = pg[j];
            pd[j] = &s->xq[j];
            po[j] = c->exy + ((size_t) t * c->n_used + k) * ne;
        }
        if (c->params.exact) {
            for (int j = 0; j < n; j++) {
                exact_rows(l->type[0], wg, ne, 0, nf, px[j], pg[j]);
                exact_rows(l->type[1], wu, ne, 0, nf, px[j], pu[j]);
                swiglu(pg[j], pu[j], nf);
                exact_rows(l->type[2], wd, nf, 0, ne, pg[j], po[j]);
            }
            continue;
        }
        // the 8-bit forms of the inputs are ready in c->xq
        if (n == 1) {
            q4e_matvec(l->type[0], wg, ne, 0, nf, px[0], pq[0], pg[0]);
            q4e_matvec(l->type[1], wu, ne, 0, nf, px[0], pq[0], pu[0]);
        } else {
            q4e_matmul(l->type[0], wg, ne, 0, nf, n, px, pq, pg);
            q4e_matmul(l->type[1], wu, ne, 0, nf, n, px, pq, pu);
        }
        for (int j = 0; j < n; j++) {
            swiglu(pg[j], pu[j], nf);
            q4e_xq_set(&s->xq[j], pg[j], nf);
        }
        if (n == 1) {
            q4e_matvec(l->type[2], wd, nf, 0, ne, ph[0], pd[0], po[0]);
        } else {
            q4e_matmul(l->type[2], wd, nf, 0, ne, n, ph, pd, po);
        }
    }
}

// one token (generation): its few experts with their rows split over the threads, so that every thread works; one
// expert per thread, as in moe_task, left most of them idle (8 experts on 6 threads is two rounds, the second with one
// expert, and a missing expert ran alone after its read). Each row is computed exactly as in moe_task.
// Three steps: gate and up rows, then SwiGLU and the 8-bit form of its output, then down rows. Expert order[e] uses
// slot slot0 + e of the first thread's scratch.
#define MOE_ROWS 64 // rows per work item

typedef struct {
    moe_ctx * m;
    int       slot0;
    int       step;
} moe_rows_ctx;

static void moe_rows_task(void * vctx, int begin, int end, int thread) {
    (void) thread;
    moe_rows_ctx *          r  = vctx;
    moe_ctx *               m  = r->m;
    q4e_ctx *               c  = m->c;
    const q4e_cache_layer * l  = m->info;
    expert_scratch *        s  = &c->ex[0];
    const int               ne = c->n_embd, nf = c->n_ff;
    const int               ca = (nf + MOE_ROWS - 1) / MOE_ROWS, cd = (ne + MOE_ROWS - 1) / MOE_ROWS;
    for (int i = begin; i < end; i++) {
        const int e  = r->step == 0 ? i / (2 * ca) : r->step == 1 ? i : i / cd;
        const int u  = m->order[e], j = r->slot0 + e;
        float *   g  = s->gate + (size_t) j * nf, * up = s->up + (size_t) j * nf;
        if (r->step == 0) {
            const int part = i % (2 * ca), r0 = (part % ca) * MOE_ROWS, r1 = r0 + MOE_ROWS < nf ? r0 + MOE_ROWS : nf;
            if (part < ca) {
                q4e_matvec(l->type[0], m->slots[u] + l->slot_off[0], ne, r0, r1, c->mixed, &c->xq[0], g);
            } else {
                q4e_matvec(l->type[1], m->slots[u] + l->slot_off[1], ne, r0, r1, c->mixed, &c->xq[0], up);
            }
        } else if (r->step == 1) {
            swiglu(g, up, nf);
            q4e_xq_set(&s->xq[j], g, nf);
        } else {
            const int r0 = (i % cd) * MOE_ROWS, r1 = r0 + MOE_ROWS < ne ? r0 + MOE_ROWS : ne;
            const int k  = m->pair_k[m->start[u]];
            q4e_matvec(l->type[2], m->slots[u] + l->slot_off[2], nf, r0, r1, g, &s->xq[j], c->exy + (size_t) k * ne);
        }
    }
}

static void moe_rows(q4e_ctx * c, moe_ctx * m, int n, int slot0) {
    if (n <= 0) {
        return;
    }
    const int    ca = (c->n_ff + MOE_ROWS - 1) / MOE_ROWS, cd = (c->n_embd + MOE_ROWS - 1) / MOE_ROWS;
    moe_rows_ctx r  = { m, slot0, 0 };
    q4e_pool_run(c->pool, n * 2 * ca, 1, moe_rows_task, &r);
    r.step = 1;
    q4e_pool_run(c->pool, n, 1, moe_rows_task, &r);
    r.step = 2;
    q4e_pool_run(c->pool, n * cd, 1, moe_rows_task, &r);
}

// the GPU form of the experts of a chunk: index arrays and table (experts in the order of order), and the largest pair
// count of the cached experts (order[0 .. n_hit)) and of the others
static void moe_gpu_tables(q4e_ctx * c, int il, int T, const uint8_t * const * slots, const int * start, const int16_t * pair_t,
                           const int16_t * pair_k, const int * order, int n_u, int n_hit, int * max_hit, int * max_rest) {
    const q4e_cache_layer * info = q4e_cache_layer_info(c->m->cache, il);
    const uint8_t *         slab = q4e_cache_slab(c->m->cache);
    const int               np = T * c->n_used;
    for (int p = 0; p < np; p++) {
        c->moe_idx[p]          = pair_t[p];
        c->moe_idx[np + p]     = p;
        c->moe_idx[2 * np + p] = pair_t[p] * c->n_used + pair_k[p];
    }
    *max_hit = *max_rest = 0;
    for (int i = 0; i < n_u; i++) {
        const int          u = order[i], n = start[u + 1] - start[u];
        q4e_metal_expert * e = &c->moe_tab[i];
        for (int part = 0; part < 3; part++) {
            e->w_off[part] = (uint64_t) (slots[u] + info->slot_off[part] - slab);
        }
        e->first = start[u];
        e->count = n;
        int * mx = i < n_hit ? max_hit : max_rest;
        *mx      = n > *mx ? n : *mx;
    }
}

// experts order[i0 .. i1) of the chunk on the GPU, committed without waiting
static bool moe_gpu_submit(q4e_ctx * c, int il, int T, int i0, int i1, int max_count) {
    if (i1 <= i0) {
        return true;
    }
    const q4e_cache_layer * info = q4e_cache_layer_info(c->m->cache, il);
    const uint32_t          type[3] = { info->type[0], info->type[1], info->type[2] };
    return q4e_metal_moe(c->gpu, type, q4e_cache_slab(c->m->cache), c->n_embd, c->n_ff, c->moe_tab + i0, i1 - i0, max_count, c->moe_idx,
                         T * c->n_used, c->mixed, T, c->moe_g, c->moe_u, c->exy, false);
}

// input c->mixed, output c->blk
#define KEEP_TAIL 64 // tokens at the end of a stream-mode chunk whose experts are kept resident (at most 128, the stream threshold)

static bool layer_ffn(q4e_ctx * c, layer_t * l, int T, int il) {
    const uint64_t t_ffn = tnow();
    const int      ne = c->n_embd, nx = c->n_expert, nu = c->n_used;

    // router: softmax over all experts, the top ones renormalized
    mvb(c, &l->gate_inp, c->mixed, (size_t) ne, c->big, BIG, T);
    int32_t (*ids)[MAX_USED] = (int32_t (*)[MAX_USED]) c->r_ids;
    float (*w)[MAX_USED]     = (float (*)[MAX_USED]) c->r_w;
    int     count[256 + 1] = { 0 };
    for (int t = 0; t < T; t++) {
        float * probs = c->big + (size_t) t * BIG;
        float   mx    = -INFINITY, sum = 0, wsum = 0;
        for (int i = 0; i < nx; i++) {
            mx = probs[i] > mx ? probs[i] : mx;
        }
        for (int i = 0; i < nx; i++) {
            probs[i] = expf(probs[i] - mx);
            sum     += probs[i];
        }
        for (int k = 0; k < nu; k++) {
            int best = -1;
            for (int i = 0; i < nx; i++) {
                if (probs[i] >= 0 && (best < 0 || probs[i] > probs[best])) {
                    best = i;
                }
            }
            ids[t][k] = best;
            w[t][k]   = probs[best] / sum;
            wsum     += w[t][k];
            probs[best] = -1;
            count[best]++;
        }
        wsum = wsum < 6.103515625e-5f ? 6.103515625e-5f : wsum;
        for (int k = 0; k < nu; k++) {
            w[t][k] /= wsum;
        }
    }

    // the experts of the chunk, each with the list of its (token, place) pairs
    int32_t uid[256];
    int     index[256], start[256 + 1], fill[256];
    int16_t * pair_t = c->pair_t, * pair_k = c->pair_k;
    int     n_u = 0;
    start[0] = 0;
    for (int e = 0; e < nx; e++) {
        if (count[e] > 0) {
            index[e]       = n_u;
            uid[n_u]       = e;
            fill[n_u]      = start[n_u];
            start[n_u + 1] = start[n_u] + count[e];
            n_u++;
        }
    }
    for (int t = 0; t < T; t++) {
        for (int k = 0; k < nu; k++) {
            const int u = index[ids[t][k]];
            pair_t[fill[u]] = (int16_t) t;
            pair_k[fill[u]] = (int16_t) k;
            fill[u]++;
        }
    }

    // the cached experts and the shared expert are computed while the missing experts are read
    const uint8_t * slots[256];
    bool            fresh[256];
    // a long chunk uses nearly all experts of every layer: the cache streams instead of evicting (TASKS.md 4.2 stage 3)
    const uint64_t read0 = q4e_cache_get_stats(c->m->cache).read_ns;
    if (!q4e_cache_start(c->m->cache, il, uid, n_u, slots, fresh, T >= 128)) {
        return false;
    }
    // q4e_cache_start first waits for the prefetch of this layer (stage 4a): that is SSD wait, not router work
    const uint64_t start_wait = q4e_cache_get_stats(c->m->cache).read_ns - read0;
    c->prof.expert_wait += start_wait;
    int order[256], n_hit = 0;
    for (int u = 0; u < n_u; u++) {
        if (!fresh[u]) {
            order[n_hit++] = u;
        }
    }
    for (int u = 0, k = n_hit; u < n_u; u++) {
        if (fresh[u]) {
            order[k++] = u;
        }
    }
    const uint64_t t_comp = tnow();
    c->prof.router += t_comp - t_ffn - (start_wait < t_comp - t_ffn ? start_wait : t_comp - t_ffn);
    // long chunks: the experts run on the GPU, the cached ones first, committed while the shared expert runs and the others
    // are read; anything the GPU refuses runs on the CPU
    int  max_hit = 0, max_rest = 0;
    bool on_gpu  = c->gpu && c->m->gpu_experts && c->moe_tab && T >= GPU_MIN;
    if (on_gpu) {
        moe_gpu_tables(c, il, T, slots, start, pair_t, pair_k, order, n_u, n_hit, &max_hit, &max_rest);
        on_gpu = moe_gpu_submit(c, il, T, 0, n_hit, max_hit);
    }
    moe_ctx m = { c, q4e_cache_layer_info(c->m->cache, il), slots, start, pair_t, pair_k, order };
    if (!on_gpu) {
        if (!c->params.exact) {
            for (int t = 0; t < T; t++) {
                q4e_xq_set(&c->xq[t], c->mixed + (size_t) t * ne, ne);
            }
        }
        if (T == 1 && !c->params.exact) {
            moe_rows(c, &m, n_hit, 0);
        } else {
            q4e_pool_run(c->pool, n_hit, 1, moe_task, &m);
        }
    }
    const uint64_t t_sh = tnow();
    c->prof.expert_compute += t_sh - t_comp;

    // shared expert with its own gate, one value per token, kept in c->big2 until the routed experts are summed
    mvb(c, &l->sh_gate, c->mixed, (size_t) ne, c->big, BIG, T);
    mvb(c, &l->sh_up, c->mixed, (size_t) ne, c->big2, BIG, T);
    for (int t = 0; t < T; t++) {
        swiglu(c->big + (size_t) t * BIG, c->big2 + (size_t) t * BIG, l->sh_gate.rows);
    }
    mvb(c, &l->sh_down, c->big, BIG, c->big2, BIG, T);
    for (int t = 0; t < T; t++) {
        float *     sh = c->big2 + (size_t) t * BIG;
        const float sg = sigmoidf(dotf(l->gate_inp_shexp.data, c->mixed + (size_t) t * ne, ne));
        for (int i = 0; i < ne; i++) {
            sh[i] *= sg;
        }
        if (t == 0) {
            tap(c, "ffn_shexp_gated", il, sh, ne);
        }
    }
    const uint64_t t_wait = tnow();
    c->prof.shared += t_wait - t_sh;

    if (!q4e_cache_finish(c->m->cache)) {
        // the cached experts may still be running on the GPU: they write c->exy and the pair buffers
        if (on_gpu) {
            q4e_metal_wait(c->gpu);
        }
        return false;
    }
    const uint64_t t_rest = tnow();
    c->prof.expert_wait += t_rest - t_wait;
    if (on_gpu && !(moe_gpu_submit(c, il, T, n_hit, n_u, max_rest) && q4e_metal_wait(c->gpu))) {
        // the GPU refused or failed: all experts again on the CPU
        q4e_metal_wait(c->gpu);
        static bool warned = false;
        if (!warned) {
            fprintf(stderr, "q4e: the experts of a chunk failed on the GPU, they run on the CPU\n");
            warned = true;
        }
        on_gpu = false;
        n_hit  = 0;
    }
    if (!on_gpu && n_hit < n_u) {
        // the shared expert used c->xq for its own inputs
        if (!c->params.exact) {
            for (int t = 0; t < T; t++) {
                q4e_xq_set(&c->xq[t], c->mixed + (size_t) t * ne, ne);
            }
        }
        m.order = order + n_hit;
        if (T == 1 && !c->params.exact) {
            moe_rows(c, &m, n_u - n_hit, n_hit);
        } else {
            q4e_pool_run(c->pool, n_u - n_hit, 1, moe_task, &m);
        }
    }

    for (int t = 0; t < T; t++) {
        float * out = c->blk + (size_t) t * ne;
        memset(out, 0, sizeof(float) * (size_t) ne);
        for (int k = 0; k < nu; k++) {
            axpy(out, w[t][k], c->exy + ((size_t) t * nu + k) * ne, ne);
        }
    }
    tap(c, "ffn_moe_out", il, c->blk, ne);
    for (int t = 0; t < T; t++) {
        axpy(c->blk + (size_t) t * ne, 1.0f, c->big2 + (size_t) t * BIG, ne);
    }
    tap(c, "ffn_out", il, c->blk, ne);
    c->prof.expert_compute += tnow() - t_rest;

    // a long chunk ran in stream mode: the experts its last KEEP_TAIL tokens chose, most chosen first, move from the
    // stream ring into resident slots, so the next tokens (the answer, after the last chunk of a prompt) find them;
    // tails of 16 to 1,024 tokens were measured, 32-64 is best (TASKS.md 4.6)
    if (T >= 128) {
        const uint64_t t_keep = tnow();
        int            cnt[256] = { 0 };
        int32_t        want[256];
        int            n_want = 0;
        for (int t = T - KEEP_TAIL; t < T; t++) {
            for (int k = 0; k < nu; k++) {
                if (cnt[ids[t][k]]++ == 0) {
                    want[n_want++] = ids[t][k];
                }
            }
        }
        // most chosen first (insertion sort, at most 256)
        for (int i = 1; i < n_want; i++) {
            const int32_t x = want[i];
            int           j = i - 1;
            while (j >= 0 && cnt[want[j]] < cnt[x]) {
                want[j + 1] = want[j];
                j--;
            }
            want[j + 1] = x;
        }
        q4e_cache_keep(c->m->cache, il, want, n_want);
        c->prof.expert_compute += tnow() - t_keep;
    }
    return true;
}

//
// rows from the disk: token embeddings and Engram
//

typedef struct {
    q4e_ctx *          c;
    const q4e_tensor * tensor;
    const uint64_t *   rows;
    float *            dst;    // row i goes to dst + (i / per) * stride + (i % per) * dim
    size_t             stride;
    int                per;
    atomic_bool        failed;
} rows_ctx;

static void rows_task(void * vctx, int begin, int end, int thread) {
    (void) thread;
    rows_ctx *   r   = vctx;
    const size_t dim = (size_t) r->tensor->dims[0];
    for (int i = begin; i < end; i++) {
        if (!q4e_model_read_row(r->c->m, r->tensor, r->rows[i], r->dst + (size_t) (i / r->per) * r->stride + (size_t) (i % r->per) * dim)) {
            atomic_store(&r->failed, true);
        }
    }
}

static bool read_rows(q4e_ctx * c, const q4e_tensor * tensor, const uint64_t * rows, int n, float * dst, size_t stride, int per) {
    rows_ctx r = { c, tensor, rows, dst, stride, per, false };
    q4e_pool_run(c->pool, n, 1, rows_task, &r);
    return !atomic_load(&r.failed);
}

// Engram: n-gram hash embeddings read from the disk, added to the residual streams
static bool layer_ple(q4e_ctx * c, layer_t * l, int T, int il) {
    const int ne = c->n_embd, hc = c->hc, hd = c->hc_dim, nh_ple = c->ple_n_heads;

    uint64_t * rows = c->ple_rows;
    for (int t = 0; t < T; t++) {
        // the token and its predecessors; EOS, or the start of the sequence, cuts the window
        const int pos = c->pos0 + t;
        int64_t   win[8];
        bool      cut = false;
        win[0] = c->tokens[pos];
        for (int s = 1; s < c->ple_ngram; s++) {
            const int64_t p = cut || pos - s < 0 ? -1 : c->tokens[pos - s];
            cut    = cut || p < 0 || p == c->ple_eos;
            win[s] = cut ? c->ple_eos : p;
        }
        for (int n = 2; n <= c->ple_ngram; n++) {
            uint64_t mixed = (uint64_t) win[0] * c->ple_mult[0];
            for (int j = 1; j < n; j++) {
                mixed ^= (uint64_t) win[j] * c->ple_mult[j];
            }
            for (int g = 0; g < c->ple_per_gram; g++) {
                const int h = (n - 2) * c->ple_per_gram + g;
                rows[t * nh_ple + h] = mixed % c->ple_vocab[h] + c->ple_off[h];
            }
        }
    }
    if (!read_rows(c, c->m->ple, rows, T * nh_ple, c->big2, BIG, nh_ple)) {
        return false;
    }
    tap(c, "ple_embd", -1, c->big2, nh_ple * c->ple_dim);

    // key [hc][n_embd] in c->big, value [n_embd] in c->blk
    mvb(c, &l->ple_key, c->big2, BIG, c->big, BIG, T);
    mvb(c, &l->ple_value, c->big2, BIG, c->blk, (size_t) ne, T);

    const float * wk = l->ple_norm_key.data, * wq = l->ple_norm_query.data, * wc = l->ple_norm_conv.data;
    const int     K = c->ple_conv_k, dil = c->ple_ngram, nh = (K - 1) * dil;
    for (int t = 0; t < T; t++) {
        float *       key   = c->big + (size_t) t * BIG;
        const float * value = c->blk + (size_t) t * ne;
        float *       res   = c->res + (size_t) t * hd;
        float *       gated = c->gate + (size_t) t * hd;
        float *       norm  = c->xn + (size_t) t * hd;
        float         gate[MAX_HC];
        for (int s = 0; s < hc; s++) {
            rms_norm(key + s * ne, wk + s * ne, key + s * ne, ne, c->eps);
            rms_norm(res + s * ne, wq + s * ne, norm + s * ne, ne, c->eps);
            // per-stream dot product, then a signed square root before the sigmoid
            const float d   = dotf(key + s * ne, norm + s * ne, ne) / sqrtf((float) ne);
            const float mag = sqrtf(fabsf(d) < 1e-6f ? 1e-6f : fabsf(d));
            gate[s] = sigmoidf(d > 0 ? mag : d < 0 ? -mag : 0.0f);
            for (int i = 0; i < ne; i++) {
                gated[s * ne + i] = value[i] * gate[s];
            }
            rms_norm(gated + s * ne, wc + s * ne, norm + s * ne, ne, c->eps);
        }
        if (t == 0) {
            tap(c, "ple_gate", il, gate, hc);
            tap(c, "ple_gated_value", il, gated, hd);
        }

        // depthwise causal conv, dilated by the n-gram size: out[ch] = sum_k w[k] * x[t - (K-1-k)*dil]
        float * conv = key;
        for (int i = 0; i < hd; i++) {
            float sum = l->ple_conv1d[i * K + K - 1] * norm[i];
            for (int k = 0; k < K - 1; k++) {
                sum += l->ple_conv1d[i * K + k] * l->ple_hist[(size_t) (k * dil) * (size_t) hd + i];
            }
            conv[i] = siluf(sum);
        }
        memmove(l->ple_hist, l->ple_hist + hd, sizeof(float) * (size_t) hd * (size_t) (nh - 1));
        memcpy(l->ple_hist + (size_t) (nh - 1) * (size_t) hd, norm, sizeof(float) * (size_t) hd);
        if (t == 0) {
            tap(c, "ple_conv_out", il, conv, hd);
        }
        for (int i = 0; i < hd; i++) {
            res[i] += gated[i] + conv[i];
        }
    }
    return true;
}

//
// setup
//

static bool get_w(q4e_ctx * c, wt * w, const char * fmt, int il, char * err, size_t err_size) {
    char name[128];
    snprintf(name, sizeof(name), fmt, il);
    const q4e_tensor * t = q4e_model_tensor(c->m, name);
    if (!t) {
        snprintf(err, err_size, "missing tensor %s", name);
        return false;
    }
    w->type = t->type;
    w->data = q4e_model_data(c->m, t);
    w->cols = (int) t->dims[0];
    w->rows = (int) (t->dims[1] * t->dims[2] * t->dims[3]);
    return true;
}

static bool kv_u32(q4e_ctx * c, const char * key, int * out) {
    char     name[128];
    uint64_t v;
    snprintf(name, sizeof(name), "qwen4exp.%s", key);
    if (!q4e_kv_u64(q4e_gguf_find_kv(c->m->gguf, name), &v)) {
        return false;
    }
    *out = (int) v;
    return true;
}

static float16_t * alloc_h(q4e_ctx * c, size_t n) {
    float16_t * p = NULL;
    if (posix_memalign((void **) &p, 64, sizeof(float16_t) * n) != 0) {
        return NULL;
    }
    memset(p, 0, sizeof(float16_t) * n);
    c->bytes += sizeof(float16_t) * n;
    return p;
}

static float * alloc_f(q4e_ctx * c, size_t n) {
    float * p = NULL;
    if (posix_memalign((void **) &p, 64, sizeof(float) * n) != 0) {
        return NULL;
    }
    memset(p, 0, sizeof(float) * n);
    c->bytes += sizeof(float) * n;
    return p;
}

// a buffer the GPU may read or write: whole pages, shared without a copy once the context has all its buffers
static float * alloc_g(q4e_ctx * c, size_t n) {
    const size_t bytes = (sizeof(float) * n + 16383) & ~(size_t) 16383;
    float *      p     = NULL;
    if (c->n_gbuf == MAX_GBUF || posix_memalign((void **) &p, 16384, bytes) != 0) {
        return NULL;
    }
    memset(p, 0, bytes);
    c->bytes             += bytes;
    c->gbuf[c->n_gbuf]   = p;
    c->gbytes[c->n_gbuf] = bytes;
    c->n_gbuf++;
    return p;
}

// shares the buffers from alloc_g with the GPU; if one cannot be shared, the context runs on the CPU
static void share_buffers(q4e_ctx * c) {
    for (int i = 0; c->gpu && i < c->n_gbuf; i++) {
        if (!q4e_metal_register(c->gpu, c->gbuf[i], c->gbytes[i])) {
            for (int j = 0; j < i; j++) {
                q4e_metal_unregister(c->gpu, c->gbuf[j], c->gbytes[j]);
            }
            fprintf(stderr, "q4e: cannot share the chunk buffers with the GPU, prompts run on the CPU\n");
            c->gpu   = NULL;
            c->chunk = MAX_BATCH;
        }
    }
}

// the bytes q4e_xq_init allocates for n values: the value and the rest level
static size_t xq_bytes(int n) {
    return 2 * ((size_t) n + sizeof(float) * (size_t) (n / 256 + 1) + (sizeof(int16_t) + sizeof(float)) * (size_t) (n / 32 + 1));
}

q4e_ctx * q4e_ctx_create(q4e_model * m, const q4e_ctx_params * params, char * err, size_t err_size) {
    q4e_ctx * c = calloc(1, sizeof(*c));
    if (!c) {
        return NULL;
    }
    c->m      = m;
    c->params = *params;
    const q4e_gguf * g = m->gguf;

    int    nextn = 0, d_key = 0, n_ff_sh = 0;
    double eps = 0, freq_base = 0;
    bool   ok = kv_u32(c, "attention.head_count", &c->n_head) && kv_u32(c, "attention.head_count_kv", &c->n_head_kv) &&
                kv_u32(c, "attention.key_length", &d_key) && kv_u32(c, "rope.dimension_count", &c->n_rot) &&
                kv_u32(c, "ssm.state_size", &c->d_state) && kv_u32(c, "ssm.group_count", &c->k_heads) &&
                kv_u32(c, "ssm.time_step_rank", &c->v_heads) && kv_u32(c, "ssm.conv_kernel", &c->conv_k) &&
                kv_u32(c, "hyper_connection.count", &c->hc) && kv_u32(c, "expert_feed_forward_length", &c->n_ff) &&
                kv_u32(c, "expert_shared_feed_forward_length", &n_ff_sh) && kv_u32(c, "nextn_predict_layers", &nextn) &&
                kv_u32(c, "ple.ngram_size", &c->ple_ngram) && kv_u32(c, "ple.heads_per_ngram", &c->ple_per_gram) &&
                kv_u32(c, "ple.conv_kernel", &c->ple_conv_k) && kv_u32(c, "embedding_length_per_layer_input", &c->ple_dim) &&
                kv_u32(c, "attention.indexer.head_count", &c->idx_heads) && kv_u32(c, "attention.indexer.key_length", &c->idx_dim) &&
                kv_u32(c, "attention.indexer.top_k", &c->idx_top_k) &&
                q4e_kv_f64(q4e_gguf_find_kv(g, "qwen4exp.attention.layer_norm_rms_epsilon"), &eps) &&
                q4e_kv_f64(q4e_gguf_find_kv(g, "qwen4exp.rope.freq_base"), &freq_base);
    uint64_t eos = 0;
    ok = ok && q4e_kv_u64(q4e_gguf_find_kv(g, "qwen4exp.ple.eos_token_id"), &eos);
    if (!ok) {
        snprintf(err, err_size, "missing model parameters");
        goto fail;
    }
    c->n_layer     = (int) m->n_layer - nextn;
    c->n_embd      = (int) m->n_embd;
    c->hc_dim      = c->hc * c->n_embd;
    c->d_head      = d_key;
    c->conv_ch     = 2 * c->k_heads * c->d_state + c->v_heads * c->d_state;
    c->n_expert    = (int) m->n_expert;
    c->n_used      = (int) m->n_expert_used;
    c->n_vocab     = (int) m->token_embd->dims[1];
    c->eps         = (float) eps;
    c->freq_base   = (float) freq_base;
    c->ple_eos     = (int64_t) eos;
    c->ple_n_heads = (c->ple_ngram - 1) * c->ple_per_gram;
    if (c->hc > MAX_HC || c->n_used > MAX_USED || c->ple_n_heads > MAX_PLE || c->ple_ngram > 8 || c->hc_dim > MAX_COLS ||
        c->d_state > 512 || c->v_heads > 128 || c->conv_k < 2 || c->conv_k > 16 || c->n_ff > MAX_COLS || c->ple_n_heads * c->ple_dim != c->n_embd || c->idx_dim > 512 ||
        c->idx_dim % 8 != 0 || c->d_head % 8 != 0 || 2 * c->n_head_kv * c->d_head > c->hc_dim) {
        snprintf(err, err_size, "model parameters out of range");
        goto fail;
    }
    const q4e_kv * kv_mult = q4e_gguf_find_kv(g, "qwen4exp.ple.layer_multipliers");
    const q4e_kv * kv_off  = q4e_gguf_find_kv(g, "qwen4exp.ple.head_offsets");
    const q4e_kv * kv_voc  = q4e_gguf_find_kv(g, "qwen4exp.ple.head_vocab_sizes");
    const q4e_kv * kv_recr = q4e_gguf_find_kv(g, "qwen4exp.attention.recurrent_layers");
    const q4e_kv * kv_ple  = q4e_gguf_find_kv(g, "qwen4exp.ple.layers");
    for (int i = 0; i < c->ple_ngram; i++) {
        ok = ok && q4e_kv_arr_u64(kv_mult, (uint64_t) i, &c->ple_mult[i]);
    }
    for (int i = 0; i < c->ple_n_heads; i++) {
        ok = ok && q4e_kv_arr_u64(kv_off, (uint64_t) i, &c->ple_off[i]) && q4e_kv_arr_u64(kv_voc, (uint64_t) i, &c->ple_vocab[i]) && c->ple_vocab[i] > 0;
    }
    if (!ok) {
        snprintf(err, err_size, "missing Engram parameters");
        goto fail;
    }

    c->pool   = q4e_pool_create(params->n_threads);
    c->layers = calloc((size_t) c->n_layer, sizeof(layer_t));
    c->tokens = malloc(sizeof(int32_t) * (size_t) params->n_ctx);
    if (!c->pool || !c->layers || !c->tokens) {
        goto fail;
    }

    const size_t kv_row = (size_t) c->n_head_kv * (size_t) c->d_head;
    int          n_recr = 0, n_attn = 0;
    for (int il = 0; il < c->n_layer; il++) {
        layer_t * l = &c->layers[il];
        uint64_t  v = 0;
        if (!q4e_kv_arr_u64(kv_recr, (uint64_t) il, &v)) {
            snprintf(err, err_size, "missing layer types");
            goto fail;
        }
        l->recr = v != 0;
        for (uint64_t i = 0; kv_ple && i < kv_ple->arr_count; i++) {
            l->ple = l->ple || (q4e_kv_arr_u64(kv_ple, i, &v) && (int) v == il);
        }
        ok = get_w(c, &l->hc_attn_norm, "blk.%d.hc_attn_norm.weight", il, err, err_size) &&
             get_w(c, &l->hc_attn_down, "blk.%d.hc_attn_down_inject.weight", il, err, err_size) &&
             get_w(c, &l->hc_attn_up, "blk.%d.hc_attn_up.weight", il, err, err_size) &&
             get_w(c, &l->hc_ffn_norm, "blk.%d.hc_ffn_norm.weight", il, err, err_size) &&
             get_w(c, &l->hc_ffn_down, "blk.%d.hc_ffn_down_inject.weight", il, err, err_size) &&
             get_w(c, &l->hc_ffn_up, "blk.%d.hc_ffn_up.weight", il, err, err_size) &&
             get_w(c, &l->gate_inp, "blk.%d.ffn_gate_inp.weight", il, err, err_size) &&
             get_w(c, &l->gate_inp_shexp, "blk.%d.ffn_gate_inp_shexp.weight", il, err, err_size) &&
             get_w(c, &l->sh_gate, "blk.%d.ffn_gate_shexp.weight", il, err, err_size) &&
             get_w(c, &l->sh_up, "blk.%d.ffn_up_shexp.weight", il, err, err_size) &&
             get_w(c, &l->sh_down, "blk.%d.ffn_down_shexp.weight", il, err, err_size);
        if (ok && l->recr) {
            ok = get_w(c, &l->qkv_gate, "blk.%d.attn_qkv_gate.weight", il, err, err_size) &&
                 get_w(c, &l->beta_alpha, "blk.%d.ssm_beta_alpha.weight", il, err, err_size) &&
                 get_w(c, &l->conv1d, "blk.%d.ssm_conv1d.weight", il, err, err_size) &&
                 get_w(c, &l->ssm_dt, "blk.%d.ssm_dt.bias", il, err, err_size) &&
                 get_w(c, &l->ssm_a, "blk.%d.ssm_a", il, err, err_size) &&
                 get_w(c, &l->ssm_norm, "blk.%d.ssm_norm.weight", il, err, err_size) &&
                 get_w(c, &l->ssm_out, "blk.%d.ssm_out.weight", il, err, err_size);
            // the recurrent state of all DeltaNet layers is one block, shared with the GPU (see below)
            n_recr++;
            l->conv_hist = alloc_f(c, (size_t) (c->conv_k - 1) * (size_t) c->conv_ch);
            ok = ok && l->conv_hist && l->conv1d.type == Q4E_T_F32 && l->qkv_gate.rows == c->conv_ch + c->v_heads * c->d_state;
        } else if (ok) {
            ok = get_w(c, &l->attn_q, "blk.%d.attn_q.weight", il, err, err_size) &&
                 get_w(c, &l->attn_k, "blk.%d.attn_k.weight", il, err, err_size) &&
                 get_w(c, &l->attn_v, "blk.%d.attn_v.weight", il, err, err_size) &&
                 get_w(c, &l->attn_o, "blk.%d.attn_output.weight", il, err, err_size) &&
                 get_w(c, &l->attn_q_norm, "blk.%d.attn_q_norm.weight", il, err, err_size) &&
                 get_w(c, &l->attn_k_norm, "blk.%d.attn_k_norm.weight", il, err, err_size);
            ok = ok && get_w(c, &l->idx_k, "blk.%d.indexer.k_proj.weight", il, err, err_size) &&
                 get_w(c, &l->idx_q, "blk.%d.indexer.q_proj.weight", il, err, err_size) &&
                 get_w(c, &l->idx_k_norm, "blk.%d.indexer.k_norm.weight", il, err, err_size) &&
                 get_w(c, &l->idx_q_norm, "blk.%d.indexer.q_norm.weight", il, err, err_size);
            // every attention layer has the same block size
            uint64_t ratio = 0;
            ok = ok && q4e_kv_arr_u64(q4e_gguf_find_kv(g, "qwen4exp.attention.compress_ratios"), (uint64_t) il, &ratio) && ratio > 0 &&
                 (c->kpool == 0 || c->kpool == (int) ratio);
            c->kpool    = (int) ratio;
            // the keys and values are one block for all attention layers, shared with the GPU (see below)
            n_attn++;
            l->idx_raw  = alloc_h(c, (size_t) params->n_ctx * (size_t) c->idx_dim);
            l->idx_pool = alloc_h(c, (size_t) (params->n_ctx / (ok ? c->kpool : 1) + 1) * (size_t) c->idx_dim);
            ok = ok && l->idx_raw && l->idx_pool && l->attn_q.rows == c->n_head * 2 * c->d_head &&
                 l->idx_k.rows == c->idx_dim && l->idx_q.rows == c->idx_heads * c->idx_dim;
        }
        if (ok && l->ple) {
            wt conv;
            ok = get_w(c, &l->ple_key, "blk.%d.ple_key.weight", il, err, err_size) &&
                 get_w(c, &l->ple_value, "blk.%d.ple_value.weight", il, err, err_size) &&
                 get_w(c, &l->ple_norm_key, "blk.%d.ple_norm_key.weight", il, err, err_size) &&
                 get_w(c, &l->ple_norm_query, "blk.%d.ple_norm_query.weight", il, err, err_size) &&
                 get_w(c, &l->ple_norm_conv, "blk.%d.ple_norm_conv.weight", il, err, err_size) &&
                 get_w(c, &conv, "blk.%d.ple_conv1d.weight", il, err, err_size);
            l->ple_conv1d = alloc_f(c, (size_t) c->ple_conv_k * (size_t) c->hc_dim);
            l->ple_hist   = alloc_f(c, (size_t) (c->ple_conv_k - 1) * (size_t) c->ple_ngram * (size_t) c->hc_dim);
            ok = ok && l->ple_conv1d && l->ple_hist && conv.cols == c->ple_conv_k && conv.rows == c->hc_dim &&
                 q4e_dequant(conv.type, conv.data, l->ple_conv1d, (uint64_t) c->ple_conv_k * (uint64_t) c->hc_dim);
        }
        if (!ok) {
            if (err[0] == 0) {
                snprintf(err, err_size, "bad tensors in layer %d", il);
            }
            goto fail;
        }
    }
    if (!get_w(c, &c->head_norm, "output_hc_norm.weight", 0, err, err_size) || !get_w(c, &c->head_down, "output_hc_down.weight", 0, err, err_size) ||
        !get_w(c, &c->head_up, "output_hc_up.weight", 0, err, err_size) || !get_w(c, &c->output, "output.weight", 0, err, err_size)) {
        goto fail;
    }

    if (c->idx_top_k <= 0) {
        snprintf(err, err_size, "the model has no attention.indexer.top_k");
        goto fail;
    }
    // exact mode keeps everything on the CPU
    c->gpu   = params->exact ? NULL : m->gpu;
    {
        const size_t per = (size_t) c->v_heads * (size_t) c->d_state * (size_t) c->d_state;
        c->gdn_block     = alloc_g(c, per * (size_t) (n_recr > 0 ? n_recr : 1));
        if (!c->gdn_block) {
            snprintf(err, err_size, "out of memory");
            goto fail;
        }
        for (int il = 0, k = 0; il < c->n_layer; il++) {
            if (c->layers[il].recr) {
                c->layers[il].gdn_state = c->gdn_block + per * (size_t) k++;
            }
        }
        // keys then values of each attention layer, n_ctx rows each; alloc_g counts floats, two halves each
        const size_t kv = (size_t) params->n_ctx * kv_row;
        c->kv_block     = (float16_t *) alloc_g(c, kv * (size_t) (n_attn > 0 ? n_attn : 1));
        if (!c->kv_block) {
            snprintf(err, err_size, "out of memory");
            goto fail;
        }
        for (int il = 0, k = 0; il < c->n_layer; il++) {
            if (!c->layers[il].recr) {
                c->layers[il].kv_k = c->kv_block + 2 * kv * (size_t) k;
                c->layers[il].kv_v = c->kv_block + 2 * kv * (size_t) k + kv;
                k++;
            }
        }
    }
    c->chunk = c->gpu ? m->gpu_chunk : MAX_BATCH;
    c->sel_w = c->idx_top_k + c->kpool;
    const size_t B = (size_t) c->chunk, n_ctx = (size_t) params->n_ctx;
    c->n_threads  = q4e_pool_n_threads(c->pool);
    c->res        = alloc_g(c, B * (size_t) c->hc_dim);
    c->xn         = alloc_g(c, B * (size_t) c->hc_dim);
    c->gate       = alloc_g(c, B * (size_t) c->hc_dim);
    c->mixed      = alloc_g(c, B * (size_t) c->n_embd);
    c->blk        = alloc_g(c, B * (size_t) c->n_embd);
    c->big        = alloc_g(c, B * BIG);
    c->big2       = alloc_g(c, B * BIG);
    c->small      = alloc_g(c, B * SMALL);
    c->exy        = alloc_g(c, B * (size_t) c->n_used * (size_t) c->n_embd);
    c->scores     = alloc_f(c, (size_t) c->n_threads * n_ctx);
    c->pool_score = alloc_f(c, 2 * (n_ctx / (size_t) (c->kpool ? c->kpool : 1) + 1));
    c->logits     = alloc_f(c, (size_t) c->n_vocab);
    c->sel        = (int32_t *) alloc_g(c, B * (size_t) c->sel_w + B);
    c->n_sel      = c->sel ? c->sel + B * (size_t) c->sel_w : NULL;
    c->r_ids      = malloc(sizeof(int32_t) * B * MAX_USED);
    c->r_w        = alloc_f(c, B * MAX_USED);
    c->pair_t     = malloc(sizeof(int16_t) * B * MAX_USED);
    c->pair_k     = malloc(sizeof(int16_t) * B * MAX_USED);
    c->ple_rows   = malloc(sizeof(uint64_t) * B * MAX_PLE);
    c->inject     = alloc_f(c, B * MAX_HC);
    if (c->gpu) {
        const size_t np = B * (size_t) c->n_used;
        c->moe_g   = alloc_g(c, np * (size_t) c->n_ff);
        c->moe_u   = alloc_g(c, np * (size_t) c->n_ff);
        c->moe_idx = (int32_t *) alloc_g(c, 3 * np);
        c->moe_tab = (q4e_metal_expert *) alloc_g(c, 256 * sizeof(q4e_metal_expert) / sizeof(float));
    }
    c->ex         = calloc((size_t) c->n_threads, sizeof(expert_scratch));
    c->bytes     += (sizeof(int32_t) + 2 * sizeof(int16_t)) * B * MAX_USED + sizeof(uint64_t) * B * MAX_PLE;
    ok = c->res && c->xn && c->gate && c->mixed && c->blk && c->big && c->big2 && c->small && c->exy && c->scores && c->pool_score && c->logits &&
         c->sel && c->r_ids && c->r_w && c->pair_t && c->pair_k && c->ple_rows && c->inject && c->ex && c->kpool > 0 && c->n_expert <= 256 &&
         c->v_heads <= 128 && (!c->gpu || (c->moe_g && c->moe_u && c->moe_idx && c->moe_tab));
    for (size_t t = 0; ok && t < B; t++) {
        ok = q4e_xq_init(&c->xq[t], MAX_COLS);
        c->xq[t].fine = params->fine;
        c->bytes += xq_bytes(MAX_COLS);
    }
    for (int th = 0; ok && th < c->n_threads; th++) {
        c->ex[th].gate = alloc_f(c, B * (size_t) c->n_ff);
        c->ex[th].up   = alloc_f(c, B * (size_t) c->n_ff);
        ok = c->ex[th].gate && c->ex[th].up;
        for (size_t j = 0; ok && j < B; j++) {
            ok = q4e_xq_init(&c->ex[th].xq[j], c->n_ff);
            c->ex[th].xq[j].fine = params->fine;
            c->bytes += xq_bytes(c->n_ff);
        }
    }
    if (!ok) {
        snprintf(err, err_size, "out of memory");
        goto fail;
    }
    share_buffers(c);
    if (c->bytes > m->runtime_reserve) {
        snprintf(err, err_size, "the context needs %.2f GiB, more than the runtime reserve of %.2f GiB: lower n_ctx", c->bytes / 1073741824.0,
                 m->runtime_reserve / 1073741824.0);
        goto fail;
    }
    return c;

fail:
    q4e_ctx_free(c);
    return NULL;
}

void q4e_ctx_free(q4e_ctx * c) {
    if (!c) {
        return;
    }
    q4e_pool_free(c->pool);
    // shared buffers are unregistered before they are freed (a no-op for buffers that were never shared)
    for (int i = 0; c->gpu && i < c->n_gbuf; i++) {
        q4e_metal_unregister(c->gpu, c->gbuf[i], c->gbytes[i]);
    }
    for (int il = 0; c->layers && il < c->n_layer; il++) {
        layer_t * l = &c->layers[il];
        free(l->conv_hist);
        free(l->ple_hist);
        free(l->ple_conv1d);
        free(l->idx_raw);
        free(l->idx_pool);
    }
    for (int th = 0; c->ex && th < c->n_threads; th++) {
        free(c->ex[th].gate);
        free(c->ex[th].up);
        for (int j = 0; j < MAX_CHUNK; j++) {
            q4e_xq_free(&c->ex[th].xq[j]);
        }
    }
    for (int t = 0; t < MAX_CHUNK; t++) {
        q4e_xq_free(&c->xq[t]);
    }
    free(c->ex);
    free(c->layers);
    free(c->tokens);
    free(c->res);
    free(c->xn);
    free(c->gate);
    free(c->mixed);
    free(c->blk);
    free(c->big);
    free(c->big2);
    free(c->small);
    free(c->exy);
    free(c->scores);
    free(c->pool_score);
    free(c->sel);
    free(c->r_ids);
    free(c->r_w);
    free(c->pair_t);
    free(c->pair_k);
    free(c->ple_rows);
    free(c->inject);
    free(c->gdn_block);
    free(c->kv_block);
    free(c->moe_g);
    free(c->moe_u);
    free(c->moe_idx);
    free(c->moe_tab);
    free(c->logits);
    free(c);
}

void q4e_ctx_set_tap(q4e_ctx * c, q4e_tap_fn fn, void * user_data) {
    c->tap    = fn;
    c->tap_ud = user_data;
}

// one chunk of at most c->chunk tokens through all layers
static bool eval_chunk_(q4e_ctx * c, const int32_t * tokens, int T, bool want_logits) {
    const int ne = c->n_embd, hd = c->hc_dim;
    c->pos0 = c->n_past;
    c->T    = T;

    uint64_t rows[MAX_CHUNK];
    for (int t = 0; t < T; t++) {
        if (tokens[t] < 0 || tokens[t] >= c->n_vocab) {
            return false;
        }
        rows[t]                 = (uint64_t) tokens[t];
        c->tokens[c->pos0 + t] = tokens[t];
    }
    uint64_t t0 = tnow();
    if (!read_rows(c, c->m->token_embd, rows, T, c->mixed, (size_t) ne, 1)) {
        return false;
    }
    c->prof.embed += tnow() - t0;
    tap(c, "model.input_embed", -1, c->mixed, ne);
    // the wide residual starts as hc copies of the embedding
    for (int t = 0; t < T; t++) {
        for (int s = 0; s < c->hc; s++) {
            memcpy(c->res + (size_t) t * hd + s * ne, c->mixed + (size_t) t * ne, sizeof(float) * (size_t) ne);
        }
    }

    float * inject = c->inject;
    for (int il = 0; il < c->n_layer; il++) {
        layer_t * l = &c->layers[il];
        t0          = tnow();
        if (l->ple && !layer_ple(c, l, T, il)) {
            return false;
        }
        uint64_t t1 = tnow();
        c->prof.ple += t1 - t0;
        hc_mix(c, &l->hc_attn_norm, &l->hc_attn_down, &l->hc_attn_up, T, inject, il);
        t0 = tnow();
        c->prof.hc += t0 - t1;
        // the projections are what the layer took beyond its timed inner parts
        const uint64_t inner0 = c->prof.gdn_rec + c->prof.attn_sel + c->prof.attn_core;
        if (l->recr) {
            layer_gdn(c, l, T, il);
        } else {
            layer_attn(c, l, T, il);
        }
        t1                   = tnow();
        const uint64_t inner = c->prof.gdn_rec + c->prof.attn_sel + c->prof.attn_core - inner0;
        *(l->recr ? &c->prof.gdn_proj : &c->prof.attn_proj) += t1 - t0 - inner;
        hc_combine(c, T, inject, il);

        hc_mix(c, &l->hc_ffn_norm, &l->hc_ffn_down, &l->hc_ffn_up, T, inject, il);
        t0 = tnow();
        c->prof.hc += t0 - t1;
        if (!layer_ffn(c, l, T, il)) {
            return false;
        }
        // a long chunk uses nearly every expert of the next layer too: its missing experts are read while that layer's
        // attention and mixing run (TASKS.md 4.2 stage 4a)
        if (T >= 128 && il + 1 < c->n_layer) {
            q4e_cache_prefetch(c->m->cache, il + 1);
        }
        t1 = tnow();
        hc_combine(c, T, inject, il);
        c->prof.hc += tnow() - t1;
        tap(c, "l_last", il, c->res, hd);
    }
    c->n_past += T;

    if (want_logits) {
        t0 = tnow();
        // the final mixer is the output norm; only the last token needs it
        if (T > 1) {
            memmove(c->res, c->res + (size_t) (T - 1) * hd, sizeof(float) * (size_t) hd);
        }
        hc_mix(c, &c->head_norm, &c->head_down, &c->head_up, 1, NULL, -1);
        tap(c, "result_norm", -1, c->mixed, ne);
        mvb(c, &c->output, c->mixed, (size_t) ne, c->logits, (size_t) c->n_vocab, 1);
        tap(c, "result_output", -1, c->logits, c->n_vocab);
        c->prof.head += tnow() - t0;
    }
    return true;
}

static bool eval_chunk(q4e_ctx * c, const int32_t * tokens, int T, bool want_logits) {
    const uint64_t t0 = tnow();
    const bool     ok = eval_chunk_(c, tokens, T, want_logits);
    c->prof.wall += tnow() - t0;
    c->prof.tokens += ok ? (uint64_t) T : 0;
    return ok;
}

void q4e_ctx_profile(const q4e_ctx * c, q4e_profile * out) {
    *out = c->prof;
}

void q4e_ctx_profile_reset(q4e_ctx * c) {
    memset(&c->prof, 0, sizeof(c->prof));
}

bool q4e_eval_batch(q4e_ctx * c, const int32_t * tokens, int n) {
    if (n <= 0 || c->n_past + n > c->params.n_ctx) {
        return false;
    }
    for (int i = 0; i < n;) {
        const int T = n - i < c->chunk ? n - i : c->chunk;
        if (!eval_chunk(c, tokens + i, T, i + T == n)) {
            return false;
        }
        i += T;
    }
    return true;
}

bool q4e_eval(q4e_ctx * c, int32_t token) {
    return q4e_eval_batch(c, &token, 1);
}

void q4e_ctx_reset(q4e_ctx * c) {
    // the attention cache is overwritten as the new sequence grows; only the recurrent state carries over
    for (int il = 0; il < c->n_layer; il++) {
        layer_t * l = &c->layers[il];
        if (l->gdn_state) {
            memset(l->gdn_state, 0, sizeof(float) * (size_t) c->v_heads * (size_t) c->d_state * (size_t) c->d_state);
            memset(l->conv_hist, 0, sizeof(float) * (size_t) (c->conv_k - 1) * (size_t) c->conv_ch);
        }
        if (l->ple_hist) {
            memset(l->ple_hist, 0, sizeof(float) * (size_t) (c->ple_conv_k - 1) * (size_t) c->ple_ngram * (size_t) c->hc_dim);
        }
    }
    c->n_past = 0;
}

// state file: a header of the shapes it was written for, the tokens, the logits, then per layer what it keeps,
// then a checksum of all of it and the magic again
#define STATE_MAGIC   0x53453451u // "Q4ES"
#define STATE_VERSION 2
#define STATE_SHAPE   17

static void state_shape(const q4e_ctx * c, int32_t * h) {
    const int32_t v[STATE_SHAPE] = { STATE_VERSION, c->n_layer,  c->n_embd,     c->hc_dim,    c->n_head_kv, c->d_head,
                                     c->v_heads,    c->d_state,  c->conv_k,     c->conv_ch,   c->idx_dim,   c->kpool,
                                     c->ple_conv_k, c->ple_ngram, c->n_vocab, c->params.fine ? 1 : 0, c->params.exact ? 1 : 0 };
    memcpy(h, v, sizeof(v));
}

typedef struct {
    FILE *   f;
    bool     wr;
    uint64_t sum;
} state_file;

// 64-bit words folded in like FNV-1a: fast enough for hundreds of MiB, and any changed bit changes it
static uint64_t state_sum(uint64_t h, const void * p, size_t n) {
    const uint8_t * b = p;
    size_t          i = 0;
    for (; i + 8 <= n; i += 8) {
        uint64_t w;
        memcpy(&w, b + i, 8);
        h = (h ^ w) * 0x100000001b3ull;
    }
    for (; i < n; i++) {
        h = (h ^ b[i]) * 0x100000001b3ull;
    }
    return h;
}

static bool io(state_file * sf, void * p, size_t n) {
    if (n == 0) {
        return true;
    }
    const bool ok = (sf->wr ? fwrite(p, 1, n, sf->f) : fread(p, 1, n, sf->f)) == n;
    sf->sum       = ok ? state_sum(sf->sum, p, n) : sf->sum;
    return ok;
}

static bool state_io(q4e_ctx * c, FILE * f, bool wr) {
    state_file sf    = { f, wr, 0xcbf29ce484222325ull };
    uint32_t   magic = STATE_MAGIC;
    int32_t    shape[STATE_SHAPE], want[STATE_SHAPE], n = c->n_past;
    state_shape(c, want);
    memcpy(shape, want, sizeof(shape));
    if (!io(&sf, &magic, 4) || !io(&sf, shape, sizeof(shape)) || !io(&sf, &n, 4)) {
        return false;
    }
    if (!wr && (magic != STATE_MAGIC || memcmp(shape, want, sizeof(shape)) != 0 || n < 0 || n > c->params.n_ctx)) {
        return false;
    }
    const size_t un = (size_t) n, kv_row = (size_t) c->n_head_kv * (size_t) c->d_head;
    bool         ok = io(&sf, c->tokens, sizeof(int32_t) * un) && io(&sf, c->logits, sizeof(float) * (size_t) c->n_vocab);
    for (int il = 0; ok && il < c->n_layer; il++) {
        layer_t * l = &c->layers[il];
        if (l->gdn_state) {
            ok = io(&sf, l->gdn_state, sizeof(float) * (size_t) c->v_heads * (size_t) c->d_state * (size_t) c->d_state) &&
                 io(&sf, l->conv_hist, sizeof(float) * (size_t) (c->conv_k - 1) * (size_t) c->conv_ch);
        }
        if (ok && l->ple_hist) {
            ok = io(&sf, l->ple_hist, sizeof(float) * (size_t) (c->ple_conv_k - 1) * (size_t) c->ple_ngram * (size_t) c->hc_dim);
        }
        if (ok && l->kv_k) {
            ok = io(&sf, l->kv_k, sizeof(float16_t) * un * kv_row) && io(&sf, l->kv_v, sizeof(float16_t) * un * kv_row) &&
                 io(&sf, l->idx_raw, sizeof(float16_t) * un * (size_t) c->idx_dim) &&
                 io(&sf, l->idx_pool, sizeof(float16_t) * (un / (size_t) c->kpool) * (size_t) c->idx_dim);
        }
    }
    // the trailer: the checksum of everything before it, then the magic; nothing may follow
    uint64_t sum = sf.sum, got = sum;
    uint32_t end = STATE_MAGIC;
    if (ok) {
        ok = wr ? fwrite(&sum, 8, 1, f) == 1 && fwrite(&end, 4, 1, f) == 1
                : fread(&got, 8, 1, f) == 1 && fread(&end, 4, 1, f) == 1 && got == sum && end == STATE_MAGIC && fgetc(f) == EOF;
    }
    if (!wr) {
        c->n_past = ok ? n : 0;
    }
    return ok;
}

bool q4e_ctx_write(const q4e_ctx * c, FILE * f) {
    return state_io((q4e_ctx *) c, f, true) && fflush(f) == 0;
}

bool q4e_ctx_read(q4e_ctx * c, FILE * f) {
    if (!state_io(c, f, false)) {
        q4e_ctx_reset(c);
        return false;
    }
    return true;
}

const int32_t * q4e_ctx_tokens(const q4e_ctx * c) {
    return c->tokens;
}

const float * q4e_logits(const q4e_ctx * c) {
    return c->logits;
}

int q4e_n_vocab(const q4e_ctx * c) {
    return c->n_vocab;
}

int q4e_n_past(const q4e_ctx * c) {
    return c->n_past;
}

int q4e_ctx_chunk(const q4e_ctx * c) {
    return c->chunk;
}

bool q4e_ctx_gpu(const q4e_ctx * c) {
    return c->gpu != NULL;
}

uint64_t q4e_ctx_bytes(const q4e_ctx * c) {
    return c->bytes;
}

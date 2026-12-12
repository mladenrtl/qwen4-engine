// GPU matrix products against an exact product of the decoded weights
// usage: test-metal MODEL.gguf [--bench]
//
// Checks, for every weight type with a GPU kernel:
// - accuracy: the error of each input row, sqrt(sum (gpu - exact)^2 / sum exact^2), below 1e-3 (half-precision weights and
//   inputs give about 3e-4; llama.cpp's backend test allows a squared error of 5e-4, about 2e-2 in this measure)
// - tile edges: input counts around the 32-input tile (1, 31, 32, 33, 64, 77, 512), row counts that are not a multiple
//   of 64, input and output strides larger than the rows
// - inputs: random, large (up to 1e6, beyond the half-precision range), a single outlier, zeros, alternating signs
// - the same product twice gives the same bits
// - buffers registered, used, unregistered and freed many times, so that addresses are reused
// - the DeltaNet recurrence (q4e_metal_gdn): 32 value heads, 16 key heads, state 128, 100 tokens, against the same loop in double
// - attention (q4e_metal_attn): 16 query heads on 2 key heads of 256, chunks of 1, 16, 77 and 300 tokens at positions 0 to
//   2,500, every other token reading a selection of blocks instead of all positions, sharp and flat softmaxes, against double
// - experts (q4e_metal_moe): real experts of two layers in a slab like the cache's, pair counts 0, 1, 31, 32, 33, 64, 100,
//   scattered output rows, large inputs, submitted in two parts without waiting, against an exact gate, up, SwiGLU, down
// Run it with MTL_DEBUG_LAYER=1 MTL_SHADER_VALIDATION=1 to have Metal check every GPU memory access as well.

#include "q4e_gguf.h"
#include "q4e_metal.h"
#include "q4e_quant.h"

#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <time.h>
#include <unistd.h>

static double now_s(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return ts.tv_sec + ts.tv_nsec * 1e-9;
}

static float * alloc_pages(size_t n, size_t * bytes) {
    void * p = NULL;
    *bytes   = (sizeof(float) * n + 16383) & ~(size_t) 16383;
    if (posix_memalign(&p, 16384, *bytes) != 0) {
        return NULL;
    }
    memset(p, 0, *bytes);
    return p;
}

static unsigned rng = 12345;

static float frand(void) {
    rng = rng * 1103515245u + 12345u;
    return ((rng >> 8) & 0xffff) / 32768.0f - 1.0f;
}

enum { RANDOM, LARGE, OUTLIER, ZEROS, SIGNS };
static const char * PATTERN[] = { "random", "large", "outlier", "zeros", "signs" };

static void fill(float * x, int T, int cols, size_t stride, int pattern) {
    for (int t = 0; t < T; t++) {
        float * row = x + (size_t) t * stride;
        for (int i = 0; i < cols; i++) {
            float v = frand();
            if (pattern == LARGE) {
                v *= t % 3 == 0 ? 1e6f : t % 3 == 1 ? 3e4f : 1.0f; // above, near and inside the half-precision range
            } else if (pattern == OUTLIER) {
                v = i == (t * 37) % cols ? 3e5f : v;
            } else if (pattern == ZEROS) {
                v = t % 2 ? 0.0f : v;
            } else if (pattern == SIGNS) {
                v = (i + t) % 2 ? 1.0f : -1.0f;
            }
            row[i] = v;
        }
    }
}

typedef struct {
    const char * name;
    int          rows; // 0: all rows of the tensor (of expert 0 for experts)
    int          T;
    int          pattern;
} case_t;

typedef struct {
    q4e_metal *     g;
    const uint8_t * map;
    q4e_gguf *      gg;
    int             fails;
} test_t;

static const q4e_tensor * find(q4e_gguf * gg, const char * name) {
    const q4e_tensor * t = q4e_gguf_find_tensor(gg, name);
    if (!t) {
        char nm[128];
        snprintf(nm, sizeof(nm), "%s.weight", name);
        t = q4e_gguf_find_tensor(gg, nm);
    }
    return t;
}

// the largest per-row error of y against the exact product; NAN if the GPU gave a value that is not finite
static double check(uint32_t type, const uint8_t * w, int cols, int rows, int T, const float * x, size_t xs, const float * y, size_t ys) {
    const size_t rb     = (size_t) q4e_type_bytes(type, (uint64_t) cols);
    float *      wrow   = malloc(sizeof(float) * (size_t) cols);
    double *     se     = calloc((size_t) T, sizeof(double)), * sr = calloc((size_t) T, sizeof(double));
    bool         finite = true;
    for (int r = 0; r < rows; r++) {
        q4e_dequant(type, w + rb * (size_t) r, wrow, (uint64_t) cols);
        for (int t = 0; t < T; t++) {
            double ref = 0;
            for (int i = 0; i < cols; i++) {
                ref += (double) wrow[i] * x[(size_t) t * xs + i];
            }
            const double got = y[(size_t) t * ys + r];
            finite           = finite && isfinite(got);
            se[t] += (got - ref) * (got - ref);
            sr[t] += ref * ref;
        }
    }
    double worst = 0;
    for (int t = 0; t < T; t++) {
        // an all-zero input must give exact zeros
        const double e = sr[t] > 0 ? sqrt(se[t] / sr[t]) : (se[t] == 0 ? 0 : 1);
        worst          = e > worst ? e : worst;
    }
    free(wrow);
    free(se);
    free(sr);
    return finite ? worst : NAN;
}

static void run_case(test_t * ts, const case_t * cs, bool bench) {
    const q4e_tensor * t = find(ts->gg, cs->name);
    if (!t || !q4e_metal_supports(t->type)) {
        printf("skip  %s\n", cs->name);
        return;
    }
    const int       cols = (int) t->dims[0], rows = cs->rows ? cs->rows : (int) t->dims[1], T = cs->T;
    const size_t    rb = (size_t) q4e_type_bytes(t->type, (uint64_t) cols);
    const size_t    xs = (size_t) cols + 32, ys = (size_t) rows + 3; // strides larger than the rows
    const uint8_t * w  = ts->map + t->offset;
    size_t          xb, yb;
    float *         x  = alloc_pages((size_t) T * xs, &xb);
    float *         y  = alloc_pages((size_t) T * ys, &yb);
    float *         y2 = malloc(sizeof(float) * (size_t) T * ys);
    fill(x, T, cols, xs, cs->pattern);
    bool ok = q4e_metal_register(ts->g, w, rb * (size_t) rows) && q4e_metal_register(ts->g, x, xb) && q4e_metal_register(ts->g, y, yb) &&
              q4e_metal_matmul(ts->g, t->type, w, cols, rows, T, x, xs, y, ys);
    double err  = NAN;
    bool   same = false;
    if (ok) {
        memcpy(y2, y, sizeof(float) * (size_t) T * ys);
        ok   = q4e_metal_matmul(ts->g, t->type, w, cols, rows, T, x, xs, y, ys);
        same = ok && memcmp(y, y2, sizeof(float) * (size_t) T * ys) == 0;
        err  = check(t->type, w, cols, rows, T, x, xs, y, ys);
    }
    const bool pass = ok && same && err < 1e-3;
    printf("%s  %-34s %-7s %5d x %-6d %4d inputs  %-8s error %.2e%s\n", pass ? "ok  " : "FAIL", cs->name, q4e_type_name(t->type), cols, rows, T,
           PATTERN[cs->pattern], err, !ok ? "  (refused)" : !same ? "  (two runs differ)" : "");
    ts->fails += !pass;

    if (bench && pass) {
        const int    n  = 10;
        const double t0 = now_s();
        for (int i = 0; i < n; i++) {
            q4e_metal_matmul(ts->g, t->type, w, cols, rows, T, x, xs, y, ys);
        }
        const double dt = (now_s() - t0) / n;
        printf("      %.2f ms (%.4f ms per input, %.0f GFLOP/s)\n", dt * 1e3, dt * 1e3 / T, 2.0 * cols * rows * T / dt / 1e9);
    }
    q4e_metal_unregister(ts->g, x, xb);
    q4e_metal_unregister(ts->g, y, yb);
    free(x);
    free(y);
    free(y2);
}

// buffers registered and freed again and again, as contexts are created and freed: results stay right
static void run_lifecycle(test_t * ts) {
    const q4e_tensor * t = find(ts->gg, "blk.0.ffn_gate_inp.weight");
    if (!t) {
        printf("skip  lifecycle\n");
        return;
    }
    const int       cols = (int) t->dims[0], rows = (int) t->dims[1], T = 64;
    const uint8_t * w     = ts->map + t->offset;
    double          worst = 0;
    bool            ok    = q4e_metal_register(ts->g, w, (size_t) q4e_type_bytes(t->type, (uint64_t) cols) * (size_t) rows);
    for (int round = 0; ok && round < 40; round++) {
        size_t  xb, yb;
        float * x = alloc_pages((size_t) T * cols, &xb);
        float * y = alloc_pages((size_t) T * rows, &yb);
        fill(x, T, cols, (size_t) cols, RANDOM);
        ok = q4e_metal_register(ts->g, x, xb) && q4e_metal_register(ts->g, y, yb) &&
             q4e_metal_matmul(ts->g, t->type, w, cols, rows, T, x, (size_t) cols, y, (size_t) rows);
        if (ok && round % 8 == 0) {
            const double e = check(t->type, w, cols, rows, T, x, (size_t) cols, y, (size_t) rows);
            worst          = isnan(e) || e > worst ? e : worst;
        }
        ok = ok && q4e_metal_unregister(ts->g, x, xb) && q4e_metal_unregister(ts->g, y, yb);
        free(x);
        free(y);
    }
    const bool pass = ok && worst < 1e-3;
    printf("%s  register, use, unregister and free 40 times: error %.2e\n", pass ? "ok  " : "FAIL", worst);
    ts->fails += !pass;
}

// the experts of one layer through q4e_metal_moe, against the exact computation in double precision
static void run_experts(test_t * ts, int layer) {
    char               nm[3][96];
    const char *       part[3] = { "ffn_gate_exps", "ffn_up_exps", "ffn_down_exps" };
    const q4e_tensor * t[3];
    for (int p = 0; p < 3; p++) {
        snprintf(nm[p], sizeof(nm[p]), "blk.%d.%s.weight", layer, part[p]);
        t[p] = q4e_gguf_find_tensor(ts->gg, nm[p]);
        if (!t[p] || !q4e_metal_supports(t[p]->type)) {
            printf("skip  experts of layer %d\n", layer);
            return;
        }
    }
    const int ne = (int) t[0]->dims[0], nf = (int) t[0]->dims[1], n_e = 40, T = 100;
    size_t    eb[3], off[3], slot = 0;
    for (int p = 0; p < 3; p++) {
        eb[p]  = (size_t) (t[p]->size / t[p]->dims[2]);
        off[p] = slot;
        slot  += eb[p];
    }
    slot = (slot + 16383) & ~(size_t) 16383;
    // a slab like the cache's: expert e in slot e, its parts one after another
    uint8_t * slab = NULL;
    if (posix_memalign((void **) &slab, 16384, slot * (size_t) n_e) != 0) {
        return;
    }
    for (int e = 0; e < n_e; e++) {
        for (int p = 0; p < 3; p++) {
            memcpy(slab + (size_t) e * slot + off[p], ts->map + t[p]->offset + (size_t) (e * 5 % 256) * eb[p], eb[p]);
        }
    }
    // pairs grouped by expert, with uneven counts; output rows in a scattered order
    static const int counts[] = { 0, 1, 31, 32, 33, 64, 100, 7 };
    q4e_metal_expert tab[64];
    int              n_pairs = 0, max_count = 0;
    for (int e = 0; e < n_e; e++) {
        const int c = counts[e % 8];
        tab[e]      = (q4e_metal_expert) { { (uint64_t) e * slot + off[0], (uint64_t) e * slot + off[1], (uint64_t) e * slot + off[2] }, n_pairs, c };
        n_pairs    += c;
        max_count   = c > max_count ? c : max_count;
    }
    size_t    bx, bg, bu, bo, bi, bt;
    float *   x   = alloc_pages((size_t) T * ne, &bx);
    float *   g   = alloc_pages((size_t) n_pairs * nf, &bg);
    float *   u   = alloc_pages((size_t) n_pairs * nf, &bu);
    float *   out = alloc_pages((size_t) n_pairs * ne, &bo);
    int32_t * idx = (int32_t *) alloc_pages((size_t) 3 * n_pairs, &bi);
    q4e_metal_expert * table = (q4e_metal_expert *) alloc_pages((sizeof(tab) + sizeof(float) - 1) / (sizeof(float)), &bt);
    memcpy(table, tab, sizeof(tab));
    for (int p = 0; p < n_pairs; p++) {
        rng           = rng * 1103515245u + 12345u;
        idx[p]        = (int32_t) ((rng >> 8) % (unsigned) T);
        idx[n_pairs + p]     = p;
        idx[2 * n_pairs + p] = (int32_t) (((size_t) p * 7919) % (size_t) n_pairs); // a permutation: 7919 is prime
    }
    fill(x, T, ne, (size_t) ne, RANDOM);
    for (int i = 0; i < ne; i++) {
        x[(size_t) 3 * ne + i] *= 1e6f; // large inputs for one token in seven
        x[(size_t) 10 * ne + i] *= 1e6f;
        x[(size_t) 17 * ne + i] *= 1e6f;
    }
    const uint32_t type[3] = { t[0]->type, t[1]->type, t[2]->type };
    bool ok = q4e_metal_register(ts->g, slab, slot * (size_t) n_e) && q4e_metal_register(ts->g, x, bx) && q4e_metal_register(ts->g, g, bg) &&
              q4e_metal_register(ts->g, u, bu) && q4e_metal_register(ts->g, out, bo) && q4e_metal_register(ts->g, idx, bi) &&
              q4e_metal_register(ts->g, table, bt);
    // two submissions without waiting, as the engine does for cached and just-read experts
    ok = ok && q4e_metal_moe(ts->g, type, slab, ne, nf, table, n_e / 2, max_count, idx, n_pairs, x, T, g, u, out, false) &&
         q4e_metal_moe(ts->g, type, slab, ne, nf, table + n_e / 2, n_e - n_e / 2, max_count, idx, n_pairs, x, T, g, u, out, false) &&
         q4e_metal_wait(ts->g);

    double  worst = 0;
    bool    finite = true;
    float * wrow = malloc(sizeof(float) * (size_t) (ne > nf ? ne : nf));
    double * gd = malloc(sizeof(double) * (size_t) nf);
    for (int e = 0; ok && e < n_e; e++) {
        const uint8_t * w[3];
        for (int p = 0; p < 3; p++) {
            w[p] = slab + (size_t) e * slot + off[p];
        }
        const size_t rb0 = (size_t) q4e_type_bytes(type[0], (uint64_t) ne), rb2 = (size_t) q4e_type_bytes(type[2], (uint64_t) nf);
        for (int j = 0; j < tab[e].count; j++) {
            const int     p  = tab[e].first + j;
            const float * xi = x + (size_t) idx[p] * ne;
            for (int r = 0; r < nf; r++) {
                double a = 0, b = 0;
                q4e_dequant(type[0], w[0] + rb0 * (size_t) r, wrow, (uint64_t) ne);
                for (int i = 0; i < ne; i++) {
                    a += (double) wrow[i] * xi[i];
                }
                q4e_dequant(type[1], w[1] + rb0 * (size_t) r, wrow, (uint64_t) ne);
                for (int i = 0; i < ne; i++) {
                    b += (double) wrow[i] * xi[i];
                }
                gd[r] = a / (1.0 + exp(-a)) * b;
            }
            double se = 0, sr = 0;
            for (int r = 0; r < ne; r++) {
                double ref = 0;
                q4e_dequant(type[2], w[2] + rb2 * (size_t) r, wrow, (uint64_t) nf);
                for (int i = 0; i < nf; i++) {
                    ref += (double) wrow[i] * gd[i];
                }
                const double got = out[(size_t) idx[2 * n_pairs + p] * ne + r];
                finite           = finite && isfinite(got);
                se += (got - ref) * (got - ref);
                sr += ref * ref;
            }
            const double err = sqrt(se / (sr > 0 ? sr : 1));
            worst            = err > worst ? err : worst;
        }
    }
    // two products in a row (gate/up, then down): the error adds up, so the bound is twice the one for a single product
    const bool pass = ok && finite && worst < 2e-3;
    printf("%s  experts of layer %d (%s, %s, %s): %d experts, %d pairs, counts 0-100, error %.2e%s\n", pass ? "ok  " : "FAIL", layer,
           q4e_type_name(type[0]), q4e_type_name(type[1]), q4e_type_name(type[2]), n_e, n_pairs, worst, !ok ? " (refused)" : !finite ? " (not finite)" : "");
    ts->fails += !pass;
    void *  bufs[7]  = { slab, x, g, u, out, idx, table };
    size_t  sizes[7] = { slot * (size_t) n_e, bx, bg, bu, bo, bi, bt };
    for (int i = 0; i < 7; i++) {
        q4e_metal_unregister(ts->g, bufs[i], sizes[i]);
        free(bufs[i]);
    }
    free(wrow);
    free(gd);
}

// the Gated DeltaNet recurrence on the GPU against the CPU formula in double precision: outputs and the final state
static void run_gdn(test_t * ts) {
    const int H = 32, HK = 16, ds = 128, T = 100, n_k = HK * ds;
    const size_t xs = (size_t) (2 * n_k + H * ds) + 64, bs = 256, ys = (size_t) H * ds + 32;
    size_t  b_state, b_x, b_bg, b_y;
    float * state = alloc_pages((size_t) H * ds * ds, &b_state);
    float * x     = alloc_pages((size_t) T * xs, &b_x);
    float * bg    = alloc_pages((size_t) T * bs, &b_bg);
    float * y     = alloc_pages((size_t) T * ys, &b_y);
    double * ref  = malloc(sizeof(double) * (size_t) H * ds * ds);
    for (size_t i = 0; i < (size_t) H * ds * ds; i++) {
        state[i] = 0.1f * frand();
        ref[i]   = state[i];
    }
    for (int t = 0; t < T; t++) {
        float * xt = x + (size_t) t * xs;
        for (int i = 0; i < 2 * n_k + H * ds; i++) {
            xt[i] = frand();
        }
        // q and k are L2-normalized in the model, scaled by 1/sqrt(ds)
        for (int hk = 0; hk < 2 * HK; hk++) {
            double n2 = 0;
            for (int i = 0; i < ds; i++) {
                n2 += (double) xt[hk * ds + i] * xt[hk * ds + i];
            }
            for (int i = 0; i < ds; i++) {
                xt[hk * ds + i] = (float) (xt[hk * ds + i] / sqrt(n2));
            }
        }
        for (int h = 0; h < H; h++) {
            bg[(size_t) t * bs + h]       = 0.5f + 0.5f * frand() * 0.9f; // beta in (0, 1)
            bg[(size_t) t * bs + 128 + h] = -0.05f - 0.2f * fabsf(frand()); // log of the decay
        }
    }
    bool ok = q4e_metal_register(ts->g, state, b_state) && q4e_metal_register(ts->g, x, b_x) && q4e_metal_register(ts->g, bg, b_bg) &&
              q4e_metal_register(ts->g, y, b_y) && q4e_metal_gdn(ts->g, state, H, HK, ds, T, x, xs, bg, bs, y, ys);
    double worst = 0, se_s = 0, sr_s = 0;
    double * row = malloc(sizeof(double) * ds), * delta = malloc(sizeof(double) * ds);
    for (int t = 0; ok && t < T; t++) {
        const float * xt = x + (size_t) t * xs;
        double        se = 0, sr = 0;
        for (int h = 0; h < H; h++) {
            const float * qd = xt + (h % HK) * ds, * kd = xt + n_k + (h % HK) * ds, * vd = xt + 2 * n_k + h * ds;
            const double  beta = bg[(size_t) t * bs + h], decay = exp(bg[(size_t) t * bs + 128 + h]);
            double *      M    = ref + (size_t) h * ds * ds;
            for (int j = 0; j < ds; j++) {
                double d = 0;
                for (int i = 0; i < ds; i++) {
                    M[j * ds + i] *= decay;
                    d += M[j * ds + i] * kd[i];
                }
                delta[j] = (vd[j] - d) * beta;
            }
            for (int j = 0; j < ds; j++) {
                double o = 0;
                for (int i = 0; i < ds; i++) {
                    M[j * ds + i] += delta[j] * kd[i];
                    o += M[j * ds + i] * qd[i];
                }
                o /= sqrt((double) ds);
                const double got = y[(size_t) t * ys + h * ds + j];
                se += (got - o) * (got - o);
                sr += o * o;
            }
        }
        const double e = sqrt(se / (sr > 0 ? sr : 1));
        worst          = isnan(e) || e > worst ? e : worst;
    }
    for (size_t i = 0; ok && i < (size_t) H * ds * ds; i++) {
        se_s += (state[i] - ref[i]) * (state[i] - ref[i]);
        sr_s += ref[i] * ref[i];
    }
    const double es   = sqrt(se_s / (sr_s > 0 ? sr_s : 1));
    const bool   pass = ok && worst < 1e-4 && es < 1e-4; // float against double: about 1e-6 expected
    printf("%s  DeltaNet recurrence: %d heads, state %d, %d tokens: output error %.2e, final state error %.2e%s\n", pass ? "ok  " : "FAIL", H, ds, T,
           worst, es, ok ? "" : " (refused)");
    ts->fails += !pass;
    void * bufs[4] = { state, x, bg, y };
    size_t sizes[4] = { b_state, b_x, b_bg, b_y };
    for (int i = 0; i < 4; i++) {
        q4e_metal_unregister(ts->g, bufs[i], sizes[i]);
        free(bufs[i]);
    }
    free(ref);
    free(row);
    free(delta);
}

// attention on the GPU against the same formula in double, from the half-precision cache
static void run_attn_case(test_t * ts, int T, int pos0, float q_amp, bool bench) {
    const int    H = 16, HK = 2, D = 256, kvw = HK * D, sel_w = 2048 + 4, n = pos0 + T;
    const size_t qs = (size_t) (H * 2 * D) + 64, qh = (size_t) (2 * D), os = (size_t) (H * D) + 32;
    size_t       b_q, b_k, b_v, b_sel, b_o;
    float *      q   = alloc_pages((size_t) T * qs, &b_q);
    _Float16 *   kc  = (_Float16 *) alloc_pages((size_t) n * kvw / 2 + 1, &b_k);
    _Float16 *   vc  = (_Float16 *) alloc_pages((size_t) n * kvw / 2 + 1, &b_v);
    int32_t *    sel = (int32_t *) alloc_pages((size_t) T * sel_w + T, &b_sel);
    int32_t *    cnt = sel + (size_t) T * sel_w;
    float *      o   = alloc_pages((size_t) T * os, &b_o);
    for (int t = 0; t < T; t++) {
        for (int i = 0; i < H * 2 * D; i++) {
            q[(size_t) t * qs + i] = q_amp * frand();
        }
    }
    for (size_t i = 0; i < (size_t) n * kvw; i++) {
        kc[i] = (_Float16) (4 * frand());
        vc[i] = (_Float16) frand();
    }
    // odd tokens past 64 positions read a selection: blocks of 4 (every third block, at most 512 blocks), then their own
    // unfinished block, like the sparse attention of the model
    for (int t = 0; t < T; t++) {
        const int pos = pos0 + t;
        cnt[t]        = 0;
        if (t % 2 == 1 && pos >= 64) {
            int32_t * st = sel + (size_t) t * sel_w;
            int       m  = 0;
            for (int b = 0; b < (pos + 1) / 4 && m < 2048; b += 3) {
                for (int k = 0; k < 4; k++) {
                    st[m++] = b * 4 + k;
                }
            }
            for (int k = 0; k < (pos + 1) % 4; k++) {
                st[m++] = pos - k;
            }
            cnt[t] = m;
        }
    }
    bool ok = q4e_metal_register(ts->g, q, b_q) && q4e_metal_register(ts->g, kc, b_k) && q4e_metal_register(ts->g, vc, b_v) &&
              q4e_metal_register(ts->g, sel, b_sel) && q4e_metal_register(ts->g, o, b_o);
    const double t0 = now_s();
    ok      = ok && q4e_metal_attn(ts->g, H, HK, D, T, pos0, q, qs, qh, kc, vc, sel, sel_w, cnt, o, os);
    const double dt = now_s() - t0;
    double worst = 0;
    double * sc = malloc(sizeof(double) * (size_t) n), * ref = malloc(sizeof(double) * D);
    for (int t = 0; ok && t < T; t++) {
        const int       n_kv = cnt[t] > 0 ? cnt[t] : pos0 + t + 1;
        const int32_t * st   = sel + (size_t) t * sel_w;
        for (int h = 0; h < H; h++) {
            const float * qd = q + (size_t) t * qs + (size_t) h * qh;
            const int     hk = h / (H / HK);
            double        mx = -INFINITY, sum = 0, se = 0, sr = 0;
            for (int j = 0; j < n_kv; j++) {
                const int p = cnt[t] > 0 ? st[j] : j;
                double    d = 0;
                for (int i = 0; i < D; i++) {
                    d += (double) qd[i] * (double) kc[(size_t) p * kvw + hk * D + i];
                }
                sc[j] = d / 16.0;
                mx    = sc[j] > mx ? sc[j] : mx;
            }
            memset(ref, 0, sizeof(double) * D);
            for (int j = 0; j < n_kv; j++) {
                const int p = cnt[t] > 0 ? st[j] : j;
                sc[j]       = exp(sc[j] - mx);
                sum += sc[j];
                for (int i = 0; i < D; i++) {
                    ref[i] += sc[j] * (double) vc[(size_t) p * kvw + hk * D + i];
                }
            }
            for (int i = 0; i < D; i++) {
                const double r = ref[i] / sum, got = o[(size_t) t * os + (size_t) h * D + i];
                se += (got - r) * (got - r);
                sr += r * r;
            }
            const double e = sqrt(se / (sr > 0 ? sr : 1));
            worst          = isnan(e) || e > worst ? e : worst;
        }
    }
    // half-precision queries and softmax weights: about 1e-3 expected
    const bool pass = ok && worst < 5e-3;
    printf("%s  attention: %d tokens at position %d, query scale %.1f: error %.2e", pass ? "ok  " : "FAIL", T, pos0, q_amp, worst);
    if (bench) {
        printf(", %.2f ms (%.3f ms per token)", dt * 1e3, dt * 1e3 / T);
    }
    printf("%s\n", ok ? "" : " (refused)");
    ts->fails += !pass;
    void * bufs[5]  = { q, kc, vc, sel, o };
    size_t sizes[5] = { b_q, b_k, b_v, b_sel, b_o };
    for (int i = 0; i < 5; i++) {
        q4e_metal_unregister(ts->g, bufs[i], sizes[i]);
        free(bufs[i]);
    }
    free(sc);
    free(ref);
}

static void run_attn(test_t * ts, bool bench) {
    run_attn_case(ts, 1, 0, 1.0f, false);     // one key
    run_attn_case(ts, 16, 0, 1.0f, false);    // less than a tile
    run_attn_case(ts, 77, 30, 1.0f, false);   // tile edges
    run_attn_case(ts, 77, 2500, 1.0f, false); // long selections
    run_attn_case(ts, 77, 700, 8.0f, false);  // sharp softmax: scores up to about 100
    run_attn_case(ts, 77, 700, 0.05f, false); // flat softmax
    run_attn_case(ts, 300, 1700, 1.0f, false);
    if (bench) {
        // a prompt chunk: 1,024 tokens after 1,024, all reading every position before them
        for (int i = 0; i < 3; i++) {
            run_attn_case(ts, 1024, 1024, 1.0f, true);
        }
    }
}

int main(int argc, char ** argv) {
    if (argc < 2) {
        fprintf(stderr, "usage: test-metal MODEL.gguf [--bench]\n");
        return 2;
    }
    const bool bench = argc > 2 && strcmp(argv[2], "--bench") == 0;
    char       err[256];
    test_t     ts = { 0 };
    ts.gg         = q4e_gguf_open(argv[1], err, sizeof(err));
    if (!ts.gg) {
        fprintf(stderr, "%s\n", err);
        return 1;
    }
    ts.map = mmap(NULL, ts.gg->file_size, PROT_READ, MAP_PRIVATE, ts.gg->fd, 0);
    ts.g   = q4e_metal_create(err, sizeof(err));
    if (ts.map == MAP_FAILED || !ts.g) {
        fprintf(stderr, "%s\n", ts.g ? "mmap failed" : err);
        return 1;
    }

    const case_t cases[] = {
        // every type, with 77 inputs (two full tiles and an edge)
        { "blk.0.attn_qkv_gate.weight", 0, 77, RANDOM },       // Q8_0 2048 x 12288
        { "blk.0.hc_attn_down_inject.weight", 0, 77, RANDOM }, // Q8_0 8192 x 260: rows not a multiple of 64
        { "blk.10.ffn_gate_exps.weight", 0, 77, RANDOM },      // Q4_K, expert 0
        { "blk.0.ffn_gate_exps.weight", 0, 77, RANDOM },       // IQ4_XS, expert 0
        { "blk.0.ffn_down_exps.weight", 0, 77, RANDOM },       // Q5_K 512 x 2048, expert 0
        { "blk.3.indexer.q_proj", 0, 77, RANDOM },             // BF16 2048 x 512
        { "blk.0.ffn_gate_inp.weight", 0, 77, RANDOM },        // F32 2048 x 256 (router)
        { "output.weight", 600, 77, RANDOM },                  // Q6_K 2048 x 248320, the first 600 rows
        // input counts around the tile size
        { "blk.0.ffn_gate_inp.weight", 0, 1, RANDOM },
        { "blk.0.ffn_gate_inp.weight", 0, 31, RANDOM },
        { "blk.0.ffn_gate_inp.weight", 0, 32, RANDOM },
        { "blk.0.ffn_gate_inp.weight", 0, 33, RANDOM },
        { "blk.0.ffn_gate_inp.weight", 0, 64, RANDOM },
        { "blk.0.ffn_gate_exps.weight", 0, 512, RANDOM },
        // inputs that are hard for half precision
        { "blk.0.hc_attn_down_inject.weight", 0, 66, LARGE },
        { "blk.10.ffn_gate_exps.weight", 0, 66, LARGE },
        { "blk.0.ffn_down_exps.weight", 0, 66, OUTLIER },
        { "blk.3.indexer.q_proj", 0, 66, ZEROS },
        { "blk.0.ffn_gate_inp.weight", 0, 66, SIGNS },
    };
    for (size_t ci = 0; ci < sizeof(cases) / sizeof(cases[0]); ci++) {
        run_case(&ts, &cases[ci], bench && cases[ci].pattern == RANDOM && cases[ci].T == 77);
    }
    run_lifecycle(&ts);
    run_gdn(&ts);
    run_attn(&ts, bench);
    run_experts(&ts, 0);  // IQ4_XS gate and up, Q5_K down
    run_experts(&ts, 10); // Q4_K gate and up, Q5_K down
    if (bench) {
        // a whole prompt chunk on the biggest dense matrix
        const q4e_tensor * t = find(ts.gg, "blk.0.attn_qkv_gate.weight");
        if (t) {
            size_t    xb, yb;
            const int cols = (int) t->dims[0], rows = (int) t->dims[1];
            float *   x = alloc_pages((size_t) 512 * cols, &xb), * y = alloc_pages((size_t) 512 * rows, &yb);
            fill(x, 512, cols, (size_t) cols, RANDOM);
            q4e_metal_register(ts.g, x, xb);
            q4e_metal_register(ts.g, y, yb);
            q4e_metal_matmul(ts.g, t->type, ts.map + t->offset, cols, rows, 512, x, (size_t) cols, y, (size_t) rows);
            const double t0 = now_s();
            for (int i = 0; i < 10; i++) {
                q4e_metal_matmul(ts.g, t->type, ts.map + t->offset, cols, rows, 512, x, (size_t) cols, y, (size_t) rows);
            }
            const double dt = (now_s() - t0) / 10;
            printf("bench blk.0.attn_qkv_gate, 512 inputs: %.2f ms (%.4f ms per input)\n", dt * 1e3, dt * 1e3 / 512);
        }
    }
    q4e_metal_free(ts.g);
    printf(ts.fails ? "%d failed\n" : "all GPU kernel checks passed\n", ts.fails);
    return ts.fails ? 1 : 0;
}

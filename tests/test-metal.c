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

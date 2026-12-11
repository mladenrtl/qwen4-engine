// GPU matrix products against an exact product of the decoded weights, for every weight type with a GPU kernel
// usage: test-metal MODEL.gguf [--bench]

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

static float * alloc_pages(size_t n) {
    void * p = NULL;
    return posix_memalign(&p, 16384, (sizeof(float) * n + 16383) & ~(size_t) 16383) == 0 ? p : NULL;
}

static unsigned rng = 12345;

static float frand(void) {
    rng = rng * 1103515245u + 12345u;
    return ((rng >> 8) & 0xffff) / 32768.0f - 1.0f;
}

typedef struct {
    const char * name;
    int          rows; // 0: all rows of the tensor (of expert 0 for experts)
} case_t;

int main(int argc, char ** argv) {
    if (argc < 2) {
        fprintf(stderr, "usage: test-metal MODEL.gguf [--bench]\n");
        return 2;
    }
    const bool bench = argc > 2 && strcmp(argv[2], "--bench") == 0;
    char       err[256];
    q4e_gguf * gg = q4e_gguf_open(argv[1], err, sizeof(err));
    if (!gg) {
        fprintf(stderr, "%s\n", err);
        return 1;
    }
    const uint8_t * map = mmap(NULL, gg->file_size, PROT_READ, MAP_PRIVATE, gg->fd, 0);
    q4e_metal *     g   = q4e_metal_create(err, sizeof(err));
    if (map == MAP_FAILED || !g) {
        fprintf(stderr, "%s\n", g ? "mmap failed" : err);
        return 1;
    }

    // rows not a multiple of 64 and an input count not a multiple of 32 check the edges of the tiles
    const case_t cases[] = {
        { "blk.0.attn_qkv_gate.weight", 0 },     // Q8_0 2048 x 12288
        { "blk.0.hc_attn_down_inject.weight", 0 }, // Q8_0 8192 x 260
        { "blk.10.ffn_gate_exps.weight", 0 },    // Q4_K, expert 0
        { "blk.0.ffn_gate_exps.weight", 0 },     // IQ4_XS, expert 0
        { "blk.0.ffn_down_exps.weight", 0 },     // Q5_K 512 x 2048, expert 0
        { "blk.3.indexer.q_proj", 0 },           // BF16 2048 x 512
    };
    const int T     = 77;
    int       fails = 0;
    for (size_t ci = 0; ci < sizeof(cases) / sizeof(cases[0]); ci++) {
        const q4e_tensor * t = q4e_gguf_find_tensor(gg, cases[ci].name);
        if (!t) {
            char nm[128];
            snprintf(nm, sizeof(nm), "%s.weight", cases[ci].name);
            t = q4e_gguf_find_tensor(gg, nm);
        }
        if (!t || !q4e_metal_supports(t->type)) {
            printf("skip  %s\n", cases[ci].name);
            continue;
        }
        const int       cols = (int) t->dims[0], rows = cases[ci].rows ? cases[ci].rows : (int) t->dims[1];
        const size_t    rb   = (size_t) q4e_type_bytes(t->type, (uint64_t) cols);
        const uint8_t * w    = map + t->offset;
        float *         x    = alloc_pages((size_t) T * cols);
        float *         y    = alloc_pages((size_t) T * (rows + 3));
        float *         row  = malloc(sizeof(float) * (size_t) cols);
        for (size_t i = 0; i < (size_t) T * cols; i++) {
            x[i] = frand();
        }
        if (!q4e_metal_register(g, w, rb * (size_t) rows) || !q4e_metal_register(g, x, sizeof(float) * (size_t) T * cols) ||
            !q4e_metal_register(g, y, sizeof(float) * (size_t) T * (rows + 3))) {
            printf("FAIL  %s: cannot register\n", cases[ci].name);
            fails++;
            continue;
        }
        // output stride rows + 3 checks that the stride is used
        if (!q4e_metal_matmul(g, t->type, w, cols, rows, T, x, (size_t) cols, y, (size_t) rows + 3)) {
            printf("FAIL  %s: matmul refused\n", cases[ci].name);
            fails++;
            continue;
        }
        double se = 0, sr = 0, maxrel = 0;
        for (int r = 0; r < rows; r++) {
            q4e_dequant(t->type, w + rb * (size_t) r, row, (uint64_t) cols);
            for (int k = 0; k < T; k++) {
                double ref = 0;
                for (int i = 0; i < cols; i++) {
                    ref += (double) row[i] * x[(size_t) k * cols + i];
                }
                const double d = y[(size_t) k * (rows + 3) + r] - ref;
                se += d * d;
                sr += ref * ref;
            }
        }
        const double rel = sqrt(se / (sr > 0 ? sr : 1));
        maxrel           = rel;
        const bool ok    = rel < 1e-3; // half-precision weights and inputs give about 3e-4
        printf("%s  %-34s %-7s %5d x %-6d  relative error %.2e\n", ok ? "ok  " : "FAIL", cases[ci].name, q4e_type_name(t->type), cols, rows, maxrel);
        fails += !ok;

        if (bench) {
            const int TB = 512;
            float *   xb = alloc_pages((size_t) TB * cols);
            float *   yb = alloc_pages((size_t) TB * rows);
            for (size_t i = 0; i < (size_t) TB * cols; i++) {
                xb[i] = frand();
            }
            q4e_metal_register(g, xb, sizeof(float) * (size_t) TB * cols);
            q4e_metal_register(g, yb, sizeof(float) * (size_t) TB * rows);
            q4e_metal_matmul(g, t->type, w, cols, rows, TB, xb, (size_t) cols, yb, (size_t) rows);
            const double t0 = now_s();
            const int    n  = 10;
            for (int i = 0; i < n; i++) {
                q4e_metal_matmul(g, t->type, w, cols, rows, TB, xb, (size_t) cols, yb, (size_t) rows);
            }
            const double dt = (now_s() - t0) / n;
            printf("      512 inputs: %.2f ms (%.3f ms per token, %.0f GFLOP/s)\n", dt * 1e3, dt * 1e3 / TB, 2.0 * cols * rows * TB / dt / 1e9);
        }
    }
    q4e_metal_free(g);
    printf(fails ? "%d failed\n" : "all GPU kernels match\n", fails);
    return fails ? 1 : 0;
}

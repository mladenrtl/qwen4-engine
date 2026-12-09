// checks the matvec kernels against the scalar decoders on real tensor data, and times them on one thread
// usage: test-kernels MODEL.gguf
#include "q4e_gguf.h"
#include "q4e_kernels.h"
#include "q4e_quant.h"

#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#include <unistd.h>

#define MAX_ROWS 512

static double now_s(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return ts.tv_sec + ts.tv_nsec / 1e9;
}

static uint64_t rng_state = 88172645463325252ull;
static float    rnd(void) {
    // sum of uniforms, about normal, with a few large values like real activations
    float s = 0;
    for (int i = 0; i < 6; i++) {
        rng_state ^= rng_state << 13;
        rng_state ^= rng_state >> 7;
        rng_state ^= rng_state << 17;
        s += (float) (rng_state >> 40) / 16777216.0f - 0.5f;
    }
    return (rng_state & 63) == 0 ? s * 6 : s;
}

int main(int argc, char ** argv) {
    if (argc < 2) {
        fprintf(stderr, "usage: %s MODEL.gguf\n", argv[0]);
        return 1;
    }
    char       err[256];
    q4e_gguf * g = q4e_gguf_open(argv[1], err, sizeof(err));
    if (!g) {
        fprintf(stderr, "%s\n", err);
        return 1;
    }
    bool seen[64] = { false };
    int  n_fail   = 0;
    printf("%-7s %-30s %6s %12s %12s %10s %8s | %9s %8s %8s\n", "type", "tensor", "cols", "kernel err", "input err", "Gweights/s", "GB/s", "batch err",
           "Gw/s x1", "Gw/s x32");
    for (uint64_t i = 0; i < g->n_tensors; i++) {
        const q4e_tensor * t = &g->tensors[i];
        if (t->type >= 64 || seen[t->type] || t->n_dims < 2 || t->dims[0] % 256 != 0) {
            continue;
        }
        seen[t->type] = true;
        const int      n_cols    = (int) t->dims[0];
        const uint64_t row_bytes = q4e_type_bytes(t->type, t->dims[0]);
        const uint64_t all_rows  = t->size / row_bytes;
        const int      n_rows    = all_rows < MAX_ROWS ? (int) all_rows : MAX_ROWS;
        uint8_t *      w         = malloc(row_bytes * (uint64_t) n_rows);
        float *        x         = malloc(sizeof(float) * (size_t) n_cols);
        float *        wf        = malloc(sizeof(float) * (size_t) n_cols);
        float *        y         = malloc(sizeof(float) * (size_t) n_rows);
        q4e_xq         xq;
        if (!q4e_xq_init(&xq, n_cols) || pread(g->fd, w, row_bytes * (uint64_t) n_rows, (off_t) t->offset) != (ssize_t) (row_bytes * (uint64_t) n_rows)) {
            fprintf(stderr, "read error\n");
            return 1;
        }
        for (int c = 0; c < n_cols; c++) {
            x[c] = rnd();
        }
        q4e_xq_set(&xq, x, n_cols);
        const bool is_float = q4e_type_is_float(t->type);
        if (!q4e_matvec(t->type, w, n_cols, 0, n_rows, x, &xq, y)) {
            printf("%-7s %-30s NOT SUPPORTED\n", q4e_type_name(t->type), t->name);
            n_fail++;
            continue;
        }

        // reference: decoded weights times the input the kernel sees, and times the float input
        double err_kernel = 0, err_x = 0, norm = 0;
        for (int r = 0; r < n_rows; r++) {
            q4e_dequant(t->type, w + (uint64_t) r * row_bytes, wf, (uint64_t) n_cols);
            double ref_q = 0, ref_f = 0;
            for (int c = 0; c < n_cols; c++) {
                ref_f += (double) wf[c] * x[c];
                ref_q += (double) wf[c] * (is_float ? (double) x[c] : (double) xq.q[c] * xq.scale[c / 256] + (double) xq.lo->q[c] * xq.lo->scale[c / 256]);
            }
            err_kernel += (y[r] - ref_q) * (y[r] - ref_q);
            err_x      += (y[r] - ref_f) * (y[r] - ref_f);
            norm       += ref_f * ref_f;
        }
        err_kernel = sqrt(err_kernel / norm);
        err_x      = sqrt(err_x / norm);

        int    reps = 0;
        double t0   = now_s(), dt;
        do {
            q4e_matvec(t->type, w, n_cols, 0, n_rows, x, &xq, y);
            reps++;
        } while ((dt = now_s() - t0) < 0.3);
        const double weights = (double) reps * n_rows * n_cols;

        // the batched kernel must give the same values as the single one, for every input
        enum { T = 32 };
        const float *  xs[T];
        const q4e_xq * xqs[T];
        float *        ys[T];
        double         err_mm = 0, norm_mm = 0;
        for (int i = 0; i < T; i++) {
            xs[i]  = x;
            xqs[i] = &xq;
            ys[i]  = malloc(sizeof(float) * (size_t) n_rows);
        }
        bool mm_ok = q4e_matmul(t->type, w, n_cols, 0, n_rows, T, xs, xqs, ys);
        for (int i = 0; i < T && mm_ok; i += T - 1) {
            for (int r = 0; r < n_rows; r++) {
                err_mm  += (double) (ys[i][r] - y[r]) * (ys[i][r] - y[r]);
                norm_mm += (double) y[r] * y[r];
            }
        }
        err_mm = mm_ok ? sqrt(err_mm / norm_mm) : 1;
        double speed[2];
        for (int k = 0; k < 2; k++) {
            const int n_in = k ? T : 1;
            int       n    = 0;
            double    t1   = now_s(), d1;
            do {
                q4e_matmul(t->type, w, n_cols, 0, n_rows, n_in, xs, xqs, ys);
                n++;
            } while ((d1 = now_s() - t1) < 0.3);
            speed[k] = (double) n * n_in * n_rows * n_cols / d1 / 1e9;
        }
        for (int i = 0; i < T; i++) {
            free(ys[i]);
        }
        const bool ok = err_kernel < 1e-4 && err_mm < 1e-5;
        printf("%-7s %-30s %6d %12.2e %12.2e %10.2f %8.2f | %9.2e %8.2f %8.2f %s\n", q4e_type_name(t->type), t->name, n_cols, err_kernel, err_x,
               weights / dt / 1e9, (double) reps * n_rows * row_bytes / dt / 1e9, err_mm, speed[0], speed[1], ok ? "ok" : "MISMATCH");
        n_fail += !ok;
        q4e_xq_free(&xq);
        free(w);
        free(x);
        free(wf);
        free(y);
    }
    q4e_gguf_close(g);
    printf("%s\n", n_fail == 0 ? "all kernels match the reference decoders" : "FAILED");
    return n_fail != 0;
}

// times the matvec kernels on weights that do not fit in the CPU cache, for several thread counts
// usage: kernel-bench MODEL.gguf [limit_gib=10]
#include "q4e_model.h"
#include "q4e_pool.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

#define N_SWEEP 384 // experts per sweep, about 700 MiB

static double now_s(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return ts.tv_sec + ts.tv_nsec / 1e9;
}

typedef struct {
    const q4e_cache_layer * layer;
    const uint8_t **        slots;
    const q4e_xq *          xq;
    int                     n_embd;
    int                     n_ff;
    float *                 y; // n_threads x 2 x n_ff
} expert_ctx;

// gate and up projection of whole experts, like the MoE layer splits its work
static void expert_task(void * vctx, int begin, int end, int thread) {
    expert_ctx * c = vctx;
    float *      y = c->y + (size_t) thread * 2 * (size_t) c->n_ff;
    for (int e = begin; e < end; e++) {
        q4e_matvec(c->layer->type[0], c->slots[e] + c->layer->slot_off[0], c->n_embd, 0, c->n_ff, NULL, c->xq, y);
        q4e_matvec(c->layer->type[1], c->slots[e] + c->layer->slot_off[1], c->n_embd, 0, c->n_ff, NULL, c->xq, y + c->n_ff);
    }
}

int main(int argc, char ** argv) {
    if (argc < 2) {
        fprintf(stderr, "usage: %s MODEL.gguf [limit_gib]\n", argv[0]);
        return 1;
    }
    q4e_params params = q4e_params_default();
    params.mem_limit  = (uint64_t) ((argc > 2 ? atof(argv[2]) : 10.0) * 1073741824.0);
    char        err[256];
    q4e_model * m = q4e_model_open(argv[1], NULL, &params, err, sizeof(err));
    if (!m) {
        fprintf(stderr, "%s\n", err);
        return 1;
    }

    const q4e_tensor * out = q4e_model_tensor(m, "output.weight");
    const q4e_tensor * qkv = q4e_model_tensor(m, "blk.0.attn_qkv_gate.weight");
    const int          n_embd = (int) m->n_embd;
    float *            x = malloc(sizeof(float) * (size_t) n_embd);
    float *            y = malloc(sizeof(float) * (size_t) out->dims[1]);
    q4e_xq             xq;
    q4e_xq_init(&xq, n_embd);
    for (int i = 0; i < n_embd; i++) {
        x[i] = (float) ((i * 2654435761u) >> 20 & 0xFFF) / 2048.0f - 1.0f;
    }
    q4e_xq_set(&xq, x, n_embd);

    // experts of the Q4_K layers 8.., all resident at once
    const uint8_t ** slots = malloc(sizeof(*slots) * N_SWEEP);
    int32_t          ids[128];
    int              layer = 8;
    for (int i = 0; i < 128; i++) {
        ids[i] = i * 2;
    }
    const q4e_cache_layer * info = q4e_cache_layer_info(m->cache, layer);
    const int               n_ff = (int) (q4e_type_bytes(info->type[0], 256) ? info->bytes[0] / q4e_type_bytes(info->type[0], (uint64_t) n_embd) : 0);
    for (int i = 0; i < N_SWEEP / 128; i++) {
        // one layer per request, so that the slots of earlier requests stay valid while the cache is not full
        if (q4e_cache_layer_info(m->cache, layer + i)->type[0] != info->type[0] ||
            !q4e_cache_get(m->cache, layer + i, ids, 128, slots + i * 128)) {
            fprintf(stderr, "cache request failed\n");
            return 1;
        }
    }
    printf("experts: %s gate/up, %d x %d; output head: %s, %llu x %d; qkv: %s, %llu x %d\n", q4e_type_name(info->type[0]), n_ff, n_embd,
           q4e_type_name(out->type), (unsigned long long) out->dims[1], n_embd, q4e_type_name(qkv->type), (unsigned long long) qkv->dims[1], n_embd);
    printf("%8s %22s %22s %22s\n", "threads", "experts Gw/s (GB/s)", "output head Gw/s (ms)", "qkv Gw/s (ms)");

    static const int counts[] = { 1, 2, 4, 6, 8, 12 };
    for (size_t ic = 0; ic < sizeof(counts) / sizeof(counts[0]); ic++) {
        q4e_pool * pool = q4e_pool_create(counts[ic]);
        expert_ctx c    = { info, slots, &xq, n_embd, n_ff, malloc(sizeof(float) * (size_t) counts[ic] * 2 * (size_t) n_ff) };

        int    reps = 0;
        double t0   = now_s(), dt;
        do {
            q4e_pool_run(pool, N_SWEEP, 1, expert_task, &c);
            reps++;
        } while ((dt = now_s() - t0) < 0.5);
        double ew = (double) reps * N_SWEEP * 2 * n_ff * n_embd / dt / 1e9;
        double eb = (double) reps * N_SWEEP * (info->bytes[0] + info->bytes[1]) / dt / 1e9;

        reps = 0;
        t0   = now_s();
        do {
            q4e_matvec_mt(pool, out->type, q4e_model_data(m, out), n_embd, (int) out->dims[1], x, &xq, y);
            reps++;
        } while ((dt = now_s() - t0) < 0.5);
        double ow = (double) reps * (double) out->dims[1] * n_embd / dt / 1e9, oms = dt / reps * 1e3;

        reps = 0;
        t0   = now_s();
        do {
            q4e_matvec_mt(pool, qkv->type, q4e_model_data(m, qkv), n_embd, (int) qkv->dims[1], x, &xq, y);
            reps++;
        } while ((dt = now_s() - t0) < 0.5);
        double qw = (double) reps * (double) qkv->dims[1] * n_embd / dt / 1e9, qms = dt / reps * 1e3;

        printf("%8d %14.1f (%5.1f) %14.1f (%5.2f) %14.1f (%5.3f)\n", counts[ic], ew, eb, ow, oms, qw, qms);
        free(c.y);
        q4e_pool_free(pool);
    }
    q4e_model_close(m);
    return 0;
}

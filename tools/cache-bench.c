// loads the model under a memory limit, checks the expert cache against the file, then times a synthetic request pattern
// usage: cache-bench MODEL.gguf [limit_gib=10] [tokens=300] [zipf_s=1.0]
// the pattern is NOT the routing of the model: each layer picks its experts from a Zipf distribution with exponent zipf_s
#include "q4e_model.h"

#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/resource.h>
#include <time.h>
#include <unistd.h>

static double now_ms(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return ts.tv_sec * 1e3 + ts.tv_nsec / 1e6;
}

static uint64_t rng_state = 0x2545F4914F6CDD1Dull;
static uint64_t rng(void) {
    rng_state ^= rng_state << 13;
    rng_state ^= rng_state >> 7;
    rng_state ^= rng_state << 17;
    return rng_state;
}

static double max_rss_gib(void) {
    struct rusage ru;
    getrusage(RUSAGE_SELF, &ru);
    return ru.ru_maxrss / 1073741824.0;
}

// compares cached experts with a plain read of the file
static int check(q4e_model * m, int n_checks) {
    int       bad = 0;
    uint8_t * buf = NULL;
    size_t    cap = 0;
    for (int i = 0; i < n_checks; i++) {
        int             layer = (int) (rng() % m->n_layer);
        int32_t         id    = (int32_t) (rng() % m->n_expert);
        const uint8_t * slot;
        if (!q4e_cache_get(m->cache, layer, &id, 1, &slot)) {
            return -1;
        }
        const q4e_cache_layer * l = q4e_cache_layer_info(m->cache, layer);
        for (int p = 0; p < Q4E_EXPERT_PARTS; p++) {
            if (l->bytes[p] > cap) {
                cap = l->bytes[p];
                buf = realloc(buf, cap);
            }
            if (pread(m->gguf->fd, buf, l->bytes[p], (off_t) (l->file_off[p] + (uint64_t) id * l->bytes[p])) != (ssize_t) l->bytes[p] ||
                memcmp(buf, slot + l->slot_off[p], l->bytes[p]) != 0) {
                bad++;
            }
        }
    }
    free(buf);
    return bad;
}

int main(int argc, char ** argv) {
    if (argc < 2) {
        fprintf(stderr, "usage: %s MODEL.gguf [limit_gib] [tokens] [zipf_s]\n", argv[0]);
        return 1;
    }
    double limit_gib = argc > 2 ? atof(argv[2]) : 10.0;
    int    n_tokens  = argc > 3 ? atoi(argv[3]) : 300;
    double zipf_s    = argc > 4 ? atof(argv[4]) : 1.0;

    q4e_params params = q4e_params_default();
    params.mem_limit  = (uint64_t) (limit_gib * 1073741824.0);

    char        err[256];
    double      t0 = now_ms();
    q4e_model * m  = q4e_model_open(argv[1], NULL, &params, err, sizeof(err));
    if (!m) {
        fprintf(stderr, "%s\n", err);
        return 1;
    }
    printf("load %.0f ms: %u layers, %u experts, %u used; dense %.2f GiB wired; cache %.2f GiB, %d slots (%.0f%% of the experts); reserve %.2f GiB\n",
           now_ms() - t0, m->n_layer, m->n_expert, m->n_expert_used, m->dense_bytes / 1073741824.0,
           q4e_cache_bytes(m->cache) / 1073741824.0, q4e_cache_n_slots(m->cache),
           100.0 * q4e_cache_n_slots(m->cache) / (m->n_layer * m->n_expert), params.runtime_reserve / 1073741824.0);

    int bad = check(m, 200);
    printf("cache check, 200 random experts: %s\n", bad == 0 ? "ok" : "MISMATCH");
    if (bad != 0) {
        return 1;
    }

    // Zipf over a random order of the experts of each layer
    int       ne   = (int) m->n_expert, nu = (int) m->n_expert_used;
    double *  cdf  = malloc(sizeof(double) * (size_t) ne);
    int32_t * perm = malloc(sizeof(int32_t) * (size_t) (m->n_layer * m->n_expert));
    double    sum  = 0;
    for (int i = 0; i < ne; i++) {
        sum   += 1.0 / pow(i + 1, zipf_s);
        cdf[i] = sum;
    }
    for (uint32_t il = 0; il < m->n_layer; il++) {
        int32_t * p = perm + il * m->n_expert;
        for (int i = 0; i < ne; i++) {
            p[i] = i;
        }
        for (int i = ne - 1; i > 0; i--) {
            int     j = (int) (rng() % (uint64_t) (i + 1));
            int32_t t = p[i];
            p[i] = p[j];
            p[j] = t;
        }
    }

    q4e_cache_stats  s0 = q4e_cache_get_stats(m->cache);
    const uint8_t ** slots = malloc(sizeof(*slots) * (size_t) nu);
    int32_t *        ids   = malloc(sizeof(int32_t) * (size_t) nu);
    int              half  = n_tokens / 2;
    q4e_cache_stats  s_half = s0;
    double           t_half = 0;
    t0 = now_ms();
    for (int tok = 0; tok < n_tokens; tok++) {
        if (tok == half) {
            s_half = q4e_cache_get_stats(m->cache);
            t_half = now_ms();
        }
        for (uint32_t il = 0; il < m->n_layer; il++) {
            for (int k = 0; k < nu;) {
                double u  = (double) (rng() >> 11) / 9007199254740992.0 * sum;
                int    lo = 0, hi = ne - 1;
                while (lo < hi) {
                    int mid = (lo + hi) / 2;
                    if (cdf[mid] < u) {
                        lo = mid + 1;
                    } else {
                        hi = mid;
                    }
                }
                int32_t id  = perm[il * m->n_expert + (uint32_t) lo];
                bool    dup = false;
                for (int j = 0; j < k; j++) {
                    dup |= ids[j] == id;
                }
                if (!dup) {
                    ids[k++] = id;
                }
            }
            if (!q4e_cache_get(m->cache, (int) il, ids, nu, slots)) {
                fprintf(stderr, "cache request failed\n");
                return 1;
            }
        }
    }
    double          t1 = now_ms();
    q4e_cache_stats s1 = q4e_cache_get_stats(m->cache);
    uint64_t        h = s1.hits - s_half.hits, mi = s1.misses - s_half.misses;
    printf("synthetic Zipf s=%.2f, %d tokens: first half %.1f ms/token; second half %.1f ms/token, hit rate %.1f%%, %.1f misses/token, %llu evictions in all\n",
           zipf_s, n_tokens, (t_half - t0) / half, (t1 - t_half) / (n_tokens - half), 100.0 * h / (double) (h + mi),
           (double) mi / (n_tokens - half), (unsigned long long) s1.evictions);
    printf("reads: %.1f GiB at %.0f MiB/s\n", (s1.read_bytes - s0.read_bytes) / 1073741824.0,
           (s1.read_bytes - s0.read_bytes) / 1048576.0 / ((s1.read_ns - s0.read_ns) / 1e9));

    // Engram: 16 rows per token; token embedding: 1 row per token
    float * row = malloc(sizeof(float) * 4096);
    t0 = now_ms();
    for (int i = 0; i < 16 * 500; i++) {
        if (!q4e_model_read_row(m, m->ple, rng() % m->ple->dims[1], row)) {
            fprintf(stderr, "Engram read failed\n");
            return 1;
        }
    }
    double t_ple = (now_ms() - t0) / 500;
    t0 = now_ms();
    for (int i = 0; i < 500; i++) {
        if (!q4e_model_read_row(m, m->token_embd, rng() % m->token_embd->dims[1], row)) {
            fprintf(stderr, "token embedding read failed\n");
            return 1;
        }
    }
    printf("rows from SSD, random and cold: Engram %.2f ms/token (16 rows), token embedding %.3f ms/token\n", t_ple, (now_ms() - t0) / 500);
    printf("peak resident memory %.2f GiB (limit %.1f GiB)\n", max_rss_gib(), limit_gib);
    q4e_model_close(m);
    return 0;
}

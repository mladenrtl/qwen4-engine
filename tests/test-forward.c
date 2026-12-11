// runs the engine over the tokens of a reference dump (see ref/dump.cpp) and compares the tapped values with it
// usage: test-forward MODEL.gguf DUMP.bin [--exact] [--coarse] [--layers] [--batch] [--gap N] [--no-gpu]
// --batch evaluates the tokens between two compared positions in chunks; the tensors inside the layers are then not compared
// --gap N (with --batch) compares only positions at least N tokens apart, so that each chunk is long enough for the GPU (64)
#include "q4e_ctx.h"

#include <fcntl.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <sys/resource.h>
#include <sys/stat.h>
#include <time.h>
#include <unistd.h>

#define MAX_NAMES 64

typedef struct {
    int32_t       pos;
    char          name[64];
    int32_t       layer;
    int64_t       n;
    const float * data;
    bool          used;
} record;

typedef struct {
    char   name[64];
    int    count;
    int    n_bad_size;
    double max_err;
    int    max_layer;
    double sum_err;
} name_stat;

typedef struct {
    record *  recs;
    size_t    n_recs;
    int32_t   pos;
    bool      per_layer;
    name_stat stats[MAX_NAMES];
    int       n_stats;
} cmp_state;

static void on_tap(void * ud, const char * name, int layer, const float * data, int n) {
    cmp_state * st = ud;
    // the first record of this name and layer that was not compared yet
    record * r = NULL;
    for (size_t i = 0; i < st->n_recs; i++) {
        record * q = &st->recs[i];
        if (q->pos == st->pos && q->layer == layer && !q->used && strcmp(q->name, name) == 0) {
            r = q;
            break;
        }
    }
    if (!r) {
        return;
    }
    r->used = true;
    name_stat * s = NULL;
    for (int i = 0; i < st->n_stats; i++) {
        if (strcmp(st->stats[i].name, name) == 0) {
            s = &st->stats[i];
        }
    }
    if (!s && st->n_stats < MAX_NAMES) {
        s = &st->stats[st->n_stats++];
        memset(s, 0, sizeof(*s));
        snprintf(s->name, sizeof(s->name), "%s", name);
    }
    if (!s) {
        return;
    }
    if (r->n != n) {
        s->n_bad_size++;
        return;
    }
    double num = 0, den = 0;
    for (int i = 0; i < n; i++) {
        const double d = (double) data[i] - r->data[i];
        num += d * d;
        den += (double) r->data[i] * r->data[i];
    }
    const double e = sqrt(num / (den > 0 ? den : 1));
    s->count++;
    s->sum_err += e;
    if (e > s->max_err) {
        s->max_err   = e;
        s->max_layer = layer;
    }
    if (st->per_layer) {
        printf("    pos %d %-24s layer %3d  err %.2e\n", st->pos, name, layer, e);
    }
}

// KL(reference || engine) of the next-token distributions, in nats
static double kl_div(const float * ref, const float * got, int n) {
    double mr = -INFINITY, mg = -INFINITY;
    for (int i = 0; i < n; i++) {
        mr = ref[i] > mr ? ref[i] : mr;
        mg = got[i] > mg ? got[i] : mg;
    }
    double zr = 0, zg = 0;
    for (int i = 0; i < n; i++) {
        zr += exp(ref[i] - mr);
        zg += exp(got[i] - mg);
    }
    const double lr = mr + log(zr), lg = mg + log(zg);
    double kl = 0;
    for (int i = 0; i < n; i++) {
        const double p = exp(ref[i] - lr);
        if (p > 1e-12) {
            kl += p * ((ref[i] - lr) - (got[i] - lg));
        }
    }
    return kl;
}

static int argmax(const float * x, int n) {
    int best = 0;
    for (int i = 1; i < n; i++) {
        if (x[i] > x[best]) {
            best = i;
        }
    }
    return best;
}

int main(int argc, char ** argv) {
    if (argc < 3) {
        fprintf(stderr, "usage: %s MODEL.gguf DUMP.bin [--exact] [--layers]\n", argv[0]);
        return 1;
    }
    q4e_ctx_params cp = q4e_ctx_params_default();
    cmp_state      st = { 0 };
    bool           batch = false, gpu = true;
    int            gap   = 1;
    for (int i = 3; i < argc; i++) {
        if (strcmp(argv[i], "--gap") == 0 && i + 1 < argc) {
            gap   = atoi(argv[++i]);
            batch = true;
            continue;
        }
        gpu          &= strcmp(argv[i], "--no-gpu") != 0;
        cp.exact     |= strcmp(argv[i], "--exact") == 0;
        cp.fine      &= strcmp(argv[i], "--coarse") != 0;
        batch        |= strcmp(argv[i], "--batch") == 0;
        st.per_layer |= strcmp(argv[i], "--layers") == 0;
    }

    int         fd = open(argv[2], O_RDONLY);
    struct stat sb;
    if (fd < 0 || fstat(fd, &sb) != 0) {
        fprintf(stderr, "cannot open %s\n", argv[2]);
        return 1;
    }
    const uint8_t * map = mmap(NULL, (size_t) sb.st_size, PROT_READ, MAP_PRIVATE, fd, 0);
    if (map == MAP_FAILED || memcmp(map, "Q4D1", 4) != 0) {
        fprintf(stderr, "%s is not a dump\n", argv[2]);
        return 1;
    }
    int32_t n_tokens;
    memcpy(&n_tokens, map + 4, 4);
    const int32_t * tokens = (const int32_t *) (const void *) (map + 8);
    size_t          off    = 8 + 4 * (size_t) n_tokens, cap = 0;
    while (off + 108 <= (size_t) sb.st_size) {
        if (st.n_recs == cap) {
            cap     = cap ? cap * 2 : 4096;
            st.recs = realloc(st.recs, cap * sizeof(record));
        }
        record * r = &st.recs[st.n_recs++];
        int64_t  ne[4];
        memcpy(&r->pos, map + off, 4);
        memcpy(r->name, map + off + 4, 64);
        memcpy(&r->layer, map + off + 68, 4);
        memcpy(ne, map + off + 76, 32);
        r->n    = ne[0] * ne[1] * ne[2] * ne[3];
        r->data = (const float *) (const void *) (map + off + 108);
        r->used = false;
        off    += 108 + 4 * (size_t) r->n;
    }

    char        err[256] = { 0 };
    q4e_params  mp = q4e_params_default();
    mp.runtime_reserve = q4e_reserve_for_ctx(cp.n_ctx);
    mp.gpu             = gpu && !cp.exact; // exact mode never uses the GPU, so it need not reserve memory for it
    q4e_model * m  = q4e_model_open(argv[1], NULL, &mp, err, sizeof(err));
    if (!m) {
        fprintf(stderr, "%s\n", err);
        return 1;
    }
    q4e_ctx * c = q4e_ctx_create(m, &cp, err, sizeof(err));
    if (!c) {
        fprintf(stderr, "%s\n", err);
        return 1;
    }
    q4e_ctx_set_tap(c, on_tap, &st);
    printf("%d tokens, %zu reference records, mode %s, context state %.0f MiB\n", n_tokens, st.n_recs, cp.exact ? "exact" : batch ? "fast, batched" : "fast",
           q4e_ctx_bytes(c) / 1048576.0);

    int             n_same = 0, n_cmp = 0;
    double          kl_sum = 0, kl_max = 0;
    const bool      quiet = st.n_recs > 64 && !st.per_layer;
    struct timespec t0, t1;
    clock_gettime(CLOCK_MONOTONIC, &t0);
    for (int32_t i = 0; i < n_tokens; i++) {
        if (batch) {
            // up to the next position that has reference logits
            int32_t next = n_tokens - 1;
            for (size_t k = 0; k < st.n_recs; k++) {
                const record * r = &st.recs[k];
                if (r->pos >= i + gap - 1 && r->pos < next && strcmp(r->name, "result_output") == 0) {
                    next = r->pos;
                }
            }
            st.pos = next;
            if (!q4e_eval_batch(c, tokens + i, next - i + 1)) {
                fprintf(stderr, "eval failed at token %d\n", i);
                return 1;
            }
            i = next;
        } else {
            st.pos = i;
            if (!q4e_eval(c, tokens[i])) {
                fprintf(stderr, "eval failed at token %d\n", i);
                return 1;
            }
        }
        for (size_t k = 0; k < st.n_recs; k++) {
            const record * r = &st.recs[k];
            if (r->pos == i && strcmp(r->name, "result_output") == 0) {
                const int ref = argmax(r->data, (int) r->n), got = argmax(q4e_logits(c), q4e_n_vocab(c));
                const double kl = kl_div(r->data, q4e_logits(c), (int) r->n);
                if (quiet) {
                    if (ref != got) {
                        printf("  token %d: next token llama.cpp %d, engine %d, KL %.4f\n", i, ref, got, kl);
                    }
                } else {
                    printf("  token %d: next token llama.cpp %d, engine %d %s (KL %.5f)\n", i, ref, got, ref == got ? "" : "DIFFERENT", kl);
                }
                kl_sum += kl;
                kl_max  = kl > kl_max ? kl : kl_max;
                n_same += ref == got;
                n_cmp++;
                break;
            }
        }
    }
    clock_gettime(CLOCK_MONOTONIC, &t1);
    const double sec = (double) (t1.tv_sec - t0.tv_sec) + (double) (t1.tv_nsec - t0.tv_nsec) / 1e9;

    printf("%-24s %6s %12s %12s %10s\n", "tensor", "count", "mean err", "max err", "at layer");
    for (int i = 0; i < st.n_stats; i++) {
        const name_stat * s = &st.stats[i];
        printf("%-24s %6d %12.2e %12.2e %10d%s\n", s->name, s->count, s->count ? s->sum_err / s->count : 0, s->max_err, s->max_layer,
               s->n_bad_size ? "  (some sizes differ)" : "");
    }
    q4e_cache_stats cs = q4e_cache_get_stats(m->cache);
    struct rusage   ru;
    getrusage(RUSAGE_SELF, &ru);
    printf("next token equal on %d of %d compared positions; KL divergence of the next-token distribution: mean %.5f, max %.5f nats\n", n_same, n_cmp,
           n_cmp ? kl_sum / n_cmp : 0.0, kl_max);
    printf("%.1f ms/token (%.2f tok/s), expert hits %.1f%%, read wait %.1f ms/token, peak resident %.2f GiB\n", sec * 1e3 / n_tokens, n_tokens / sec,
           100.0 * (double) cs.hits / (double) (cs.hits + cs.misses + 1), (double) cs.read_ns / 1e6 / n_tokens, ru.ru_maxrss / 1073741824.0);
    q4e_ctx_free(c);
    q4e_model_close(m);
    // on many positions a few different picks between close candidates are normal
    return n_same == n_cmp || (n_cmp > 16 && n_same * 100 >= n_cmp * 90) ? 0 : 1;
}

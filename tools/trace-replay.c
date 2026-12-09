// replays an expert request trace (see q4e_cache_create) through cache sizes and eviction rules, without the model
// usage: trace-replay TRACE [slot_bytes=1900544]
// prints, per cache size, the hit rate and the misses per layer pass for: the engine's clock rule, LRU, and the best
// possible rule (evict the expert that is needed farthest in the future); counted over the second half of the trace
#include <math.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define MAX_FREQ 3

typedef struct {
    int32_t  key;   // layer * n_expert + expert
    int32_t  req;   // request it belongs to
    int64_t  next;  // index of the next access of the same key, or INT64_MAX
} access;

typedef struct {
    uint64_t hits, misses;
} result;

enum { RULE_CLOCK, RULE_LRU, RULE_FREQ, RULE_BEST, N_RULES };

// RULE_FREQ: every expert, cached or not, has a use count that halves every half_life requests;
// the cached expert with the smallest count is evicted
// the count is kept as log2(count) + time / half_life, which stays comparable as time goes on
static result replay(const access * acc, int64_t n_acc, int64_t count_from, int32_t n_keys, int32_t n_slots, int rule, double half_life) {
    double * score = malloc(sizeof(double) * (size_t) n_keys);
    for (int32_t k = 0; k < n_keys; k++) {
        score[k] = -1e300;
    }
    int32_t * slot_of  = malloc(sizeof(int32_t) * (size_t) n_keys);
    int32_t * key_of   = malloc(sizeof(int32_t) * (size_t) n_slots);
    int32_t * last_req = malloc(sizeof(int32_t) * (size_t) n_slots); // slots of the current request are not evicted
    int64_t * stamp    = malloc(sizeof(int64_t) * (size_t) n_slots); // LRU: last access; best: next access
    uint8_t * freq     = calloc((size_t) n_slots, 1);
    result    r        = { 0, 0 };
    int32_t   n_used = 0, hand = 0;
    for (int32_t k = 0; k < n_keys; k++) {
        slot_of[k] = -1;
    }
    for (int64_t i = 0; i < n_acc; i++) {
        const access * a = &acc[i];
        int32_t        s = slot_of[a->key];
        if (rule == RULE_FREQ) {
            const double now = (double) a->req / half_life;
            const double old = score[a->key] - now; // log2 of the decayed count
            score[a->key] = (old < -60 ? 0.0 : log2(exp2(old) + 1.0)) + now;
        }
        if (s >= 0) {
            r.hits += i >= count_from;
            if (freq[s] < MAX_FREQ) {
                freq[s]++;
            }
        } else {
            r.misses += i >= count_from;
            if (n_used < n_slots) {
                s = n_used++;
            } else if (rule == RULE_CLOCK) {
                // the rule of src/cache.c: a use counter per slot, the hand takes a slot whose counter is zero
                for (;;) {
                    const int32_t h = hand;
                    hand = (hand + 1) % n_slots;
                    if (last_req[h] == a->req) {
                        continue;
                    }
                    if (freq[h] == 0) {
                        s = h;
                        break;
                    }
                    freq[h]--;
                }
            } else if (rule == RULE_FREQ) {
                double best = 1e300;
                for (int32_t h = 0; h < n_slots; h++) {
                    if (last_req[h] != a->req && score[key_of[h]] < best) {
                        best = score[key_of[h]];
                        s    = h;
                    }
                }
            } else {
                // LRU: the smallest last access; best: the largest next access
                int64_t best = rule == RULE_LRU ? INT64_MAX : -1;
                for (int32_t h = 0; h < n_slots; h++) {
                    if (last_req[h] == a->req) {
                        continue;
                    }
                    if (rule == RULE_LRU ? stamp[h] < best : stamp[h] > best) {
                        best = stamp[h];
                        s    = h;
                    }
                }
            }
            if (s < 0) {
                fprintf(stderr, "cache of %d slots is too small for one request\n", n_slots);
                exit(1);
            }
            if (s < n_used && key_of[s] >= 0 && slot_of[key_of[s]] == s) {
                slot_of[key_of[s]] = -1;
            }
            key_of[s]       = a->key;
            slot_of[a->key] = s;
            freq[s]         = 1;
        }
        last_req[s] = a->req;
        stamp[s]    = rule == RULE_BEST ? a->next : i;
    }
    free(slot_of);
    free(key_of);
    free(last_req);
    free(stamp);
    free(freq);
    free(score);
    return r;
}

int main(int argc, char ** argv) {
    if (argc < 2) {
        fprintf(stderr, "usage: %s TRACE [slot_bytes]\n", argv[0]);
        return 1;
    }
    const double slot_bytes = argc > 2 ? atof(argv[2]) : 1900544.0;
    FILE *       f = fopen(argv[1], "rb");
    char         magic[4];
    int32_t      head[2];
    if (!f || fread(magic, 1, 4, f) != 4 || memcmp(magic, "Q4ET", 4) != 0 || fread(head, 4, 2, f) != 2 || head[0] <= 0 || head[1] <= 0) {
        fprintf(stderr, "%s is not a trace\n", argv[1]);
        return 1;
    }
    const int32_t n_layers = head[0], n_expert = head[1], n_keys = n_layers * n_expert;

    access * acc = NULL;
    int64_t  n_acc = 0, cap = 0;
    int32_t  n_req = 0, rec[2];
    int32_t * ids  = malloc(sizeof(int32_t) * (size_t) n_expert);
    int       max_layer = 0;
    while (fread(rec, 4, 2, f) == 2) {
        if (rec[0] < 0 || rec[0] >= n_layers || rec[1] < 0 || rec[1] > n_expert || fread(ids, 4, (size_t) rec[1], f) != (size_t) rec[1]) {
            break;
        }
        max_layer = rec[0] > max_layer ? rec[0] : max_layer;
        for (int32_t k = 0; k < rec[1]; k++) {
            if (n_acc == cap) {
                cap = cap ? cap * 2 : 1 << 16;
                acc = realloc(acc, sizeof(access) * (size_t) cap);
            }
            acc[n_acc++] = (access) { rec[0] * n_expert + ids[k], n_req, INT64_MAX };
        }
        n_req++;
    }
    fclose(f);
    if (n_acc == 0) {
        fprintf(stderr, "the trace is empty\n");
        return 1;
    }
    // the next access of every access, for the best rule
    int64_t * next_of = malloc(sizeof(int64_t) * (size_t) n_keys);
    uint8_t * seen    = calloc((size_t) n_keys, 1);
    int32_t   n_distinct = 0;
    for (int32_t k = 0; k < n_keys; k++) {
        next_of[k] = INT64_MAX;
    }
    for (int64_t i = n_acc - 1; i >= 0; i--) {
        acc[i].next          = next_of[acc[i].key];
        next_of[acc[i].key] = i;
        n_distinct          += !seen[acc[i].key];
        seen[acc[i].key]     = 1;
    }

    const int     used_layers = max_layer + 1;
    const int64_t from        = n_acc / 2;
    const double  passes      = (double) (n_req - n_req / 2) / used_layers; // one pass = one request to every layer
    printf("%s: %d requests to %d layers (%.0f layer passes), %lld expert uses, %d different experts of %d (%.1f GiB)\n", argv[1], n_req, used_layers,
           (double) n_req / used_layers, (long long) n_acc, n_distinct, used_layers * n_expert, n_distinct * slot_bytes / 1073741824.0);
    printf("second half of the trace; slot %.0f bytes\n", slot_bytes);
    // half-lives of the use count, in layer passes (tokens while generating)
    static const double lives[] = { 0, 0, 16, 64, 256, 1024, 0 };
    static const int    rules[] = { RULE_CLOCK, RULE_LRU, RULE_FREQ, RULE_FREQ, RULE_FREQ, RULE_FREQ, RULE_BEST };
    printf("misses per layer pass\n%9s %7s | %7s %7s | %8s %8s %8s %8s | %7s\n", "cache GiB", "slots", "clock", "LRU", "count/16", "count/64", "count/256", "cnt/1024",
           "best");
    static const double sizes[] = { 3, 4, 5, 6, 6.5, 6.7, 7, 8, 10 };
    for (size_t k = 0; k < sizeof(sizes) / sizeof(sizes[0]); k++) {
        int32_t n_slots = (int32_t) (sizes[k] * 1073741824.0 / slot_bytes);
        if (n_slots > used_layers * n_expert) {
            n_slots = used_layers * n_expert;
        }
        printf("%9.1f %7d |", sizes[k], n_slots);
        for (int j = 0; j < 7; j++) {
            const result r = replay(acc, n_acc, from, n_keys, n_slots, rules[j], lives[j] * used_layers);
            printf(j < 2 ? " %7.1f" : j < 6 ? " %8.1f" : " | %7.1f\n", (double) r.misses / passes);
            if (j == 1) {
                printf(" |");
            }
        }
    }
    return 0;
}

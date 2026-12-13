// expert cache checks that need no model: a temporary file with 4 layers of 16 small experts, each byte set by a known
// pattern, read through a cache of 32 slots (a stream ring of 11, 5 residents per layer)
// usage: test-cache
#include "q4e_cache.h"

#include <fcntl.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

#define N_LAYER  4
#define N_EXPERT 16
#define PART     4096
#define SLOT     16384 // a slot is 3 parts rounded up to the cache's page

static int failed = 0;

static void check(const char * name, int ok) {
    printf("%s  %s\n", ok ? "ok  " : "FAIL", name);
    failed += !ok;
}

static uint8_t pattern(int layer, int expert, int part, int i) {
    return (uint8_t) (layer * 31 + expert * 7 + part * 3 + i * 13 + (i >> 8));
}

// the slot holds the expert's three parts, byte for byte
static int slot_ok(const q4e_cache * c, int layer, int expert, const uint8_t * slot) {
    const q4e_cache_layer * l = q4e_cache_layer_info(c, layer);
    for (int p = 0; p < Q4E_EXPERT_PARTS; p++) {
        for (int i = 0; i < PART; i++) {
            if (slot[l->slot_off[p] + (size_t) i] != pattern(layer, expert, p, i)) {
                return 0;
            }
        }
    }
    return 1;
}

int main(void) {
    char path[] = "/tmp/q4e-test-cache-XXXXXX";
    int  fd     = mkstemp(path);
    if (fd < 0) {
        perror("mkstemp");
        return 1;
    }
    unlink(path);
    // file layout: layer, then part, then expert
    q4e_cache_layer layers[N_LAYER];
    uint8_t *       buf = malloc(PART);
    uint64_t        off = 0;
    for (int il = 0; il < N_LAYER; il++) {
        memset(&layers[il], 0, sizeof(layers[il]));
        layers[il].fd       = fd;
        layers[il].n_expert = N_EXPERT;
        for (int p = 0; p < Q4E_EXPERT_PARTS; p++) {
            layers[il].file_off[p] = off;
            layers[il].bytes[p]    = PART;
            for (int e = 0; e < N_EXPERT; e++) {
                for (int i = 0; i < PART; i++) {
                    buf[i] = pattern(il, e, p, i);
                }
                if (pwrite(fd, buf, PART, (off_t) off) != PART) {
                    perror("pwrite");
                    return 1;
                }
                off += PART;
            }
        }
    }
    free(buf);

    q4e_cache * c = q4e_cache_create(layers, N_LAYER, 32 * SLOT, 4, false, NULL);
    check("cache of 32 slots", c != NULL && q4e_cache_n_slots(c) == 32);
    if (!c) {
        return 1;
    }

    // a long prompt chunk: every expert of every layer in stream mode; each layer keeps 5 residents (the first 5 it
    // asked for), the other 11 go through the ring, which the next layer overwrites
    int32_t all[N_EXPERT];
    for (int e = 0; e < N_EXPERT; e++) {
        all[e] = e;
    }
    const uint8_t * out[N_EXPERT];
    int             data_ok = 1;
    for (int il = 0; il < N_LAYER; il++) {
        bool fresh[N_EXPERT];
        if (!q4e_cache_start(c, il, all, N_EXPERT, out, fresh, true) || !q4e_cache_finish(c)) {
            data_ok = 0;
            break;
        }
        for (int e = 0; e < N_EXPERT; e++) {
            data_ok &= slot_ok(c, il, e, out[e]);
        }
    }
    check("stream mode: every expert of every layer read correctly", data_ok);

    // the last layer's ring entries are still there: keeping 15, 14, 13 moves them into resident slots of layer 3
    const int32_t keep3[3] = { 15, 14, 13 };
    q4e_cache_stats s0 = q4e_cache_get_stats(c);
    int             moved = q4e_cache_keep(c, 3, keep3, 3);
    q4e_cache_stats s1 = q4e_cache_get_stats(c);
    check("keep moves 3 ring experts of the last layer", moved == 3 && s1.kept - s0.kept == 3);

    // layer 0's ring entries were overwritten by the later layers: nothing to move
    const int32_t keep0[2] = { 10, 11 };
    check("keep moves nothing that is no longer cached", q4e_cache_keep(c, 0, keep0, 2) == 0);

    // the kept experts are hits now, with the right data; they took the place of 3 of layer 3's 5 residents (0-4), so
    // asking for 0-4 and 13-15 gives 5 hits and 3 misses, and every slot holds its expert
    const int32_t ask[8] = { 0, 1, 2, 3, 4, 13, 14, 15 };
    s0 = q4e_cache_get_stats(c);
    int ok = q4e_cache_get(c, 3, ask, 8, out);
    s1 = q4e_cache_get_stats(c);
    data_ok = ok;
    for (int i = 0; ok && i < 8; i++) {
        data_ok &= slot_ok(c, 3, ask[i], out[i]);
    }
    check("after keep: 5 hits and 3 misses on layer 3", ok && s1.hits - s0.hits == 5 && s1.misses - s0.misses == 3);
    check("after keep: every slot holds its expert", data_ok);

    // the kept experts survive another stream chunk of the other layers (they are residents, not ring entries)
    data_ok = 1;
    for (int il = 0; il < 3; il++) {
        data_ok &= q4e_cache_start(c, il, all, N_EXPERT, out, NULL, true) && q4e_cache_finish(c);
    }
    s0 = q4e_cache_get_stats(c);
    ok = q4e_cache_get(c, 3, keep3, 3, out);
    s1 = q4e_cache_get_stats(c);
    for (int i = 0; ok && i < 3; i++) {
        data_ok &= slot_ok(c, 3, keep3[i], out[i]);
    }
    check("kept experts survive the ring of later stream requests", data_ok && ok && s1.hits - s0.hits == 3 && s1.misses == s0.misses);

    q4e_cache_free(c);
    close(fd);
    printf(failed ? "%d failed\n" : "all cache checks passed\n", failed);
    return failed ? 1 : 0;
}

#include "q4e_cache.h"

#include <pthread.h>
#include <stdatomic.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <time.h>
#include <unistd.h>

#define PAGE      16384
#define MAX_POOLS 8
#define MAX_FREQ  3

typedef struct {
    int32_t  layer; // -1 if the slot is free
    int32_t  expert;
    uint8_t  freq;
    uint32_t epoch; // the request that last used the slot; slots of the current request are not evicted
} slot_t;

// layers with experts of about the same size share a pool of equal slots
typedef struct {
    size_t    slot_bytes;
    uint64_t  host_bytes; // all experts of the layers of the pool
    int32_t   n_slots;
    int32_t   n_used;
    int32_t   hand;
    int32_t   n_stream; // the last n_stream slots: the ring of a request in stream mode (see q4e_cache_start)
    int32_t   ring;     // next ring slot, from 0
    int32_t   quota;    // residents per layer in stream mode
    int32_t   n_layers; // of the pool
    int32_t   n_expert; // most experts of a layer of the pool
    uint8_t * slab;
    slot_t *  slots;
} pool_t;

// one part of one expert, so that a single miss is still read in parallel
typedef struct {
    int32_t   layer;
    int32_t   expert;
    int32_t   part;
    uint8_t * dst;
} job_t;

struct q4e_cache {
    int               n_layers;
    q4e_cache_layer * layers;
    int *             layer_pool;
    int32_t **        map;   // map[layer][expert] is the slot, -1 if not cached
    int32_t *         n_res; // mapped experts per layer
    pool_t            pools[MAX_POOLS];
    int               n_pools;
    uint8_t *         slab;
    size_t            slab_bytes;
    uint32_t          epoch;
    q4e_cache_stats   stats;
    FILE *            trace;

    // read workers: the caller fills jobs, wakes the workers and reads along with them
    pthread_t *     threads;
    int             n_threads;
    pthread_mutex_t mutex;
    pthread_cond_t  cond_work;
    pthread_cond_t  cond_done;
    job_t *         jobs;
    int             jobs_cap;
    int             n_jobs;
    atomic_int      next_job;
    atomic_bool     io_error;
    uint64_t        generation;
    int             n_active;
    bool            stop;
    int             pend_layer; // layer of the request whose reads are running, -1 if none
    bool            fail_next;  // tests: the next request's reads fail
    bool            pend_prefetch; // the pending reads are a prefetch (q4e_cache_prefetch), not a request
};

static uint64_t now_ns(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (uint64_t) ts.tv_sec * 1000000000ull + (uint64_t) ts.tv_nsec;
}

static bool read_full(int fd, uint8_t * dst, size_t n, uint64_t off) {
    while (n > 0) {
        ssize_t r = pread(fd, dst, n, (off_t) off);
        if (r <= 0) {
            return false;
        }
        dst += r;
        off += (uint64_t) r;
        n   -= (size_t) r;
    }
    return true;
}

static void run_jobs(q4e_cache * c) {
    for (;;) {
        int i = atomic_fetch_add(&c->next_job, 1);
        if (i >= c->n_jobs) {
            break;
        }
        const job_t *           j = &c->jobs[i];
        const q4e_cache_layer * l = &c->layers[j->layer];
        const int p = j->part;
        if (!read_full(l->fd, j->dst + l->slot_off[p], l->bytes[p], l->file_off[p] + (uint64_t) j->expert * l->bytes[p])) {
            atomic_store(&c->io_error, true);
        }
    }
}

static void * worker(void * arg) {
    q4e_cache * c    = arg;
    uint64_t    seen = 0;
    pthread_mutex_lock(&c->mutex);
    for (;;) {
        while (!c->stop && c->generation == seen) {
            pthread_cond_wait(&c->cond_work, &c->mutex);
        }
        if (c->stop) {
            break;
        }
        seen = c->generation;
        c->n_active++;
        pthread_mutex_unlock(&c->mutex);
        run_jobs(c);
        pthread_mutex_lock(&c->mutex);
        c->n_active--;
        pthread_cond_signal(&c->cond_done);
    }
    pthread_mutex_unlock(&c->mutex);
    return NULL;
}

// starts the queued jobs on the read workers; without workers they are read in wait_jobs
static void start_jobs(q4e_cache * c) {
    if (c->n_jobs == 0) {
        return;
    }
    atomic_store(&c->io_error, false);
    atomic_store(&c->next_job, 0);
    if (c->n_threads > 0) {
        pthread_mutex_lock(&c->mutex);
        c->generation++;
        pthread_cond_broadcast(&c->cond_work);
        pthread_mutex_unlock(&c->mutex);
    }
}

// reads along with the workers until every job is done; returns after every worker is idle again, so the job list
// can be reused; read_ns counts only the time spent here, the reads that ran during other work are free
static bool wait_jobs(q4e_cache * c) {
    if (c->n_jobs == 0) {
        return true;
    }
    uint64_t t0 = now_ns();
    run_jobs(c);
    // all jobs are taken; a worker that wakes late must find none until the next start
    atomic_store(&c->next_job, 1 << 30);
    if (c->n_threads > 0) {
        pthread_mutex_lock(&c->mutex);
        while (c->n_active > 0) {
            pthread_cond_wait(&c->cond_done, &c->mutex);
        }
        pthread_mutex_unlock(&c->mutex);
    }
    c->stats.read_ns += now_ns() - t0;
    return !atomic_load(&c->io_error);
}

// frees a slot for reuse: the expert in it, if any, is no longer cached
static void unmap(q4e_cache * c, slot_t * slot, bool ring) {
    if (slot->layer >= 0) {
        c->map[slot->layer][slot->expert] = -1;
        c->n_res[slot->layer]--;
        *(ring ? &c->stats.ring_reuse : &c->stats.evictions) += 1;
        slot->layer = -1;
    }
}

// clock with a use counter: a slot is evicted when the hand finds its counter at zero
static int32_t alloc_slot(q4e_cache * c, pool_t * p) {
    // slots never handed out by the clock; the stream ring may have filled some of them
    while (p->n_used < p->n_slots) {
        const int32_t s    = p->n_used++;
        slot_t *      slot = &p->slots[s];
        if (slot->layer >= 0 && slot->epoch == c->epoch) {
            continue;
        }
        unmap(c, slot, false);
        return s;
    }
    for (int64_t step = 0; step < (int64_t) p->n_slots * (MAX_FREQ + 2); step++) {
        int32_t  s    = p->hand;
        slot_t * slot = &p->slots[s];
        p->hand = (p->hand + 1) % p->n_slots;
        if (slot->epoch == c->epoch) {
            continue;
        }
        if (slot->freq == 0) {
            unmap(c, slot, false);
            return s;
        }
        slot->freq--;
    }
    return -1;
}

// the next slot of the pool's stream ring that the current request does not use, or -1
static int32_t ring_slot(q4e_cache * c, pool_t * p) {
    for (int32_t i = 0; i < p->n_stream; i++) {
        const int32_t s    = p->n_slots - p->n_stream + p->ring;
        slot_t *      slot = &p->slots[s];
        p->ring            = (p->ring + 1) % p->n_stream;
        if (slot->layer >= 0 && slot->epoch == c->epoch) {
            continue;
        }
        unmap(c, slot, true);
        return s;
    }
    return -1;
}

q4e_cache * q4e_cache_create(const q4e_cache_layer * layers, int n_layers, size_t max_bytes, int n_threads, bool wire, const char * trace_path) {
    q4e_cache * c = calloc(1, sizeof(*c));
    if (!c) {
        return NULL;
    }
    pthread_mutex_init(&c->mutex, NULL);
    pthread_cond_init(&c->cond_work, NULL);
    pthread_cond_init(&c->cond_done, NULL);
    c->pend_layer = -1;
    c->n_layers   = n_layers;
    c->layers     = malloc(sizeof(*layers) * (size_t) n_layers);
    c->layer_pool = malloc(sizeof(int) * (size_t) n_layers);
    c->map        = calloc((size_t) n_layers, sizeof(*c->map));
    c->n_res      = calloc((size_t) n_layers, sizeof(int32_t));
    if (!c->layers || !c->layer_pool || !c->map || !c->n_res) {
        q4e_cache_free(c);
        return NULL;
    }
    memcpy(c->layers, layers, sizeof(*layers) * (size_t) n_layers);

    // a layer joins the first pool whose slots are at most 5% larger than its experts
    uint64_t host_total = 0;
    int      max_ids    = 0;
    for (int il = 0; il < n_layers; il++) {
        q4e_cache_layer * l    = &c->layers[il];
        size_t            size = 0;
        for (int p = 0; p < Q4E_EXPERT_PARTS; p++) {
            l->slot_off[p] = size;
            size          += l->bytes[p];
        }
        size = (size + PAGE - 1) / PAGE * PAGE;
        int ip = 0;
        for (; ip < c->n_pools; ip++) {
            size_t a = c->pools[ip].slot_bytes, b = size;
            if ((a > b ? a - b : b - a) * 20 <= (a > b ? a : b)) {
                break;
            }
        }
        if (ip == MAX_POOLS) {
            q4e_cache_free(c);
            return NULL;
        }
        if (ip == c->n_pools) {
            c->n_pools++;
        }
        pool_t * pool = &c->pools[ip];
        if (size > pool->slot_bytes) {
            pool->slot_bytes = size;
        }
        pool->host_bytes += (uint64_t) size * (uint64_t) l->n_expert;
        host_total       += (uint64_t) size * (uint64_t) l->n_expert;
        pool->n_layers++;
        pool->n_expert = l->n_expert > pool->n_expert ? l->n_expert : pool->n_expert;
        c->layer_pool[il] = ip;
        c->map[il]        = malloc(sizeof(int32_t) * (size_t) l->n_expert);
        if (!c->map[il]) {
            q4e_cache_free(c);
            return NULL;
        }
        for (int32_t e = 0; e < l->n_expert; e++) {
            c->map[il][e] = -1;
        }
        if (l->n_expert > max_ids) {
            max_ids = l->n_expert;
        }
    }

    // the budget is split by the size of the experts, so each pool caches the same share of its experts
    if (max_bytes > host_total) {
        max_bytes = (size_t) host_total;
    }
    for (int ip = 0; ip < c->n_pools; ip++) {
        pool_t * pool = &c->pools[ip];
        pool->n_slots = (int32_t) ((double) max_bytes * ((double) pool->host_bytes / (double) host_total) / (double) pool->slot_bytes);
        c->slab_bytes += (size_t) pool->n_slots * pool->slot_bytes;
        // the ring holds what a layer misses beyond its residents: n_stream >= n_expert - quota, quota = (n_slots - n_stream) / n_layers
        while (pool->n_stream < pool->n_slots / 2 &&
               pool->n_stream < pool->n_expert - (pool->n_slots - pool->n_stream) / pool->n_layers) {
            pool->n_stream++;
        }
        pool->quota = (pool->n_slots - pool->n_stream) / pool->n_layers;
    }
    if (c->slab_bytes == 0) {
        q4e_cache_free(c);
        return NULL;
    }
    c->slab = mmap(NULL, c->slab_bytes, PROT_READ | PROT_WRITE, MAP_ANON | MAP_PRIVATE, -1, 0);
    if (c->slab == MAP_FAILED) {
        c->slab = NULL;
        q4e_cache_free(c);
        return NULL;
    }
    if (wire && mlock(c->slab, c->slab_bytes) != 0) {
        fprintf(stderr, "q4e: cannot wire the expert cache, it stays pageable\n");
    }
    size_t off = 0;
    for (int ip = 0; ip < c->n_pools; ip++) {
        pool_t * pool = &c->pools[ip];
        pool->slab  = c->slab + off;
        off        += (size_t) pool->n_slots * pool->slot_bytes;
        pool->slots = malloc(sizeof(slot_t) * (size_t) (pool->n_slots ? pool->n_slots : 1));
        if (!pool->slots) {
            q4e_cache_free(c);
            return NULL;
        }
        for (int32_t s = 0; s < pool->n_slots; s++) {
            pool->slots[s] = (slot_t) { -1, -1, 0, 0 };
        }
    }

    c->jobs_cap = max_ids * Q4E_EXPERT_PARTS;
    c->jobs     = malloc(sizeof(job_t) * (size_t) c->jobs_cap);
    c->threads  = calloc((size_t) (n_threads > 0 ? n_threads : 1), sizeof(pthread_t));
    if (!c->jobs || !c->threads) {
        q4e_cache_free(c);
        return NULL;
    }
    // the caller reads too, so n_threads - 1 workers
    for (int i = 0; i < n_threads - 1; i++) {
        if (pthread_create(&c->threads[c->n_threads], NULL, worker, c) == 0) {
            c->n_threads++;
        }
    }
    if (trace_path) {
        c->trace = fopen(trace_path, "wb");
        if (c->trace) {
            int32_t head[2] = { n_layers, max_ids };
            fwrite("Q4ET", 1, 4, c->trace);
            fwrite(head, sizeof(int32_t), 2, c->trace);
        }
    }
    return c;
}

void q4e_cache_free(q4e_cache * c) {
    if (!c) {
        return;
    }
    q4e_cache_finish(c);
    pthread_mutex_lock(&c->mutex);
    c->stop = true;
    pthread_cond_broadcast(&c->cond_work);
    pthread_mutex_unlock(&c->mutex);
    for (int i = 0; i < c->n_threads; i++) {
        pthread_join(c->threads[i], NULL);
    }
    if (c->trace) {
        fclose(c->trace);
    }
    if (c->slab) {
        munmap(c->slab, c->slab_bytes);
    }
    for (int ip = 0; ip < c->n_pools; ip++) {
        free(c->pools[ip].slots);
    }
    if (c->map) {
        for (int il = 0; il < c->n_layers; il++) {
            free(c->map[il]);
        }
    }
    free(c->map);
    free(c->n_res);
    free(c->layers);
    free(c->layer_pool);
    free(c->jobs);
    free(c->threads);
    pthread_mutex_destroy(&c->mutex);
    pthread_cond_destroy(&c->cond_work);
    pthread_cond_destroy(&c->cond_done);
    free(c);
}

// the slots of a failed request may hold partial data
static void drop_jobs(q4e_cache * c, int layer) {
    pool_t *  pool = &c->pools[c->layer_pool[layer]];
    int32_t * map  = c->map[layer];
    for (int i = 0; i < c->n_jobs; i += Q4E_EXPERT_PARTS) {
        int32_t s = map[c->jobs[i].expert];
        map[c->jobs[i].expert] = -1;
        c->n_res[layer]--;
        pool->slots[s] = (slot_t) { -1, -1, 0, 0 };
    }
    c->n_jobs = 0;
}

bool q4e_cache_prefetch(q4e_cache * c, int layer) {
    if (layer < 0 || layer >= c->n_layers || c->pend_layer >= 0) {
        return false;
    }
    const q4e_cache_layer * l    = &c->layers[layer];
    pool_t *                pool = &c->pools[c->layer_pool[layer]];
    int32_t *               map  = c->map[layer];
    // the slots taken here belong to a new epoch, so the ring does not hand out the same slot twice in this prefetch
    c->epoch++;
    c->n_jobs = 0;
    for (int32_t e = 0; e < l->n_expert; e++) {
        if (map[e] >= 0) {
            continue;
        }
        // like a stream-mode miss, but residents are never evicted for a guess: when the ring is full the prefetch stops
        int32_t s = c->n_res[layer] < pool->quota && pool->n_used < pool->n_slots - pool->n_stream ? alloc_slot(c, pool) : ring_slot(c, pool);
        if (s < 0 || c->n_jobs + Q4E_EXPERT_PARTS > c->jobs_cap) {
            break;
        }
        pool->slots[s] = (slot_t) { layer, e, 0, c->epoch };
        map[e]         = s;
        c->n_res[layer]++;
        for (int p = 0; p < Q4E_EXPERT_PARTS; p++) {
            c->jobs[c->n_jobs++] = (job_t) { layer, e, p, pool->slab + (size_t) s * pool->slot_bytes };
        }
        c->stats.prefetched++;
        c->stats.read_bytes += l->bytes[0] + l->bytes[1] + l->bytes[2];
    }
    c->pend_layer    = layer;
    c->pend_prefetch = true;
    start_jobs(c);
    return true;
}

int q4e_cache_keep(q4e_cache * c, int layer, const int32_t * ids, int n) {
    if (layer < 0 || layer >= c->n_layers || c->pend_layer >= 0 || n <= 0) {
        return 0;
    }
    const q4e_cache_layer * l       = &c->layers[layer];
    pool_t *                pool    = &c->pools[c->layer_pool[layer]];
    int32_t *               map     = c->map[layer];
    const int32_t           res_end = pool->n_slots - pool->n_stream;
    if (pool->n_stream == 0 || l->n_expert > 1024) {
        return 0;
    }
    bool wanted[1024] = { false };
    for (int i = 0; i < n; i++) {
        if (ids[i] >= 0 && ids[i] < l->n_expert) {
            wanted[ids[i]] = true;
        }
    }
    // the residents of this layer that the list does not want, lowest use count first
    int32_t victims[1024];
    int     n_v = 0;
    for (int f = 0; f <= MAX_FREQ && n_v < 1024; f++) {
        for (int32_t s = 0; s < res_end && n_v < 1024; s++) {
            const slot_t * slot = &pool->slots[s];
            if (slot->layer == layer && slot->freq == f && !wanted[slot->expert]) {
                victims[n_v++] = s;
            }
        }
    }
    int moved = 0;
    for (int i = 0; i < n && moved < n_v; i++) {
        const int32_t e = ids[i];
        if (e < 0 || e >= l->n_expert || map[e] < res_end) {
            continue; // not cached, or already a resident
        }
        const int32_t r = map[e], v = victims[moved++];
        unmap(c, &pool->slots[v], false);
        memcpy(pool->slab + (size_t) v * pool->slot_bytes, pool->slab + (size_t) r * pool->slot_bytes, pool->slot_bytes);
        pool->slots[v]       = pool->slots[r];
        pool->slots[r].layer = -1;
        map[e]               = v;
        c->stats.kept++;
    }
    return moved;
}

bool q4e_cache_start(q4e_cache * c, int layer, const int32_t * ids, int n, const uint8_t ** out, bool * fresh, bool stream) {
    // a prefetch still reading is waited for here; if it failed, its experts are read again below as misses
    if (c->pend_layer >= 0 && c->pend_prefetch) {
        q4e_cache_finish(c);
    }
    if (layer < 0 || layer >= c->n_layers || c->pend_layer >= 0) {
        return false;
    }
    const q4e_cache_layer * l    = &c->layers[layer];
    pool_t *                pool = &c->pools[c->layer_pool[layer]];
    int32_t *               map  = c->map[layer];
    if (c->trace) {
        int32_t rec[2] = { layer, n };
        fwrite(rec, sizeof(int32_t), 2, c->trace);
        fwrite(ids, sizeof(int32_t), (size_t) n, c->trace);
    }
    c->epoch++;
    c->n_jobs = 0;
    // every cached expert of the request is marked first, so a miss below cannot take the slot of one needed later
    for (int i = 0; i < n; i++) {
        if (ids[i] >= 0 && ids[i] < l->n_expert && map[ids[i]] >= 0) {
            pool->slots[map[ids[i]]].epoch = c->epoch;
        }
    }
    bool ok = true;
    for (int i = 0; i < n && ok; i++) {
        int32_t e = ids[i];
        if (e < 0 || e >= l->n_expert) {
            ok = false;
            break;
        }
        int32_t s = map[e];
        if (s >= 0) {
            slot_t * slot = &pool->slots[s];
            if (slot->freq < MAX_FREQ) {
                slot->freq++;
            }
            slot->epoch = c->epoch;
            c->stats.hits++;
            if (fresh) {
                fresh[i] = false;
            }
        } else {
            s = -1;
            if (stream) {
                // a resident while the layer is under its share and never-used slots remain, else a ring slot
                if (c->n_res[layer] < pool->quota && pool->n_used < pool->n_slots - pool->n_stream) {
                    s = alloc_slot(c, pool);
                } else {
                    s = ring_slot(c, pool);
                }
            }
            if (s < 0) {
                s = alloc_slot(c, pool);
            }
            if (s < 0 || c->n_jobs + Q4E_EXPERT_PARTS > c->jobs_cap) {
                ok = false;
                break;
            }
            pool->slots[s] = (slot_t) { layer, e, 1, c->epoch };
            map[e]         = s;
            c->n_res[layer]++;
            for (int p = 0; p < Q4E_EXPERT_PARTS; p++) {
                c->jobs[c->n_jobs++] = (job_t) { layer, e, p, pool->slab + (size_t) s * pool->slot_bytes };
            }
            c->stats.misses++;
            if (fresh) {
                fresh[i] = true;
            }
            c->stats.read_bytes += l->bytes[0] + l->bytes[1] + l->bytes[2];
        }
        out[i] = pool->slab + (size_t) s * pool->slot_bytes;
    }
    if (!ok) {
        drop_jobs(c, layer);
        return false;
    }
    c->pend_layer = layer;
    start_jobs(c);
    return true;
}

bool q4e_cache_finish(q4e_cache * c) {
    if (c->pend_layer < 0) {
        return true;
    }
    const int layer = c->pend_layer;
    c->pend_layer   = -1;
    // a test can make the next request with reads fail, as after a disk error (a prefetch does not count)
    const bool fail = c->fail_next && c->n_jobs > 0 && !c->pend_prefetch;
    c->pend_prefetch = false;
    if (!wait_jobs(c) || fail) {
        c->fail_next = c->fail_next && !fail;
        drop_jobs(c, layer);
        return false;
    }
    return true;
}

bool q4e_cache_get(q4e_cache * c, int layer, const int32_t * ids, int n, const uint8_t ** out) {
    return q4e_cache_start(c, layer, ids, n, out, NULL, false) && q4e_cache_finish(c);
}

const q4e_cache_layer * q4e_cache_layer_info(const q4e_cache * c, int layer) {
    return layer >= 0 && layer < c->n_layers ? &c->layers[layer] : NULL;
}

q4e_cache_stats q4e_cache_get_stats(const q4e_cache * c) {
    return c->stats;
}

void q4e_cache_fail_next(q4e_cache * c) {
    c->fail_next = true;
}

const uint8_t * q4e_cache_slab(const q4e_cache * c) {
    return c->slab;
}

size_t q4e_cache_bytes(const q4e_cache * c) {
    return c->slab_bytes;
}

int32_t q4e_cache_n_slots(const q4e_cache * c) {
    int32_t n = 0;
    for (int ip = 0; ip < c->n_pools; ip++) {
        n += c->pools[ip].n_slots;
    }
    return n;
}

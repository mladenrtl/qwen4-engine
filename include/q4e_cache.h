#pragma once

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

#define Q4E_EXPERT_PARTS 3 // gate, up, down

// where the experts of one layer are in the model file, and in a cache slot
typedef struct {
    int      fd;                           // direct I/O descriptor of the file
    int32_t  n_expert;
    uint32_t type[Q4E_EXPERT_PARTS];       // tensor type of each part
    uint64_t file_off[Q4E_EXPERT_PARTS];   // offset of expert 0 of each part
    size_t   bytes[Q4E_EXPERT_PARTS];      // bytes of one expert of each part
    size_t   slot_off[Q4E_EXPERT_PARTS];   // offset of each part in a slot, set by q4e_cache_create
} q4e_cache_layer;

typedef struct {
    uint64_t hits;
    uint64_t misses;
    uint64_t evictions;   // experts dropped by the clock
    uint64_t ring_reuse;  // stream-ring slots overwritten (long prompt chunks, see q4e_cache_start)
    uint64_t prefetched;  // experts read ahead by q4e_cache_prefetch; a later request counts them as hits
    uint64_t kept;        // experts moved from the stream ring into a resident slot by q4e_cache_keep
    uint64_t read_bytes;
    uint64_t read_ns; // wall time spent waiting for the reads (not reads that ran during other work)
} q4e_cache_stats;

typedef struct q4e_cache q4e_cache;

// keeps the most used experts in one wired block of at most max_bytes; the layers are copied
// trace_path, if not NULL, records every request for offline replay
q4e_cache * q4e_cache_create(const q4e_cache_layer * layers, int n_layers, size_t max_bytes, int n_threads, bool wire, const char * trace_path);
void        q4e_cache_free(q4e_cache * c);

// makes the n experts of a layer resident and returns their slots in out; a missing expert is read from the file
// the slots stay valid until the next call
// returns false on a read error, or if the layer needs more distinct experts than its pool has slots
bool q4e_cache_get(q4e_cache * c, int layer, const int32_t * ids, int n, const uint8_t ** out);

// the same in two steps, to compute with the cached experts while the missing ones are read: start gives the slots
// at once and, if fresh is not NULL, marks in fresh[i] the experts whose slots are still being filled; finish waits
// for those reads (a slot marked fresh may not be read before it returns true); one request at a time
// stream: the request is one of a series that uses nearly every expert of every layer (a long prompt chunk), a cycle in which
// any eviction drops what is needed next; then each layer keeps a fixed share of residents and the other missing experts
// go through a ring of slots at the end of the pool, so the residents stay
bool q4e_cache_start(q4e_cache * c, int layer, const int32_t * ids, int n, const uint8_t ** out, bool * fresh, bool stream);
bool q4e_cache_finish(q4e_cache * c);

const q4e_cache_layer * q4e_cache_layer_info(const q4e_cache * c, int layer);
q4e_cache_stats         q4e_cache_get_stats(const q4e_cache * c);
size_t                  q4e_cache_bytes(const q4e_cache * c);  // size of the wired block
const uint8_t *         q4e_cache_slab(const q4e_cache * c);   // its start: every slot lies in it

// starts reading every expert of the layer that is not cached, as in stream mode but without evicting residents, and returns at
// once; the next q4e_cache_start waits for these reads first. For long prompt chunks, which use nearly every expert: called
// for layer L + 1 when layer L's experts are done, the reads run while the layer's attention and mixing are computed
bool q4e_cache_prefetch(q4e_cache * c, int layer);

// after a stream-mode request has been computed: the listed experts of the layer (most wanted first) that sit in the
// stream ring are copied into resident slots of the same layer, in place of residents not in the list (lowest use count
// first), so they survive the ring. No reads; each layer keeps its share. For the end of a long prompt chunk, whose
// last tokens predict what the next tokens need (TASKS.md 4.6). Returns the number of experts moved
int q4e_cache_keep(q4e_cache * c, int layer, const int32_t * ids, int n);

// for tests: the next request's reads fail as if the disk returned an error
void q4e_cache_fail_next(q4e_cache * c);
int32_t                 q4e_cache_n_slots(const q4e_cache * c); // over all pools

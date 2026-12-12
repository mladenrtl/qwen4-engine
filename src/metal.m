// the GPU path: zero-copy buffers over host memory and the matrix kernels of src/metal/kernels.metal

#include "q4e_gguf.h"
#include "q4e_metal.h"
#include "q4e_model.h" // Q4E_GPU_CHUNK_MAX

#include <stdio.h>
#include <string.h>
#include <unistd.h>

#ifdef Q4E_NO_METAL

q4e_metal * q4e_metal_create(char * err, size_t err_size) {
    snprintf(err, err_size, "built without Metal");
    return NULL;
}
void q4e_metal_free(q4e_metal * g) {
    (void) g;
}
bool q4e_metal_register(q4e_metal * g, const void * ptr, size_t len) {
    (void) g, (void) ptr, (void) len;
    return false;
}
bool q4e_metal_unregister(q4e_metal * g, const void * ptr, size_t len) {
    (void) g, (void) ptr, (void) len;
    return false;
}
bool q4e_metal_supports(uint32_t type) {
    (void) type;
    return false;
}
bool q4e_metal_matmul(q4e_metal * g, uint32_t type, const void * w, int n_cols, int n_rows, int n_in, const float * x, size_t x_stride,
                      float * y, size_t y_stride) {
    (void) g, (void) type, (void) w, (void) n_cols, (void) n_rows, (void) n_in, (void) x, (void) x_stride, (void) y, (void) y_stride;
    return false;
}
bool q4e_metal_moe(q4e_metal * g, const uint32_t type[3], const void * w, int n_embd, int n_ff, const q4e_metal_expert * table, int n_exp,
                   int max_count, const int32_t * idx, int n_pairs, const float * x, int T, float * gate, float * up, float * out, bool wait) {
    (void) g, (void) type, (void) w, (void) n_embd, (void) n_ff, (void) table, (void) n_exp, (void) max_count, (void) idx, (void) n_pairs;
    (void) x, (void) T, (void) gate, (void) up, (void) out, (void) wait;
    return false;
}
bool q4e_metal_wait(q4e_metal * g) {
    (void) g;
    return false;
}
bool q4e_metal_gdn(q4e_metal * g, float * state, int n_heads, int k_heads, int ds, int T, const float * x, size_t x_stride, const float * bg,
                   size_t bg_stride, float * y, size_t y_stride) {
    (void) g, (void) state, (void) n_heads, (void) k_heads, (void) ds, (void) T, (void) x, (void) x_stride, (void) bg, (void) bg_stride;
    (void) y, (void) y_stride;
    return false;
}
bool q4e_metal_attn(q4e_metal * g, int n_head, int n_head_kv, int d_head, int T, int pos0, const float * q, size_t q_stride, size_t q_head,
                    const void * kc, const void * vc, const int32_t * sel, int sel_w, const int32_t * cnt, float * o, size_t o_stride) {
    (void) g, (void) n_head, (void) n_head_kv, (void) d_head, (void) T, (void) pos0, (void) q, (void) q_stride, (void) q_head;
    (void) kc, (void) vc, (void) sel, (void) sel_w, (void) cnt, (void) o, (void) o_stride;
    return false;
}

#else

#import <Foundation/Foundation.h>
#import <Metal/Metal.h>

extern const char q4e_metal_src[];

typedef struct {
    int32_t  n_cols;
    int32_t  n_rows;
    int32_t  n_in;
    uint64_t row_bytes;
    uint64_t x_stride;
    uint64_t y_stride;
} mm_args; // q4e_mm_args in the shader

typedef struct {
    int32_t  n_cols;
    int32_t  n_rows;
    int32_t  part;
    int32_t  pad;
    uint64_t row_bytes;
    uint64_t x_stride;
    uint64_t y_stride;
} mm_id_args; // q4e_mm_id_args in the shader

typedef struct {
    uintptr_t base;
    size_t    len;
} region;

#define MAX_REGIONS 4096
#define N_MM        8
#define MAX_IN      (Q4E_GPU_CHUNK_MAX * 16) // inputs per product (a chunk times the experts per token), the size of the scale buffer

struct q4e_metal {
    void *   device;    // id<MTLDevice>, retained
    void *   queue;     // id<MTLCommandQueue>
    void *   mm[N_MM];  // id<MTLComputePipelineState> per type, in the order of mm_types
    void *   row_scale; // id<MTLComputePipelineState>
    void *   row_unscale;
    void *   mm_id[N_MM]; // id<MTLComputePipelineState> per type, experts
    void *   swiglu;
    void *   gdn;
    void *   attn;
    void *   last;        // id<MTLCommandBuffer> committed by q4e_metal_moe without waiting, or NULL
    void *   scale;     // id<MTLBuffer> [MAX_IN] scales of the input rows of the product in work
    void *   bufs[MAX_REGIONS];
    region   regions[MAX_REGIONS]; // sorted by base
    int      n_regions;
    size_t   max_len; // of any region so far: a region holding p starts at most this far before it
    size_t   page;
};

static const uint32_t     mm_types[N_MM] = { Q4E_T_Q8_0, Q4E_T_Q4_K, Q4E_T_Q5_K, Q4E_T_IQ4_XS, Q4E_T_BF16, Q4E_T_F16, Q4E_T_F32, Q4E_T_Q6_K };
static const char * const mm_names[N_MM] = { "q4e_mm_q8_0", "q4e_mm_q4_K", "q4e_mm_q5_K", "q4e_mm_iq4_xs", "q4e_mm_bf16", "q4e_mm_f16", "q4e_mm_f32", "q4e_mm_q6_K" };

#define N_AUX 5 // pipelines other than the products, created in q4e_metal_create

static int mm_index(uint32_t type) {
    for (int i = 0; i < N_MM; i++) {
        if (mm_types[i] == type) {
            return i;
        }
    }
    return -1;
}

bool q4e_metal_supports(uint32_t type) {
    return mm_index(type) >= 0;
}

q4e_metal * q4e_metal_create(char * err, size_t err_size) {
    @autoreleasepool {
        id<MTLDevice> dev = MTLCreateSystemDefaultDevice();
        if (!dev || !dev.hasUnifiedMemory || ![dev supportsFamily:MTLGPUFamilyApple7]) {
            snprintf(err, err_size, "no Apple GPU with unified memory and matrix instructions");
            return NULL;
        }
        MTLCompileOptions * opt = [MTLCompileOptions new];
        opt.languageVersion     = MTLLanguageVersion3_1;
        NSError *      e        = nil;
        id<MTLLibrary> lib      = [dev newLibraryWithSource:[NSString stringWithUTF8String:q4e_metal_src] options:opt error:&e];
        if (!lib) {
            snprintf(err, err_size, "shader compile failed: %s", e.localizedDescription.UTF8String);
            return NULL;
        }
        q4e_metal * g = calloc(1, sizeof(*g));
        if (!g) {
            snprintf(err, err_size, "out of memory");
            return NULL;
        }
        g->page   = (size_t) sysconf(_SC_PAGESIZE);
        g->device = (__bridge_retained void *) dev;
        g->queue  = (__bridge_retained void *) [dev newCommandQueue];
        for (int i = 0; i < N_MM; i++) {
            id<MTLFunction>             fn = [lib newFunctionWithName:[NSString stringWithUTF8String:mm_names[i]]];
            id<MTLComputePipelineState> ps = fn ? [dev newComputePipelineStateWithFunction:fn error:&e] : nil;
            if (!ps) {
                snprintf(err, err_size, "no pipeline for %s", mm_names[i]);
                q4e_metal_free(g);
                return NULL;
            }
            g->mm[i] = (__bridge_retained void *) ps;
        }
        const char * aux[N_AUX + N_MM] = { "q4e_row_scale", "q4e_row_unscale", "q4e_swiglu", "q4e_gdn_128", "q4e_attn_256" };
        void **      dst[N_AUX + N_MM] = { &g->row_scale, &g->row_unscale, &g->swiglu, &g->gdn, &g->attn };
        char         names[N_MM][32];
        for (int i = 0; i < N_MM; i++) {
            snprintf(names[i], sizeof(names[i]), "q4e_mm_id_%s", mm_names[i] + strlen("q4e_mm_"));
            aux[N_AUX + i] = names[i];
            dst[N_AUX + i] = &g->mm_id[i];
        }
        for (int i = 0; i < N_AUX + N_MM; i++) {
            id<MTLFunction>             fn = [lib newFunctionWithName:[NSString stringWithUTF8String:aux[i]]];
            id<MTLComputePipelineState> ps = fn ? [dev newComputePipelineStateWithFunction:fn error:&e] : nil;
            if (!ps) {
                snprintf(err, err_size, "no pipeline for %s", aux[i]);
                q4e_metal_free(g);
                return NULL;
            }
            *dst[i] = (__bridge_retained void *) ps;
        }
        id<MTLBuffer> sb = [dev newBufferWithLength:sizeof(float) * MAX_IN options:MTLResourceStorageModePrivate];
        if (!sb) {
            snprintf(err, err_size, "no GPU memory for the scale buffer");
            q4e_metal_free(g);
            return NULL;
        }
        g->scale = (__bridge_retained void *) sb;
        return g;
    }
}

void q4e_metal_free(q4e_metal * g) {
    if (!g) {
        return;
    }
    q4e_metal_wait(g); // pending work may still use the buffers released below
    for (int i = 0; i < g->n_regions; i++) {
        CFBridgingRelease(g->bufs[i]);
    }
    for (int i = 0; i < N_MM; i++) {
        if (g->mm[i]) {
            CFBridgingRelease(g->mm[i]);
        }
    }
    void * other[6] = { g->row_scale, g->row_unscale, g->scale, g->swiglu, g->gdn, g->attn };
    for (int i = 0; i < 6; i++) {
        if (other[i]) {
            CFBridgingRelease(other[i]);
        }
    }
    for (int i = 0; i < N_MM; i++) {
        if (g->mm_id[i]) {
            CFBridgingRelease(g->mm_id[i]);
        }
    }
    if (g->queue) {
        CFBridgingRelease(g->queue);
    }
    if (g->device) {
        CFBridgingRelease(g->device);
    }
    free(g);
}

// the registered region holding [p, p + n), or -1; regions of neighbouring tensors overlap where they share a page, so
// the search finds the last region starting at or before p, then checks every region that starts close enough to reach p
static int find_region(const q4e_metal * g, const void * p, size_t n) {
    const uintptr_t a  = (uintptr_t) p;
    int             lo = 0, hi = g->n_regions - 1, last = -1;
    while (lo <= hi) {
        const int mid = (lo + hi) / 2;
        if (g->regions[mid].base <= a) {
            last = mid;
            lo   = mid + 1;
        } else {
            hi = mid - 1;
        }
    }
    for (int i = last; i >= 0 && a - g->regions[i].base < g->max_len; i--) {
        if (a + n <= g->regions[i].base + g->regions[i].len) {
            return i;
        }
    }
    return -1;
}

bool q4e_metal_register(q4e_metal * g, const void * ptr, size_t len) {
    if (!g || !ptr || len == 0) {
        return false;
    }
    if (find_region(g, ptr, len) >= 0) {
        return true;
    }
    if (g->n_regions == MAX_REGIONS) {
        return false;
    }
    const uintptr_t base = (uintptr_t) ptr & ~(uintptr_t) (g->page - 1);
    const size_t    size = ((uintptr_t) ptr + len - base + g->page - 1) & ~(g->page - 1);
    id<MTLDevice>   dev  = (__bridge id<MTLDevice>) g->device;
    if (size > dev.maxBufferLength) {
        return false;
    }
    id<MTLBuffer> buf = [dev newBufferWithBytesNoCopy:(void *) base length:size options:MTLResourceStorageModeShared deallocator:nil];
    if (!buf) {
        return false;
    }
    // regions may overlap (pages shared by neighbours); a lookup finds one that holds the whole range
    int at = 0;
    while (at < g->n_regions && g->regions[at].base <= base) {
        at++;
    }
    memmove(&g->regions[at + 1], &g->regions[at], sizeof(region) * (size_t) (g->n_regions - at));
    memmove(&g->bufs[at + 1], &g->bufs[at], sizeof(void *) * (size_t) (g->n_regions - at));
    g->regions[at] = (region) { base, size };
    g->bufs[at]    = (__bridge_retained void *) buf;
    g->n_regions++;
    g->max_len = size > g->max_len ? size : g->max_len;
    return true;
}

bool q4e_metal_unregister(q4e_metal * g, const void * ptr, size_t len) {
    if (!g || !ptr || len == 0) {
        return false;
    }
    const uintptr_t base = (uintptr_t) ptr & ~(uintptr_t) (g->page - 1);
    const size_t    size = ((uintptr_t) ptr + len - base + g->page - 1) & ~(g->page - 1);
    for (int i = 0; i < g->n_regions; i++) {
        if (g->regions[i].base == base && g->regions[i].len == size) {
            CFBridgingRelease(g->bufs[i]);
            memmove(&g->regions[i], &g->regions[i + 1], sizeof(region) * (size_t) (g->n_regions - i - 1));
            memmove(&g->bufs[i], &g->bufs[i + 1], sizeof(void *) * (size_t) (g->n_regions - i - 1));
            g->n_regions--;
            return true;
        }
    }
    return false;
}

bool q4e_metal_matmul(q4e_metal * g, uint32_t type, const void * w, int n_cols, int n_rows, int n_in, const float * x, size_t x_stride,
                      float * y, size_t y_stride) {
    const int k = mm_index(type);
    if (!g || k < 0 || n_cols % 32 != 0 || n_rows <= 0 || n_in <= 0 || n_in > MAX_IN) {
        return false;
    }
    const size_t row_bytes = (size_t) q4e_type_bytes(type, (uint64_t) n_cols);
    const int    rw = find_region(g, w, row_bytes * (size_t) n_rows);
    const int    rx = find_region(g, x, sizeof(float) * (x_stride * (size_t) (n_in - 1) + (size_t) n_cols));
    const int    ry = find_region(g, y, sizeof(float) * (y_stride * (size_t) (n_in - 1) + (size_t) n_rows));
    if (rw < 0 || rx < 0 || ry < 0) {
        return false;
    }
    @autoreleasepool {
        id<MTLCommandQueue>          q   = (__bridge id<MTLCommandQueue>) g->queue;
        id<MTLCommandBuffer>         cb  = [q commandBuffer];
        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
        const mm_args                a   = { n_cols, n_rows, n_in, row_bytes, sizeof(float) * x_stride, y_stride };
        id<MTLBuffer>                bx  = (__bridge id<MTLBuffer>) g->bufs[rx], by = (__bridge id<MTLBuffer>) g->bufs[ry];
        id<MTLBuffer>                bs  = (__bridge id<MTLBuffer>) g->scale;
        const NSUInteger             ox = (uintptr_t) x - g->regions[rx].base, oy = (uintptr_t) y - g->regions[ry].base;
        // the three steps run in order: dispatches of one encoder are serial
        [enc setComputePipelineState:(__bridge id<MTLComputePipelineState>) g->row_scale];
        [enc setBytes:&a length:sizeof(a) atIndex:0];
        [enc setBuffer:bx offset:ox atIndex:1];
        [enc setBuffer:bs offset:0 atIndex:2];
        [enc dispatchThreadgroups:MTLSizeMake((NSUInteger) n_in, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];

        [enc setComputePipelineState:(__bridge id<MTLComputePipelineState>) g->mm[k]];
        [enc setBytes:&a length:sizeof(a) atIndex:0];
        [enc setBuffer:(__bridge id<MTLBuffer>) g->bufs[rw] offset:(uintptr_t) w - g->regions[rw].base atIndex:1];
        [enc setBuffer:bx offset:ox atIndex:2];
        [enc setBuffer:by offset:oy atIndex:3];
        [enc setBuffer:bs offset:0 atIndex:4];
        [enc setThreadgroupMemoryLength:8192 atIndex:0];
        [enc dispatchThreadgroups:MTLSizeMake((NSUInteger) (n_in + 31) / 32, (NSUInteger) (n_rows + 63) / 64, 1)
            threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];

        [enc setComputePipelineState:(__bridge id<MTLComputePipelineState>) g->row_unscale];
        [enc setBytes:&a length:sizeof(a) atIndex:0];
        [enc setBuffer:bs offset:0 atIndex:1];
        [enc setBuffer:by offset:oy atIndex:2];
        [enc dispatchThreadgroups:MTLSizeMake((NSUInteger) n_in, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        [enc endEncoding];
        [cb commit];
        [cb waitUntilCompleted];
        return cb.status == MTLCommandBufferStatusCompleted;
    }
}

// binds buffer index i to host pointer p, which lies in a registered region
static bool bind(q4e_metal * g, id<MTLComputeCommandEncoder> enc, const void * p, size_t n, int i) {
    const int r = find_region(g, p, n);
    if (r < 0) {
        return false;
    }
    [enc setBuffer:(__bridge id<MTLBuffer>) g->bufs[r] offset:(uintptr_t) p - g->regions[r].base atIndex:(NSUInteger) i];
    return true;
}

bool q4e_metal_wait(q4e_metal * g) {
    if (!g || !g->last) {
        return true;
    }
    id<MTLCommandBuffer> cb = CFBridgingRelease(g->last);
    g->last                 = NULL;
    [cb waitUntilCompleted];
    return cb.status == MTLCommandBufferStatusCompleted;
}

bool q4e_metal_moe(q4e_metal * g, const uint32_t type[3], const void * w, int n_embd, int n_ff, const q4e_metal_expert * table, int n_exp,
                   int max_count, const int32_t * idx, int n_pairs, const float * x, int T, float * gate, float * up, float * out, bool wait) {
    const int k0 = mm_index(type[0]), k1 = mm_index(type[1]), k2 = mm_index(type[2]);
    if (!g || k0 < 0 || k1 < 0 || k2 < 0 || n_embd % 32 != 0 || n_ff % 32 != 0 || n_exp <= 0 || max_count <= 0 || n_pairs > MAX_IN ||
        T > MAX_IN || T <= 0 || !q4e_metal_wait(g)) {
        return n_exp == 0;
    }
    const size_t rb_in  = (size_t) q4e_type_bytes(type[0], (uint64_t) n_embd);
    const size_t rb_out = (size_t) q4e_type_bytes(type[2], (uint64_t) n_ff);
    @autoreleasepool {
        id<MTLCommandQueue>          q   = (__bridge id<MTLCommandQueue>) g->queue;
        id<MTLCommandBuffer>         cb  = [q commandBuffer];
        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
        id<MTLBuffer>                bs  = (__bridge id<MTLBuffer>) g->scale;
        const size_t                 np  = (size_t) n_pairs;
        // the weights: one region holds the whole slab, so binding its start covers every offset in the table
        const int rw = find_region(g, w, 1);
        bool      ok = rw >= 0;

        // scales of the input rows (tokens)
        const mm_args sa = { n_embd, 0, T, 0, sizeof(float) * (size_t) n_embd, 0 };
        [enc setComputePipelineState:(__bridge id<MTLComputePipelineState>) g->row_scale];
        [enc setBytes:&sa length:sizeof(sa) atIndex:0];
        ok = ok && bind(g, enc, x, sizeof(float) * (size_t) T * (size_t) n_embd, 1);
        [enc setBuffer:bs offset:0 atIndex:2];
        [enc dispatchThreadgroups:MTLSizeMake((NSUInteger) T, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];

        // gate and up: pair p reads token idx[p], writes row p
        for (int part = 0; part < 2 && ok; part++) {
            const mm_id_args a = { n_embd, n_ff, part, 0, rb_in, sizeof(float) * (size_t) n_embd, (uint64_t) n_ff };
            [enc setComputePipelineState:(__bridge id<MTLComputePipelineState>) g->mm_id[part ? k1 : k0]];
            [enc setBytes:&a length:sizeof(a) atIndex:0];
            [enc setBuffer:(__bridge id<MTLBuffer>) g->bufs[rw] offset:0 atIndex:1];
            ok = bind(g, enc, x, sizeof(float) * (size_t) T * (size_t) n_embd, 2) && bind(g, enc, part ? up : gate, sizeof(float) * np * (size_t) n_ff, 3);
            [enc setBuffer:bs offset:0 atIndex:4];
            ok = ok && bind(g, enc, table, sizeof(q4e_metal_expert) * (size_t) n_exp, 5) && bind(g, enc, idx, sizeof(int32_t) * np, 6) &&
                 bind(g, enc, idx + np, sizeof(int32_t) * np, 7);
            [enc setThreadgroupMemoryLength:8192 atIndex:0];
            [enc dispatchThreadgroups:MTLSizeMake((NSUInteger) (max_count + 31) / 32, (NSUInteger) (n_ff + 63) / 64, (NSUInteger) n_exp)
                threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        }

        // gate = silu(gate) * up, for the pairs of these experts only
        const mm_id_args as = { n_ff, 0, 0, 0, 0, 0, 0 };
        [enc setComputePipelineState:(__bridge id<MTLComputePipelineState>) g->swiglu];
        [enc setBytes:&as length:sizeof(as) atIndex:0];
        ok = ok && bind(g, enc, table, sizeof(q4e_metal_expert) * (size_t) n_exp, 1) && bind(g, enc, gate, sizeof(float) * np * (size_t) n_ff, 2) &&
             bind(g, enc, up, sizeof(float) * np * (size_t) n_ff, 3);
        [enc dispatchThreadgroups:MTLSizeMake((NSUInteger) n_exp, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];

        // scales of the down inputs (pairs), then down: pair p reads row p, writes row idx[2 * np + p]
        const mm_args sd = { n_ff, 0, n_pairs, 0, sizeof(float) * (size_t) n_ff, 0 };
        [enc setComputePipelineState:(__bridge id<MTLComputePipelineState>) g->row_scale];
        [enc setBytes:&sd length:sizeof(sd) atIndex:0];
        ok = ok && bind(g, enc, gate, sizeof(float) * np * (size_t) n_ff, 1);
        [enc setBuffer:bs offset:0 atIndex:2];
        [enc dispatchThreadgroups:MTLSizeMake(np, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];

        const mm_id_args ad = { n_ff, n_embd, 2, 0, rb_out, sizeof(float) * (size_t) n_ff, (uint64_t) n_embd };
        [enc setComputePipelineState:(__bridge id<MTLComputePipelineState>) g->mm_id[k2]];
        [enc setBytes:&ad length:sizeof(ad) atIndex:0];
        if (ok) {
            [enc setBuffer:(__bridge id<MTLBuffer>) g->bufs[rw] offset:0 atIndex:1];
        }
        ok = ok && bind(g, enc, gate, sizeof(float) * np * (size_t) n_ff, 2) && bind(g, enc, out, sizeof(float) * np * (size_t) n_embd, 3);
        [enc setBuffer:bs offset:0 atIndex:4];
        ok = ok && bind(g, enc, table, sizeof(q4e_metal_expert) * (size_t) n_exp, 5) && bind(g, enc, idx + np, sizeof(int32_t) * np, 6) &&
             bind(g, enc, idx + 2 * np, sizeof(int32_t) * np, 7);
        [enc setThreadgroupMemoryLength:8192 atIndex:0];
        [enc dispatchThreadgroups:MTLSizeMake((NSUInteger) (max_count + 31) / 32, (NSUInteger) (n_embd + 63) / 64, (NSUInteger) n_exp)
            threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        [enc endEncoding];
        if (!ok) {
            return false; // nothing committed: a buffer was not registered
        }
        [cb commit];
        if (wait) {
            [cb waitUntilCompleted];
            return cb.status == MTLCommandBufferStatusCompleted;
        }
        g->last = (__bridge_retained void *) cb;
        return true;
    }
}

typedef struct {
    int32_t  n_heads;
    int32_t  k_heads;
    int32_t  ds;
    int32_t  T;
    uint64_t x_stride;
    uint64_t bg_stride;
    uint64_t y_stride;
} gdn_args; // q4e_gdn_args in the shader

bool q4e_metal_gdn(q4e_metal * g, float * state, int n_heads, int k_heads, int ds, int T, const float * x, size_t x_stride, const float * bg,
                   size_t bg_stride, float * y, size_t y_stride) {
    // one compiled size: a state of 128 (this model); other sizes run on the CPU
    if (!g || ds != 128 || n_heads <= 0 || k_heads <= 0 || T <= 0 || !q4e_metal_wait(g)) {
        return false;
    }
    const size_t n_k = (size_t) k_heads * (size_t) ds;
    @autoreleasepool {
        id<MTLCommandQueue>          q   = (__bridge id<MTLCommandQueue>) g->queue;
        id<MTLCommandBuffer>         cb  = [q commandBuffer];
        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
        const gdn_args               a   = { n_heads, k_heads, ds, T, x_stride, bg_stride, y_stride };
        [enc setComputePipelineState:(__bridge id<MTLComputePipelineState>) g->gdn];
        [enc setBytes:&a length:sizeof(a) atIndex:0];
        const bool ok = bind(g, enc, state, sizeof(float) * (size_t) n_heads * (size_t) ds * (size_t) ds, 1) &&
                        bind(g, enc, x, sizeof(float) * (x_stride * (size_t) (T - 1) + 2 * n_k + (size_t) n_heads * (size_t) ds), 2) &&
                        bind(g, enc, bg, sizeof(float) * (bg_stride * (size_t) (T - 1) + 128 + (size_t) n_heads), 3) &&
                        bind(g, enc, y, sizeof(float) * (y_stride * (size_t) (T - 1) + (size_t) n_heads * (size_t) ds), 4);
        const NSUInteger groups = (NSUInteger) n_heads * (NSUInteger) ds / 8; // 8 state rows per simdgroup, 4 simdgroups per threadgroup
        [enc dispatchThreadgroups:MTLSizeMake((groups + 3) / 4, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        [enc endEncoding];
        if (!ok) {
            return false;
        }
        [cb commit];
        [cb waitUntilCompleted];
        return cb.status == MTLCommandBufferStatusCompleted;
    }
}

typedef struct {
    int32_t  T;
    int32_t  pos0;
    int32_t  sel_w;
    int32_t  kvw;
    uint64_t q_stride;
    uint64_t q_head;
    uint64_t o_stride;
} attn_args; // q4e_attn_args in the shader

bool q4e_metal_attn(q4e_metal * g, int n_head, int n_head_kv, int d_head, int T, int pos0, const float * q, size_t q_stride, size_t q_head,
                    const void * kc, const void * vc, const int32_t * sel, int sel_w, const int32_t * cnt, float * o, size_t o_stride) {
    // one compiled shape: heads of 256, 8 query heads per key head (this model); others run on the CPU
    if (!g || d_head != 256 || n_head_kv <= 0 || n_head != 8 * n_head_kv || T <= 0 || pos0 < 0 || sel_w <= 0 || !q4e_metal_wait(g)) {
        return false;
    }
    const size_t kv_bytes = sizeof(uint16_t) * (size_t) (pos0 + T) * (size_t) n_head_kv * (size_t) d_head;
    @autoreleasepool {
        id<MTLCommandQueue>          q_  = (__bridge id<MTLCommandQueue>) g->queue;
        id<MTLCommandBuffer>         cb  = [q_ commandBuffer];
        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
        const attn_args              a   = { T, pos0, sel_w, n_head_kv * d_head, q_stride, q_head, o_stride };
        [enc setComputePipelineState:(__bridge id<MTLComputePipelineState>) g->attn];
        [enc setBytes:&a length:sizeof(a) atIndex:0];
        const bool ok = bind(g, enc, q, sizeof(float) * (q_stride * (size_t) (T - 1) + q_head * (size_t) (n_head - 1) + (size_t) d_head), 1) &&
                        bind(g, enc, kc, kv_bytes, 2) && bind(g, enc, vc, kv_bytes, 3) &&
                        bind(g, enc, sel, sizeof(int32_t) * (size_t) T * (size_t) sel_w, 4) && bind(g, enc, cnt, sizeof(int32_t) * (size_t) T, 5) &&
                        bind(g, enc, o, sizeof(float) * (o_stride * (size_t) (T - 1) + (size_t) n_head * (size_t) d_head), 6);
        [enc dispatchThreadgroups:MTLSizeMake((NSUInteger) T, (NSUInteger) n_head_kv, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        [enc endEncoding];
        if (!ok) {
            return false;
        }
        [cb commit];
        [cb waitUntilCompleted];
        return cb.status == MTLCommandBufferStatusCompleted;
    }
}

#endif

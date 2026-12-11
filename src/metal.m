// the GPU path: zero-copy buffers over host memory and the matrix kernels of src/metal/kernels.metal

#include "q4e_gguf.h"
#include "q4e_metal.h"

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
    uintptr_t base;
    size_t    len;
} region;

#define MAX_REGIONS 4096
#define N_MM        7
#define MAX_IN      4096 // inputs per product, the size of the scale buffer

struct q4e_metal {
    void *   device;    // id<MTLDevice>, retained
    void *   queue;     // id<MTLCommandQueue>
    void *   mm[N_MM];  // id<MTLComputePipelineState> per type, in the order of mm_types
    void *   row_scale; // id<MTLComputePipelineState>
    void *   row_unscale;
    void *   scale;     // id<MTLBuffer> [MAX_IN] scales of the input rows of the product in work
    void *   bufs[MAX_REGIONS];
    region   regions[MAX_REGIONS]; // sorted by base
    int      n_regions;
    size_t   max_len; // of any region so far: a region holding p starts at most this far before it
    size_t   page;
};

static const uint32_t     mm_types[N_MM] = { Q4E_T_Q8_0, Q4E_T_Q4_K, Q4E_T_Q5_K, Q4E_T_IQ4_XS, Q4E_T_BF16, Q4E_T_F16, Q4E_T_F32 };
static const char * const mm_names[N_MM] = { "q4e_mm_q8_0", "q4e_mm_q4_K", "q4e_mm_q5_K", "q4e_mm_iq4_xs", "q4e_mm_bf16", "q4e_mm_f16", "q4e_mm_f32" };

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
        const char * aux[2] = { "q4e_row_scale", "q4e_row_unscale" };
        void **      dst[2] = { &g->row_scale, &g->row_unscale };
        for (int i = 0; i < 2; i++) {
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
    for (int i = 0; i < g->n_regions; i++) {
        CFBridgingRelease(g->bufs[i]);
    }
    for (int i = 0; i < N_MM; i++) {
        if (g->mm[i]) {
            CFBridgingRelease(g->mm[i]);
        }
    }
    void * other[3] = { g->row_scale, g->row_unscale, g->scale };
    for (int i = 0; i < 3; i++) {
        if (other[i]) {
            CFBridgingRelease(other[i]);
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

#endif

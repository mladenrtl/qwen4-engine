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

struct q4e_metal {
    void *   device;    // id<MTLDevice>, retained
    void *   queue;     // id<MTLCommandQueue>
    void *   mm[5];     // id<MTLComputePipelineState> per type, in the order of mm_types
    void *   bufs[MAX_REGIONS];
    region   regions[MAX_REGIONS]; // sorted by base
    int      n_regions;
    size_t   page;
};

static const uint32_t     mm_types[5] = { Q4E_T_Q8_0, Q4E_T_Q4_K, Q4E_T_Q5_K, Q4E_T_IQ4_XS, Q4E_T_BF16 };
static const char * const mm_names[5] = { "q4e_mm_q8_0", "q4e_mm_q4_K", "q4e_mm_q5_K", "q4e_mm_iq4_xs", "q4e_mm_bf16" };

static int mm_index(uint32_t type) {
    for (int i = 0; i < 5; i++) {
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
        for (int i = 0; i < 5; i++) {
            id<MTLFunction>             fn = [lib newFunctionWithName:[NSString stringWithUTF8String:mm_names[i]]];
            id<MTLComputePipelineState> ps = fn ? [dev newComputePipelineStateWithFunction:fn error:&e] : nil;
            if (!ps) {
                snprintf(err, err_size, "no pipeline for %s", mm_names[i]);
                q4e_metal_free(g);
                return NULL;
            }
            g->mm[i] = (__bridge_retained void *) ps;
        }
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
    for (int i = 0; i < 5; i++) {
        if (g->mm[i]) {
            CFBridgingRelease(g->mm[i]);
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

// the registered region holding [p, p + n), or -1
static int find_region(const q4e_metal * g, const void * p, size_t n) {
    const uintptr_t a = (uintptr_t) p;
    int             lo = 0, hi = g->n_regions - 1;
    while (lo <= hi) {
        const int mid = (lo + hi) / 2;
        if (g->regions[mid].base > a) {
            hi = mid - 1;
        } else if (a >= g->regions[mid].base + g->regions[mid].len) {
            lo = mid + 1;
        } else {
            return a + n <= g->regions[mid].base + g->regions[mid].len ? mid : -1;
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
    return true;
}

bool q4e_metal_matmul(q4e_metal * g, uint32_t type, const void * w, int n_cols, int n_rows, int n_in, const float * x, size_t x_stride,
                      float * y, size_t y_stride) {
    const int k = mm_index(type);
    if (!g || k < 0 || n_cols % 32 != 0 || n_rows <= 0 || n_in <= 0) {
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
        [enc setComputePipelineState:(__bridge id<MTLComputePipelineState>) g->mm[k]];
        [enc setBytes:&a length:sizeof(a) atIndex:0];
        [enc setBuffer:(__bridge id<MTLBuffer>) g->bufs[rw] offset:(uintptr_t) w - g->regions[rw].base atIndex:1];
        [enc setBuffer:(__bridge id<MTLBuffer>) g->bufs[rx] offset:(uintptr_t) x - g->regions[rx].base atIndex:2];
        [enc setBuffer:(__bridge id<MTLBuffer>) g->bufs[ry] offset:(uintptr_t) y - g->regions[ry].base atIndex:3];
        [enc setThreadgroupMemoryLength:8192 atIndex:0];
        [enc dispatchThreadgroups:MTLSizeMake((NSUInteger) (n_in + 31) / 32, (NSUInteger) (n_rows + 63) / 64, 1)
            threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        [enc endEncoding];
        [cb commit];
        [cb waitUntilCompleted];
        return cb.status == MTLCommandBufferStatusCompleted;
    }
}

#endif

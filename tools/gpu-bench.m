// generation on the GPU, step 1 (task 4.4): is a one-token matrix product faster on the GPU than on the CPU here?
// usage: gpu-bench MODEL.gguf [limit_gib=4]
//
// Measures, with weights that do not fit in any cache:
// - read bandwidth of a 1 GiB buffer: the CPU (all pool threads, NEON) against a GPU kernel
// - the cost of a GPU round trip: an empty command buffer, and many small dispatches in one command buffer
// - Q8_0 one-token products of real weights, all 30 DeltaNet layers in turn (attn_qkv_gate, 765 MiB, and ssm_out,
//   255 MiB): the engine's CPU kernels (q4e_matvec_mt, 15-bit inputs) against a GPU matrix-vector kernel (float
//   input, one command buffer for all layers, and one command buffer per layer waited for each)
// Built by name only: make build/gpu-bench. The GPU kernel here is a measuring stick, not the engine's.

#include "q4e_model.h"
#include "q4e_pool.h"

#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include <arm_neon.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#include <unistd.h>

static double now_s(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return ts.tv_sec + ts.tv_nsec * 1e-9;
}

static const char * SRC =
    "#include <metal_stdlib>\n"
    "using namespace metal;\n"
    // grid-stride sum of float4s: one partial sum per thread
    "kernel void bw_read(device const float4 * x, device float * out, constant uint & n4,\n"
    "                    uint gid [[thread_position_in_grid]], uint gsz [[threads_per_grid]]) {\n"
    "    float4 s = 0;\n"
    "    for (uint i = gid; i < n4; i += gsz) s += x[i];\n"
    "    out[gid] = s.x + s.y + s.z + s.w;\n"
    "}\n"
    "kernel void nop(device float * out, uint gid [[thread_position_in_grid]]) { if (gid == 0) out[0] += 1; }\n"
    // Q8_0 matrix-vector: blocks of 32 int8 with one half scale (34 bytes); each simdgroup takes R rows, each lane a
    // quarter block (8 values), so a simdgroup step covers 8 blocks; the input is float
    "constant constexpr int R = 4;\n"
    "kernel void mv_q8_0(device const uchar * w, device const float * x, device float * y, constant int & n_cols,\n"
    "                    constant int & n_rows, uint tg [[threadgroup_position_in_grid]],\n"
    "                    ushort lane [[thread_index_in_simdgroup]], ushort sg [[simdgroup_index_in_threadgroup]]) {\n"
    "    const int r0 = ((int) tg * 2 + sg) * R;\n"
    "    if (r0 >= n_rows) return;\n"
    "    const int nb = n_cols / 32, part = lane % 4;\n"
    "    const ulong row_bytes = (ulong) nb * 34;\n"
    "    float acc[R] = { 0 };\n"
    "    for (int ib = lane / 4; ib < nb; ib += 8) {\n"
    "        device const float4 * xp = (device const float4 *) (x + ib * 32 + part * 8);\n"
    "        const float4 x0 = xp[0], x1 = xp[1];\n"
    "        for (int r = 0; r < R; r++) {\n"
    "            if (r0 + r >= n_rows) break;\n"
    "            device const uchar * b = w + (ulong) (r0 + r) * row_bytes + (ulong) ib * 34;\n"
    "            const float d = (float) *(device const half *) b;\n"
    "            device const char * q = (device const char *) (b + 2 + part * 8);\n"
    "            const float s = q[0] * x0.x + q[1] * x0.y + q[2] * x0.z + q[3] * x0.w\n"
    "                          + q[4] * x1.x + q[5] * x1.y + q[6] * x1.z + q[7] * x1.w;\n"
    "            acc[r] += d * s;\n"
    "        }\n"
    "    }\n"
    "    for (int r = 0; r < R; r++) {\n"
    "        const float s = simd_sum(acc[r]);\n"
    "        if (lane == 0 && r0 + r < n_rows) y[r0 + r] = s;\n"
    "    }\n"
    "}\n";

typedef struct {
    const float * x;
    size_t        n;
    float *       part; // one per thread, 64 bytes apart
} sum_ctx;

static void sum_task(void * vctx, int begin, int end, int thread) {
    sum_ctx *     c   = vctx;
    const size_t  per = c->n / 1024;
    float32x4_t   a0 = vdupq_n_f32(0), a1 = a0, a2 = a0, a3 = a0;
    for (int k = begin; k < end; k++) {
        const float * p = c->x + (size_t) k * per;
        for (size_t i = 0; i < per; i += 16) {
            a0 = vaddq_f32(a0, vld1q_f32(p + i));
            a1 = vaddq_f32(a1, vld1q_f32(p + i + 4));
            a2 = vaddq_f32(a2, vld1q_f32(p + i + 8));
            a3 = vaddq_f32(a3, vld1q_f32(p + i + 12));
        }
    }
    c->part[thread * 16] += vaddvq_f32(vaddq_f32(vaddq_f32(a0, a1), vaddq_f32(a2, a3)));
}

// a buffer over host memory that is not page-aligned: the pages around it, and the offset of ptr in them
static id<MTLBuffer> wrap(id<MTLDevice> dev, const void * ptr, size_t len, size_t * off) {
    const size_t pg = (size_t) getpagesize();
    uintptr_t    b  = (uintptr_t) ptr & ~(uintptr_t) (pg - 1), e = ((uintptr_t) ptr + len + pg - 1) & ~(uintptr_t) (pg - 1);
    *off            = (uintptr_t) ptr - b;
    return [dev newBufferWithBytesNoCopy:(void *) b length:e - b options:MTLResourceStorageModeShared deallocator:nil];
}

typedef struct {
    const char *       name;
    const q4e_tensor * t[64];
    id<MTLBuffer>      buf[64];
    size_t             off[64];
    int                n, cols, rows;
    double             bytes;
} weight_set;

int main(int argc, char ** argv) {
    @autoreleasepool {
        if (argc < 2) {
            fprintf(stderr, "usage: %s MODEL.gguf [limit_gib=4]\n", argv[0]);
            return 1;
        }
        q4e_params params = q4e_params_default();
        params.mem_limit  = (uint64_t) ((argc > 2 ? atof(argv[2]) : 4.0) * 1073741824.0);
        params.gpu        = false; // this tool makes its own device and buffers
        char        err[256];
        q4e_model * m = q4e_model_open(argv[1], NULL, &params, err, sizeof(err));
        if (!m) {
            fprintf(stderr, "%s\n", err);
            return 1;
        }
        q4e_pool * pool = q4e_pool_create(6);

        id<MTLDevice>       dev = MTLCreateSystemDefaultDevice();
        id<MTLCommandQueue> q   = [dev newCommandQueue];
        NSError *           e   = nil;
        id<MTLLibrary>      lib = [dev newLibraryWithSource:[NSString stringWithUTF8String:SRC] options:nil error:&e];
        if (!lib) {
            fprintf(stderr, "compile: %s\n", e.localizedDescription.UTF8String);
            return 1;
        }
        id<MTLComputePipelineState> p_bw  = [dev newComputePipelineStateWithFunction:[lib newFunctionWithName:@"bw_read"] error:&e];
        id<MTLComputePipelineState> p_nop = [dev newComputePipelineStateWithFunction:[lib newFunctionWithName:@"nop"] error:&e];
        id<MTLComputePipelineState> p_mv  = [dev newComputePipelineStateWithFunction:[lib newFunctionWithName:@"mv_q8_0"] error:&e];
        printf("GPU: %s; CPU: %d pool threads\n", dev.name.UTF8String, q4e_pool_n_threads(pool));

        // 1. read bandwidth, 1 GiB
        const size_t n  = (size_t) 1 << 28; // floats
        float *      big = NULL;
        posix_memalign((void **) &big, 16384, sizeof(float) * n);
        for (size_t i = 0; i < n; i++) {
            big[i] = (float) (i & 1023) * 1e-3f;
        }
        float   part[16 * 16] = { 0 };
        sum_ctx sc            = { big, n, part };
        double  best_cpu = 1e9, best_gpu = 1e9;
        for (int r = 0; r < 5; r++) {
            const double t0 = now_s();
            q4e_pool_run(pool, 1024, 16, sum_task, &sc);
            const double dt = now_s() - t0;
            best_cpu        = dt < best_cpu ? dt : best_cpu;
        }
        id<MTLBuffer>  bb    = [dev newBufferWithBytesNoCopy:big length:sizeof(float) * n options:MTLResourceStorageModeShared deallocator:nil];
        const uint     grid  = 1u << 20;
        id<MTLBuffer>  bout  = [dev newBufferWithLength:sizeof(float) * grid options:MTLResourceStorageModeShared];
        const uint32_t n4    = (uint32_t) (n / 4);
        for (int r = 0; r < 5; r++) {
            id<MTLCommandBuffer>         cb  = [q commandBuffer];
            id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
            [enc setComputePipelineState:p_bw];
            [enc setBuffer:bb offset:0 atIndex:0];
            [enc setBuffer:bout offset:0 atIndex:1];
            [enc setBytes:&n4 length:sizeof(n4) atIndex:2];
            [enc dispatchThreads:MTLSizeMake(grid, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            [enc endEncoding];
            const double t0 = now_s();
            [cb commit];
            [cb waitUntilCompleted];
            const double dt = now_s() - t0;
            best_gpu        = dt < best_gpu ? dt : best_gpu;
        }
        printf("read 1 GiB: CPU %.1f GB/s, GPU %.1f GB/s\n", sizeof(float) * n / best_cpu / 1e9, sizeof(float) * n / best_gpu / 1e9);

        // 2. round trips
        {
            const int    N  = 200;
            const double t0 = now_s();
            for (int i = 0; i < N; i++) {
                id<MTLCommandBuffer> cb = [q commandBuffer];
                [cb commit];
                [cb waitUntilCompleted];
            }
            const double t_empty = (now_s() - t0) / N;
            double       t1      = now_s();
            for (int i = 0; i < N; i++) {
                id<MTLCommandBuffer>         cb  = [q commandBuffer];
                id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
                [enc setComputePipelineState:p_nop];
                [enc setBuffer:bout offset:0 atIndex:0];
                [enc dispatchThreads:MTLSizeMake(32, 1, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
                [enc endEncoding];
                [cb commit];
                [cb waitUntilCompleted];
            }
            const double t_one = (now_s() - t1) / N;
            t1                 = now_s();
            for (int i = 0; i < 10; i++) {
                id<MTLCommandBuffer>         cb  = [q commandBuffer];
                id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
                [enc setComputePipelineState:p_nop];
                [enc setBuffer:bout offset:0 atIndex:0];
                for (int k = 0; k < 400; k++) {
                    [enc dispatchThreads:MTLSizeMake(32, 1, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
                }
                [enc endEncoding];
                [cb commit];
                [cb waitUntilCompleted];
            }
            const double t_many = (now_s() - t1) / 10;
            printf("round trip: empty command buffer %.0f us, one tiny dispatch %.0f us, 400 tiny dispatches in one buffer %.2f ms "
                   "(%.1f us each)\n",
                   t_empty * 1e6, t_one * 1e6, t_many * 1e3, t_many / 400 * 1e6);
        }

        // 3. Q8_0 products of real weights, all DeltaNet layers in turn
        weight_set sets[2] = { { .name = "attn_qkv_gate" }, { .name = "ssm_out" } };
        for (int s = 0; s < 2; s++) {
            weight_set * ws = &sets[s];
            for (int il = 0; il < (int) m->n_layer && ws->n < 64; il++) {
                char nm[96];
                snprintf(nm, sizeof(nm), "blk.%d.%s.weight", il, ws->name);
                const q4e_tensor * t = q4e_model_tensor(m, nm);
                if (!t || t->type != Q4E_T_Q8_0) {
                    continue;
                }
                ws->t[ws->n]   = t;
                ws->buf[ws->n] = wrap(dev, q4e_model_data(m, t), (size_t) t->size, &ws->off[ws->n]);
                ws->cols       = (int) t->dims[0];
                ws->rows       = (int) t->dims[1];
                ws->bytes += (double) t->size;
                ws->n++;
            }
        }
        const int max_rows = sets[0].rows > sets[1].rows ? sets[0].rows : sets[1].rows, max_cols = 4096;
        float *   x        = NULL, *yc = malloc(sizeof(float) * (size_t) max_rows * 64), *yg = NULL;
        posix_memalign((void **) &x, 16384, 16384 * 4);
        const size_t ylen = (sizeof(float) * (size_t) max_rows * 64 + 16383) & ~(size_t) 16383;
        posix_memalign((void **) &yg, 16384, ylen);
        for (int i = 0; i < max_cols; i++) {
            x[i] = (float) ((i * 2654435761u) >> 20 & 0xFFF) / 2048.0f - 1.0f;
        }
        id<MTLBuffer> bx = [dev newBufferWithBytesNoCopy:x length:16384 * 4 options:MTLResourceStorageModeShared deallocator:nil];
        id<MTLBuffer> by = [dev newBufferWithBytesNoCopy:yg length:ylen options:MTLResourceStorageModeShared deallocator:nil];
        q4e_xq        xq;
        q4e_xq_init(&xq, max_cols);

        printf("\n%-14s %6s %9s | %10s %8s | %10s %8s | %10s | %s\n", "weights", "layers", "MiB", "CPU ms", "GB/s", "GPU 1 cb", "GB/s",
               "GPU cb/lyr", "GPU vs CPU error");
        for (int s = 0; s < 2; s++) {
            weight_set * ws = &sets[s];
            if (ws->n == 0) {
                continue;
            }
            q4e_xq_set(&xq, x, ws->cols);
            double best_c = 1e9, best_g1 = 1e9, best_gn = 1e9;
            for (int r = 0; r < 5; r++) {
                const double t0 = now_s();
                for (int k = 0; k < ws->n; k++) {
                    q4e_matvec_mt(pool, Q4E_T_Q8_0, q4e_model_data(m, ws->t[k]), ws->cols, ws->rows, x, &xq, yc + (size_t) k * ws->rows);
                }
                const double dt = now_s() - t0;
                best_c          = dt < best_c ? dt : best_c;
            }
            const int cols = ws->cols, rows = ws->rows;
            for (int mode = 0; mode < 2; mode++) {
                for (int r = 0; r < 5; r++) {
                    const double t0 = now_s();
                    id<MTLCommandBuffer> cb = [q commandBuffer];
                    for (int k = 0; k < ws->n; k++) {
                        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
                        [enc setComputePipelineState:p_mv];
                        [enc setBuffer:ws->buf[k] offset:ws->off[k] atIndex:0];
                        [enc setBuffer:bx offset:0 atIndex:1];
                        [enc setBuffer:by offset:sizeof(float) * (size_t) k * rows atIndex:2];
                        [enc setBytes:&cols length:sizeof(cols) atIndex:3];
                        [enc setBytes:&rows length:sizeof(rows) atIndex:4];
                        [enc dispatchThreadgroups:MTLSizeMake((NSUInteger) (rows + 7) / 8, 1, 1) threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
                        [enc endEncoding];
                        if (mode == 1) {
                            // a command buffer per layer, waited for, as a call that needs its result at once
                            [cb commit];
                            [cb waitUntilCompleted];
                            cb = [q commandBuffer];
                        }
                    }
                    [cb commit];
                    [cb waitUntilCompleted];
                    const double dt = now_s() - t0;
                    if (mode == 0) {
                        best_g1 = dt < best_g1 ? dt : best_g1;
                    } else {
                        best_gn = dt < best_gn ? dt : best_gn;
                    }
                }
            }
            double se = 0, sr = 0;
            for (size_t i = 0; i < (size_t) ws->n * rows; i++) {
                se += (double) (yg[i] - yc[i]) * (yg[i] - yc[i]);
                sr += (double) yc[i] * yc[i];
            }
            printf("%-14s %6d %9.1f | %10.2f %8.1f | %10.2f %8.1f | %10.2f | %.2e\n", ws->name, ws->n, ws->bytes / 1048576.0, best_c * 1e3,
                   ws->bytes / best_c / 1e9, best_g1 * 1e3, ws->bytes / best_g1 / 1e9, best_gn * 1e3, sqrt(se / (sr > 0 ? sr : 1)));
        }
        printf("(CPU: q4e_matvec_mt, 15-bit inputs; GPU: float inputs; best of 5; 1 cb = one command buffer for all layers)\n");
        q4e_xq_free(&xq);
        q4e_pool_free(pool);
        q4e_model_close(m);
        return 0;
    }
}

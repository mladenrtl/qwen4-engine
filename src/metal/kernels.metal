// GPU kernels for prompt evaluation
//
// The matrix product and the block decoders are adapted from ggml's Metal kernels
// (ggml/src/ggml-metal/kernels/mul_mm.metal, dequantize.h, common.h), MIT license,
// Copyright (c) 2023-2026 The ggml authors; see THIRD_PARTY_NOTICES.md.
// Changes: only the weight types this model uses, plain strides instead of ggml tensor shapes,
// an output row stride, bounds checks chosen at run time, and a power-of-two scale per input row so that
// inputs above the half-precision range do not overflow (q4e_row_scale, q4e_row_unscale).

#include <metal_stdlib>
using namespace metal;

#define FOR_UNROLL(x) _Pragma("clang loop unroll(full)") for (x)

typedef matrix<bfloat, 4, 4> bfloat4x4;

constexpr constant static float kvalues_iq4nl_f[16] = {
    -127.f, -104.f, -83.f, -65.f, -49.f, -35.f, -22.f, -10.f, 1.f, 13.f, 25.f, 38.f, 53.f, 69.f, 89.f, 113.f
};

// the blocks, as in the GGUF file
typedef struct { half d; int8_t qs[32]; } block_q8_0;
typedef struct { half d; half dmin; uint8_t scales[12]; uint8_t qs[128]; } block_q4_K;
typedef struct { half d; half dmin; uint8_t scales[12]; uint8_t qh[32]; uint8_t qs[128]; } block_q5_K;
typedef struct { half d; uint16_t scales_h; uint8_t scales_l[4]; uint8_t qs[128]; } block_iq4_xs;
typedef struct { uint8_t ql[128]; uint8_t qh[64]; int8_t scales[16]; half d; } block_q6_K;

// each call decodes 16 weights: chunk il of a block
void dequantize_f32(device const float4x4 * src, short il, thread half4x4 & reg) {
    reg = (half4x4)(*src);
}

void dequantize_f16(device const half4x4 * src, short il, thread half4x4 & reg) {
    reg = *src;
}

void dequantize_bf16(device const bfloat4x4 * src, short il, thread half4x4 & reg) {
    reg = (half4x4)(float4x4)(*src);
}

void dequantize_q8_0(device const block_q8_0 * xb, short il, thread half4x4 & reg) {
    device const packed_char4 * qs = (device const packed_char4 *) xb->qs;
    const float d = xb->d;
    float4x4 reg_f;
    for (int i = 0; i < 4; ++i) {
        reg_f[i] = float4(qs[4*il + i]) * d;
    }
    reg = (half4x4) reg_f;
}

static inline uchar2 get_scale_min_k4_just2(int j, int k, device const uchar * q) {
    return j < 4 ? uchar2{uchar(q[j+0+k] & 63), uchar(q[j+4+k] & 63)}
                 : uchar2{uchar((q[j+4+k] & 0xF) | ((q[j-4+k] & 0xc0) >> 2)), uchar((q[j+4+k] >> 4) | ((q[j-0+k] & 0xc0) >> 2))};
}

void dequantize_q4_K(device const block_q4_K * xb, short il, thread half4x4 & reg) {
    device const uchar * q = xb->qs;
    short is = (il/4) * 2;
    q = q + (il/4) * 32 + 16 * (il&1);
    il = il & 3;
    const uchar2 sc = get_scale_min_k4_just2(is, il/2, xb->scales);
    const float d   = il < 2 ? (float) xb->d : (float) xb->d / 16.f; // ggml divides in half precision, which loses small scales
    const float min = xb->dmin;
    const float dl = d * sc[0];
    const float ml = min * sc[1];
    const ushort mask = il < 2 ? 0x0F : 0xF0;
    for (int i = 0; i < 16; ++i) {
        reg[i/4][i%4] = (half) (dl * (q[i] & mask) - ml);
    }
}

void dequantize_q5_K(device const block_q5_K * xb, short il, thread half4x4 & reg) {
    device const uint8_t * q  = xb->qs;
    device const uint8_t * qh = xb->qh;
    short is = (il/4) * 2;
    q  = q + 32 * (il/4) + 16 * (il&1);
    qh = qh + 16 * (il&1);
    uint8_t ul = 1 << (il/2);
    il = il & 3;
    const uchar2 sc = get_scale_min_k4_just2(is, il/2, xb->scales);
    const float d = il < 2 ? xb->d : xb->d / 16.f;
    const float min = xb->dmin;
    const float dl = d * sc[0];
    const float ml = min * sc[1];
    const ushort mask  = il<2 ? 0x0F : 0xF0;
    const float qh_val = il<2 ? 16.f : 256.f;
    for (int i = 0; i < 16; ++i) {
        reg[i/4][i%4] = (half) (dl * ((q[i] & mask) + (qh[i] & ul ? qh_val : 0)) - ml);
    }
}

void dequantize_q6_K(device const block_q6_K * xb, short il, thread half4x4 & reg) {
    const half d_all = xb->d;
    device const uint16_t * ql = (device const uint16_t *)xb->ql;
    device const uint16_t * qh = (device const uint16_t *)xb->qh;
    device const int8_t * scales = (device const int8_t *)xb->scales;

    ql = ql + 32*(il/8) + 16*((il/2)&1) + 8*(il&1);
    qh = qh + 16*(il/8) + 8*(il&1);
    float sc = scales[(il%2) + 2 * ((il/2))];
    il = (il/2) & 3;

    const uint32_t kmask1 = il>1 ? (il>2 ? 0xC0C0C0C0 : 0x30303030) : (il>0 ? 0x0C0C0C0C : 0x03030303);
    const uint32_t kmask2 = il>1 ? 0xF0F0F0F0                       : 0x0F0F0F0F;
    const float ml = d_all * sc * 32.f;
    const float dl0 = d_all * sc;
    const float dl1 = dl0 / 256.f;
    const float dl2 = dl0 / (256.f * 256.f);
    const float dl3 = dl0 / (256.f * 256.f * 256.f);
    const uint8_t shr_h = il>2 ? 2 : 0;
    const uint8_t shl_h = il>1 ? 0 : (il>0 ? 2 : 4);
    const uint8_t shr_l = il>1 ? 4 : 0;
    for (int i = 0; i < 4; ++i) {
        const uint32_t  low = (ql[2*i] | (uint32_t)(ql[2*i+1] << 16)) & kmask2;
        const uint32_t high = (qh[2*i] | (uint32_t)(qh[2*i+1] << 16)) & kmask1;
        const uint32_t q = ((high << shl_h) >> shr_h) | (low >> shr_l);
        reg[i][0] = (half) (dl0 *  ((half)(q & 0xFF))       - ml);
        reg[i][1] = (half) (dl1 * ((float)(q & 0xFF00))     - ml);
        reg[i][2] = (half) (dl2 * ((float)(q & 0xFF0000))   - ml);
        reg[i][3] = (half) (dl3 * ((float)(q & 0xFF000000)) - ml);
    }
}

void dequantize_iq4_xs(device const block_iq4_xs * xb, short il, thread half4x4 & reg) {
    const int ib32 = il/2;
    il = il%2;
    device const uint32_t * q4 = (device const uint32_t *)xb->qs + 4*ib32;
    const int ls = ((xb->scales_l[ib32/2] >> 4*(ib32%2)) & 0xf) | (((xb->scales_h >> 2*ib32) & 3) << 4);
    const float d = (float)xb->d * (ls - 32);
    uint32_t aux32;
    thread const uint8_t * q8 = (thread const uint8_t *)&aux32;
    for (int i = 0; i < 4; ++i) {
        aux32 = (q4[i] >> 4*il) & 0x0f0f0f0f;
        reg[i][0] = (half) (d * kvalues_iq4nl_f[q8[0]]);
        reg[i][1] = (half) (d * kvalues_iq4nl_f[q8[1]]);
        reg[i][2] = (half) (d * kvalues_iq4nl_f[q8[2]]);
        reg[i][3] = (half) (d * kvalues_iq4nl_f[q8[3]]);
    }
}

// y[t][r] = dot(row r of w, x[t]) for rows < n_rows, inputs t < n_in
typedef struct {
    int32_t  n_cols;   // a multiple of 32
    int32_t  n_rows;
    int32_t  n_in;
    uint64_t row_bytes;
    uint64_t x_stride; // bytes between inputs
    uint64_t y_stride; // floats between outputs
} q4e_mm_args;

// the scale of each input row: 1, or the power of two that brings its largest value to at most 2^14,
// a quarter of the half-precision range (65504); one threadgroup of 128 threads per row
kernel void q4e_row_scale(
        constant q4e_mm_args & args,
        device const char *  src1,
        device       float * scale,
        uint   row  [[threadgroup_position_in_grid]],
        ushort tid  [[thread_index_in_threadgroup]],
        ushort lane [[thread_index_in_simdgroup]],
        ushort sg   [[simdgroup_index_in_threadgroup]]) {
    threadgroup float part[4];
    device const float * x = (device const float *)(src1 + args.x_stride*row);
    float m = 0.0f;
    for (int i = tid; i < args.n_cols; i += 128) {
        m = max(m, fabs(x[i]));
    }
    m = simd_max(m);
    if (lane == 0) {
        part[sg] = m;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0) {
        m = max(max(part[0], part[1]), max(part[2], part[3]));
        scale[row] = m > 16384.0f ? exp2(-ceil(log2(m / 16384.0f))) : 1.0f;
    }
}

// divides the outputs of a scaled input row by its scale again; rows with scale 1 return at once
kernel void q4e_row_unscale(
        constant q4e_mm_args & args,
        device const float * scale,
        device       float * dst,
        uint   row [[threadgroup_position_in_grid]],
        ushort tid [[thread_index_in_threadgroup]]) {
    const float s = scale[row];
    if (s == 1.0f) {
        return;
    }
    device float * y = dst + (uint64_t) row*args.y_stride;
    for (int i = tid; i < args.n_rows; i += 128) {
        y[i] /= s;
    }
}

// the tile loop shared by the products: 64 weight rows (x, one row per thread pair) times 32 inputs (y, one row per
// thread quad, multiplied by its scale ys) over all columns, summed into the 8 float matrices of the simdgroup
template<typename block_q, short nl, void (*dequantize_func)(device const block_q *, short, thread half4x4 &)>
inline void mm_tile(device const block_q * x, device const float * y, const float ys, const int n_cols,
                    threadgroup half * sa, threadgroup half * sb, const ushort tiitg, const ushort sgitg,
                    thread simdgroup_float8x8 * mc) {
    constexpr int NK  = 32;
    constexpr int NL0 = NK/16;
    constexpr int NL1 = NK/8;
    const short il0 = (tiitg % NL0);
    short il = il0;
    simdgroup_half8x8 ma[4];
    simdgroup_half8x8 mb[2];
    for (short i = 0; i < 8; i++) {
        mc[i] = make_filled_simdgroup_matrix<float, 8>(0.f);
    }
    for (int loop_k = 0; loop_k < n_cols; loop_k += NK) {
        half4x4 temp_a;
        dequantize_func(x, il, temp_a);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        FOR_UNROLL (short i = 0; i < 16; i++) {
            const short sx = 2*il0 + i/8;
            const short sy = (tiitg/NL0)/8;
            const short lx = (tiitg/NL0)%8;
            const short ly = i%8;
            const short ib = 8*sx + sy;
            *(sa + 64*ib + 8*ly + lx) = temp_a[i/4][i%4];
        }
        {
            const short sx = (tiitg%NL1);
            const short sy = (tiitg/NL1)/8;
            const short ly = (tiitg/NL1)%8;
            const short ib = 4*sx + sy;
            *(threadgroup half2x4 *)(sb + 64*ib + 8*ly) = (half2x4)(*((device float2x4 *) y) * ys);
        }

        il = (il + 2 < nl) ? il + 2 : il % 2;
        x  = (il < 2) ? x + (2 + nl - 1)/nl : x;
        y += NK;

        threadgroup_barrier(mem_flags::mem_threadgroup);

        threadgroup const half * lsma = (sa + 4*64*(sgitg%2));
        threadgroup const half * lsmb = (sb + 2*64*(sgitg/2));
        FOR_UNROLL (short ik = 0; ik < NK/8; ik++) {
            simdgroup_barrier(mem_flags::mem_none);
            FOR_UNROLL (short i = 0; i < 4; i++) {
                simdgroup_load(ma[i], lsma + 64*i, 8, 0, false);
            }
            simdgroup_barrier(mem_flags::mem_none);
            FOR_UNROLL (short i = 0; i < 2; i++) {
                simdgroup_load(mb[i], lsmb + 64*i, 8, 0, false);
            }
            simdgroup_barrier(mem_flags::mem_none);
            FOR_UNROLL (short i = 0; i < 8; i++) {
                simdgroup_multiply_accumulate(mc[i], mb[i/4], ma[i%4], mc[i]);
            }
            lsma += 8*64;
            lsmb += 4*64;
        }
    }
}

// writes the tile's 64 x 32 sums to threadgroup memory: row j of input j, 64 floats each
inline void mm_stage(thread simdgroup_float8x8 * mc, threadgroup char * shmem, const ushort sgitg) {
    constexpr int NR0 = 64;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    threadgroup float * temp_str = ((threadgroup float *) shmem) + 32*(sgitg&1) + (16*(sgitg >> 1))*NR0;
    for (short i = 0; i < 8; i++) {
        simdgroup_store(mc[i], temp_str + 8*(i%4) + 8*NR0*(i/4), NR0, 0, false);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
}

// one threadgroup of 4 simdgroups computes 64 rows x 32 inputs; weights and inputs go through half precision,
// the sums are float; each input row is multiplied by its scale first (see q4e_row_scale)
template<typename block_q, short nl, void (*dequantize_func)(device const block_q *, short, thread half4x4 &)>
kernel void q4e_mm(
        constant q4e_mm_args & args,
        device const char * src0,
        device const char * src1,
        device       float * dst,
        device const float * scale,
        threadgroup  char * shmem [[threadgroup(0)]],
        uint3  tgpig[[threadgroup_position_in_grid]],
        ushort tiitg[[thread_index_in_threadgroup]],
        ushort sgitg[[simdgroup_index_in_threadgroup]]) {
    constexpr int NR0 = 64;
    constexpr int NR1 = 32;
    constexpr int NL0 = 2;
    constexpr int NL1 = 4;

    threadgroup half * sa = (threadgroup half *)(shmem);
    threadgroup half * sb = (threadgroup half *)(shmem + NR0*32*sizeof(half));

    const int r0 = tgpig.y*NR0;
    const int r1 = tgpig.x*NR1;

    const short nr0 = (args.n_rows - r0 < NR0) ? (args.n_rows - r0) : NR0;
    const short nr1 = (args.n_in   - r1 < NR1) ? (args.n_in   - r1) : NR1;

    // a thread never reads outside the matrix
    const short lr0 = ((short)tiitg/NL0) < nr0 ? ((short)tiitg/NL0) : nr0 - 1;
    const short lr1 = ((short)tiitg/NL1) < nr1 ? ((short)tiitg/NL1) : nr1 - 1;

    device const block_q * x = (device const block_q *)(src0 + args.row_bytes*(r0 + lr0)) + (tiitg % NL0)/nl;
    device const float *   y = (device const float *)(src1 + args.x_stride*(r1 + lr1) + sizeof(float)*8*(tiitg % NL1));

    simdgroup_float8x8 mc[8];
    mm_tile<block_q, nl, dequantize_func>(x, y, scale[r1 + lr1], args.n_cols, sa, sb, tiitg, sgitg, mc);

    if (nr0 == NR0 && nr1 == NR1) {
        device float * C = dst + (r0 + 32*(sgitg & 1)) + (uint64_t) (r1 + 16*(sgitg >> 1))*args.y_stride;
        for (short i = 0; i < 8; i++) {
            simdgroup_store(mc[i], C + 8*(i%4) + (uint64_t) 8*args.y_stride*(i/4), args.y_stride, 0, false);
        }
    } else {
        // a block at the edge goes through threadgroup memory, so nothing is written outside the matrix
        mm_stage(mc, shmem, sgitg);
        if (sgitg == 0) {
            for (int j = tiitg; j < nr1; j += NR1) {
                device float *      D = dst + r0 + (uint64_t) (r1 + j)*args.y_stride;
                threadgroup float * C = ((threadgroup float *) shmem) + j*NR0;
                for (int i = 0; i < nr0; i++) {
                    D[i] = C[i];
                }
            }
        }
    }
}

// the experts of a layer in one dispatch; threadgroup z works on expert table[z], x on 32 of its (token, expert) pairs
typedef struct {
    uint64_t w_off[3]; // gate, up, down of the expert, in bytes from the start of the weight buffer
    int32_t  first;    // its pairs are first .. first + count - 1
    int32_t  count;
} q4e_expert;

typedef struct {
    int32_t  n_cols;
    int32_t  n_rows;
    int32_t  part;     // which w_off
    int32_t  pad;
    uint64_t row_bytes;
    uint64_t x_stride; // bytes between input rows
    uint64_t y_stride; // floats between output rows
} q4e_mm_id_args;

// pair p reads input row in_idx[p] and writes output row out_idx[p]; the input scale of row in_idx[p] is divided out
// again on the store, so the scale buffer must hold the scales of the input rows
template<typename block_q, short nl, void (*dequantize_func)(device const block_q *, short, thread half4x4 &)>
kernel void q4e_mm_id(
        constant q4e_mm_id_args & args,
        device const char *       src0,
        device const char *       src1,
        device       float *      dst,
        device const float *      scale,
        device const q4e_expert * table,
        device const int32_t *    in_idx,
        device const int32_t *    out_idx,
        threadgroup  char * shmem [[threadgroup(0)]],
        uint3  tgpig[[threadgroup_position_in_grid]],
        ushort tiitg[[thread_index_in_threadgroup]],
        ushort sgitg[[simdgroup_index_in_threadgroup]]) {
    constexpr int NR0 = 64;
    constexpr int NR1 = 32;
    constexpr int NL0 = 2;
    constexpr int NL1 = 4;

    const q4e_expert e  = table[tgpig.z];
    const int        r1 = tgpig.x*NR1;
    if (r1 >= e.count) {
        return; // the whole threadgroup leaves together, before any barrier
    }
    threadgroup half * sa = (threadgroup half *)(shmem);
    threadgroup half * sb = (threadgroup half *)(shmem + NR0*32*sizeof(half));

    const int   r0  = tgpig.y*NR0;
    const short nr0 = (args.n_rows - r0 < NR0) ? (args.n_rows - r0) : NR0;
    const short nr1 = (e.count - r1 < NR1) ? (e.count - r1) : NR1;
    const short lr0 = ((short)tiitg/NL0) < nr0 ? ((short)tiitg/NL0) : nr0 - 1;
    const short lr1 = ((short)tiitg/NL1) < nr1 ? ((short)tiitg/NL1) : nr1 - 1;

    const int              row = in_idx[e.first + r1 + lr1];
    device const block_q * x   = (device const block_q *)(src0 + e.w_off[args.part] + args.row_bytes*(r0 + lr0)) + (tiitg % NL0)/nl;
    device const float *   y   = (device const float *)(src1 + args.x_stride*row + sizeof(float)*8*(tiitg % NL1));

    simdgroup_float8x8 mc[8];
    mm_tile<block_q, nl, dequantize_func>(x, y, scale[row], args.n_cols, sa, sb, tiitg, sgitg, mc);

    // output rows are scattered: always through threadgroup memory
    mm_stage(mc, shmem, sgitg);
    if (sgitg == 0) {
        for (int j = tiitg; j < nr1; j += NR1) {
            const int           p = e.first + r1 + j;
            const float         s = scale[in_idx[p]];
            device float *      D = dst + r0 + (uint64_t) out_idx[p]*args.y_stride;
            threadgroup float * C = ((threadgroup float *) shmem) + j*NR0;
            for (int i = 0; i < nr0; i++) {
                D[i] = C[i] / s;
            }
        }
    }
}

// g = silu(g) * u for the pairs of the experts in the table, one threadgroup per expert; n_cols is the row length
kernel void q4e_swiglu(
        constant q4e_mm_id_args & args,
        device const q4e_expert * table,
        device       float *      g,
        device const float *      u,
        uint   z   [[threadgroup_position_in_grid]],
        ushort tid [[thread_index_in_threadgroup]]) {
    const q4e_expert e = table[z];
    for (int p = e.first; p < e.first + e.count; p++) {
        device float *       gp = g + (uint64_t) p*args.n_cols;
        device const float * up = u + (uint64_t) p*args.n_cols;
        for (int i = tid; i < args.n_cols; i += 128) {
            const float v = gp[i];
            gp[i] = v / (1.0f + exp(-v)) * up[i];
        }
    }
}

// the Gated DeltaNet recurrence over a chunk: per head a ds x ds state M, per token
//   M = decay * M;  delta = (v - M k) * beta;  M += delta k^T;  out = M q / sqrt(ds)
// row j of M depends only on itself and the token's k, q, v[j], beta and decay, so one simdgroup owns one row for all tokens;
// each lane holds ds / 32 of its values, in float precision (as the CPU)
typedef struct {
    int32_t  n_heads;   // value heads
    int32_t  k_heads;   // key heads: head h reads q and k of key head h % k_heads
    int32_t  ds;        // state size, a multiple of 32, at most 512
    int32_t  T;
    uint64_t x_stride;  // floats between tokens in x: q of all key heads, then k, then v of all value heads
    uint64_t bg_stride; // floats between tokens in bg: beta[h], then at 128 + h the log of the decay
    uint64_t y_stride;  // floats between tokens in y
} q4e_gdn_args;

// PER = ds / 32 values of each row per lane, a compile-time constant so the row stays in registers (with a run-time count
// the arrays went to memory and each step took about 18 us)
template<int PER>
kernel void q4e_gdn(
        constant q4e_gdn_args & args,
        device       float * state,
        device const float * x,
        device const float * bg,
        device       float * y,
        uint   tg   [[threadgroup_position_in_grid]],
        ushort lane [[thread_index_in_simdgroup]],
        ushort sg   [[simdgroup_index_in_threadgroup]]) {
    // each simdgroup owns 8 neighbouring rows of one head: k and q are loaded once per token for 8 rows
    constexpr int R  = 8;
    constexpr int ds = 32 * PER;
    const int     groups = ds / R;
    const int     grp    = (int) tg * 4 + sg; // over all heads
    if (grp >= args.n_heads * groups) {
        return;
    }
    const int h = grp / groups, j0 = (grp % groups) * R, hk = h % args.k_heads, n_k = args.k_heads * ds;
    device float * m = state + ((uint64_t) h * ds + j0) * ds;
    float          r[R][PER];
    FOR_UNROLL (int a = 0; a < R; a++) {
        FOR_UNROLL (int e = 0; e < PER; e++) {
            r[a][e] = m[a * ds + lane + 32 * e];
        }
    }
    const float scale = 1.0f / sqrt((float) ds);
    for (int t = 0; t < args.T; t++) {
        device const float * xt = x + (uint64_t) t * args.x_stride;
        float                k[PER], q[PER];
        FOR_UNROLL (int e = 0; e < PER; e++) {
            k[e] = xt[n_k + hk * ds + lane + 32 * e];
            q[e] = xt[hk * ds + lane + 32 * e];
        }
        const float beta  = bg[(uint64_t) t * args.bg_stride + h];
        const float decay = exp(bg[(uint64_t) t * args.bg_stride + 128 + h]);
        float       out   = 0; // lane a keeps row a's output
        FOR_UNROLL (int a = 0; a < R; a++) {
            float d = 0;
            FOR_UNROLL (int e = 0; e < PER; e++) {
                r[a][e] *= decay;
                d       += r[a][e] * k[e];
            }
            const float delta = (xt[2 * n_k + h * ds + j0 + a] - simd_sum(d)) * beta;
            float       o     = 0;
            FOR_UNROLL (int e = 0; e < PER; e++) {
                r[a][e] += delta * k[e];
                o       += r[a][e] * q[e];
            }
            o   = simd_sum(o);
            out = lane == a ? o : out;
        }
        if (lane < R) {
            y[(uint64_t) t * args.y_stride + h * ds + j0 + lane] = out * scale;
        }
    }
    FOR_UNROLL (int a = 0; a < R; a++) {
        FOR_UNROLL (int e = 0; e < PER; e++) {
            m[a * ds + lane + 32 * e] = r[a][e];
        }
    }
}

typedef decltype(q4e_gdn<4>) q4e_gdn_t;
template [[host_name("q4e_gdn_128")]] kernel q4e_gdn_t q4e_gdn<4>;

// attention over the cache for a chunk, one threadgroup per (token, key head): the 8 query heads that share a key head
// are the 8 rows of the matrix tiles; keys come in tiles of 16, gathered by position (all positions up to the token, or
// the token's selection), with the softmax kept online (running maximum and sum per head, in float)
//   S = Q K^T (8 x 16: each of 4 simdgroups 8 keys over half of the 256 dimensions, the two halves added in the softmax step),
//   P = exp(S - max), O = alpha O + P V (each simdgroup 64 of the 256 values)
// queries are scaled by 1 / sqrt(256) and rounded to half; keys and values are half in the cache; P is rounded to half
// the tile is 16 keys, not 32, to keep threadgroup memory near 14 KB: Metal shader validation doubles it, and 32 KB is the limit
typedef struct {
    int32_t  T;
    int32_t  pos0;     // position of the first token of the chunk
    int32_t  sel_w;    // row length of sel
    int32_t  kvw;      // halves per cache row: all key heads
    uint64_t q_stride; // floats between tokens in q
    uint64_t q_head;   // floats between heads in q
    uint64_t o_stride; // floats between tokens in o; heads are 256 apart
} q4e_attn_args;

constant constexpr int AT_D  = 256;     // values per head
constant constexpr int AT_KT = 16;      // keys per tile
constant constexpr int AT_KS = AT_D + 8; // row stride of the key / value tile, padded against bank conflicts

kernel void q4e_attn_256(
        constant q4e_attn_args & args,
        device const float *   q,
        device const half *    kc,
        device const half *    vc,
        device const int32_t * sel, // [T][sel_w]
        device const int32_t * cnt, // [T]: the size of the token's selection, 0 for all positions up to the token
        device       float *   o,
        uint2  tg   [[threadgroup_position_in_grid]],
        ushort tid  [[thread_index_in_threadgroup]],
        ushort lane [[thread_index_in_simdgroup]],
        ushort sg   [[simdgroup_index_in_threadgroup]]) {
    threadgroup half  sq[8 * AT_D];
    threadgroup half  skv[AT_KT * AT_KS]; // keys, then values of the tile; at the end the output in float
    threadgroup float ss[2 * 8 * AT_KT];  // scores of the two halves of the dimensions
    threadgroup half  sp[8 * AT_KT];
    threadgroup float sdiag[64];          // diag(alpha) of the tile
    threadgroup float sm[8], sl[8];

    const int t = (int) tg.x, hk = (int) tg.y;
    const int n_sel = cnt[t], n_kv = n_sel > 0 ? n_sel : args.pos0 + t + 1;
    device const int32_t * st = sel + (uint64_t) t * (uint64_t) args.sel_w;

    const float scale = 1.0f / 16.0f; // 1 / sqrt(AT_D)
    for (int i = tid; i < 8 * AT_D; i += 128) {
        const int r = i / AT_D, d = i % AT_D;
        sq[i] = (half) (q[(uint64_t) t * args.q_stride + (uint64_t) (hk * 8 + r) * args.q_head + d] * scale);
    }
    if (tid < 64) {
        sdiag[tid] = 0;
    }
    if (tid < 8) {
        sm[tid] = -INFINITY;
        sl[tid] = 0;
    }

    simdgroup_float8x8 acc[8];
    FOR_UNROLL (int b = 0; b < 8; b++) {
        acc[b] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    }
    device const half4 * kc4 = (device const half4 *) kc;
    device const half4 * vc4 = (device const half4 *) vc;
    const int            off4 = hk * AT_D / 4, row4 = args.kvw / 4;

    for (int j0 = 0; j0 < n_kv; j0 += AT_KT) {
        // keys of the tile; rows past the end are zero
        for (int i = tid; i < AT_KT * AT_D / 4; i += 128) {
            const int r = i / (AT_D / 4), c4 = i % (AT_D / 4), j = j0 + r;
            half4     v = half4(0);
            if (j < n_kv) {
                const int p = n_sel > 0 ? st[j] : j;
                v           = kc4[(uint64_t) p * row4 + off4 + c4];
            }
            *(threadgroup half4 *) (skv + r * AT_KS + c4 * 4) = v;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // scores: simdgroup sg takes keys (sg & 1) * 8 .. + 7 over dimensions (sg >> 1) * 128 .. + 127
        {
            const int          kb0 = (sg & 1) * 8, d0 = (sg >> 1) * (AT_D / 2);
            simdgroup_float8x8 s   = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
            FOR_UNROLL (int k = 0; k < AT_D / 16; k++) {
                simdgroup_half8x8 qa, kb;
                simdgroup_load(qa, sq + d0 + k * 8, AT_D);
                simdgroup_load(kb, skv + kb0 * AT_KS + d0 + k * 8, AT_KS, ulong2(0, 0), true);
                simdgroup_multiply_accumulate(s, qa, kb, s);
            }
            simdgroup_store(s, ss + (sg >> 1) * 8 * AT_KT + kb0, AT_KT);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // values of the tile, while simdgroups update the softmax of their two heads
        for (int i = tid; i < AT_KT * AT_D / 4; i += 128) {
            const int r = i / (AT_D / 4), c4 = i % (AT_D / 4), j = j0 + r;
            half4     v = half4(0);
            if (j < n_kv) {
                const int p = n_sel > 0 ? st[j] : j;
                v           = vc4[(uint64_t) p * row4 + off4 + c4];
            }
            *(threadgroup half4 *) (skv + r * AT_KS + c4 * 4) = v;
        }
        FOR_UNROLL (int h = 0; h < 2; h++) {
            const int   r   = sg * 2 + h;
            const float s   = lane < AT_KT && j0 + lane < n_kv ? ss[r * AT_KT + lane] + ss[8 * AT_KT + r * AT_KT + lane] : -INFINITY;
            const float m0  = sm[r];
            const float m1  = max(m0, simd_max(s)); // finite: the first key of a tile is always valid
            const float p   = exp(s - m1);
            const float sum = simd_sum(p);
            if (lane < AT_KT) {
                sp[r * AT_KT + lane] = (half) p;
            }
            if (lane == 0) {
                const float alpha = exp(m0 - m1);
                sl[r]             = sl[r] * alpha + sum;
                sm[r]             = m1;
                sdiag[r * 9]      = alpha;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // O = diag(alpha) O + P V for this simdgroup's 64 values
        {
            simdgroup_float8x8 dg;
            simdgroup_load(dg, sdiag, 8);
            simdgroup_half8x8 pa[AT_KT / 8];
            FOR_UNROLL (int k = 0; k < AT_KT / 8; k++) {
                simdgroup_load(pa[k], sp + k * 8, AT_KT);
            }
            FOR_UNROLL (int b = 0; b < 8; b++) {
                simdgroup_float8x8 x;
                simdgroup_multiply(x, dg, acc[b]);
                FOR_UNROLL (int k = 0; k < AT_KT / 8; k++) {
                    simdgroup_half8x8 vb;
                    simdgroup_load(vb, skv + k * 8 * AT_KS + sg * 64 + b * 8, AT_KS);
                    simdgroup_multiply_accumulate(x, pa[k], vb, x);
                }
                acc[b] = x;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    // O / sum, through threadgroup memory (the tile is free now: 8 x 256 floats fit in it)
    threadgroup float * so = (threadgroup float *) skv;
    FOR_UNROLL (int b = 0; b < 8; b++) {
        simdgroup_store(acc[b], so + sg * 64 + b * 8, AT_D);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (int i = tid; i < 8 * AT_D; i += 128) {
        const int r = i / AT_D, d = i % AT_D;
        o[(uint64_t) t * args.o_stride + (uint64_t) (hk * 8 + r) * AT_D + d] = so[i] / sl[r];
    }
}

typedef decltype(q4e_mm<block_q8_0, 2, dequantize_q8_0>) q4e_mm_t;

template [[host_name("q4e_mm_q8_0")]]   kernel q4e_mm_t q4e_mm<block_q8_0,   2,  dequantize_q8_0>;
template [[host_name("q4e_mm_q4_K")]]   kernel q4e_mm_t q4e_mm<block_q4_K,   16, dequantize_q4_K>;
template [[host_name("q4e_mm_q5_K")]]   kernel q4e_mm_t q4e_mm<block_q5_K,   16, dequantize_q5_K>;
template [[host_name("q4e_mm_iq4_xs")]] kernel q4e_mm_t q4e_mm<block_iq4_xs, 16, dequantize_iq4_xs>;
template [[host_name("q4e_mm_q6_K")]]   kernel q4e_mm_t q4e_mm<block_q6_K,   16, dequantize_q6_K>;
template [[host_name("q4e_mm_bf16")]]   kernel q4e_mm_t q4e_mm<bfloat4x4,    1,  dequantize_bf16>;
template [[host_name("q4e_mm_f16")]]    kernel q4e_mm_t q4e_mm<half4x4,      1,  dequantize_f16>;
template [[host_name("q4e_mm_f32")]]    kernel q4e_mm_t q4e_mm<float4x4,     1,  dequantize_f32>;

typedef decltype(q4e_mm_id<block_q8_0, 2, dequantize_q8_0>) q4e_mm_id_t;

template [[host_name("q4e_mm_id_q8_0")]]   kernel q4e_mm_id_t q4e_mm_id<block_q8_0,   2,  dequantize_q8_0>;
template [[host_name("q4e_mm_id_q4_K")]]   kernel q4e_mm_id_t q4e_mm_id<block_q4_K,   16, dequantize_q4_K>;
template [[host_name("q4e_mm_id_q5_K")]]   kernel q4e_mm_id_t q4e_mm_id<block_q5_K,   16, dequantize_q5_K>;
template [[host_name("q4e_mm_id_iq4_xs")]] kernel q4e_mm_id_t q4e_mm_id<block_iq4_xs, 16, dequantize_iq4_xs>;
template [[host_name("q4e_mm_id_q6_K")]]   kernel q4e_mm_id_t q4e_mm_id<block_q6_K,   16, dequantize_q6_K>;
template [[host_name("q4e_mm_id_bf16")]]   kernel q4e_mm_id_t q4e_mm_id<bfloat4x4,    1,  dequantize_bf16>;
template [[host_name("q4e_mm_id_f16")]]    kernel q4e_mm_id_t q4e_mm_id<half4x4,      1,  dequantize_f16>;
template [[host_name("q4e_mm_id_f32")]]    kernel q4e_mm_id_t q4e_mm_id<float4x4,     1,  dequantize_f32>;

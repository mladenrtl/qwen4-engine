#include "q4e_kernels.h"

#include "q4e_gguf.h"

#include <arm_neon.h>
#include <math.h>
#include <stdlib.h>
#include <string.h>

static const int8_t KV_IQ4NL[16] = { -127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113 };

static inline float f16(const uint8_t * p) {
    __fp16 h;
    memcpy(&h, p, 2);
    return (float) h;
}

static bool xq_alloc(q4e_xq * xq, int n_max) {
    xq->n     = 0;
    xq->n_max = n_max;
    xq->q     = malloc((size_t) n_max);
    xq->scale = malloc(sizeof(float) * (size_t) (n_max / 256 + 1));
    xq->bsums = malloc(sizeof(int16_t) * (size_t) (n_max / 32 + 1));
    xq->xmin  = malloc(sizeof(float) * (size_t) (n_max / 32 + 1));
    return xq->q && xq->scale && xq->bsums && xq->xmin;
}

bool q4e_xq_init(q4e_xq * xq, int n_max) {
    memset(xq, 0, sizeof(*xq));
    xq->fine = true;
    xq->lo   = calloc(1, sizeof(q4e_xq));
    if (!xq_alloc(xq, n_max) || !xq->lo || !xq_alloc(xq->lo, n_max)) {
        q4e_xq_free(xq);
        return false;
    }
    return true;
}

void q4e_xq_free(q4e_xq * xq) {
    if (xq->lo) {
        free(xq->lo->q);
        free(xq->lo->scale);
        free(xq->lo->bsums);
        free(xq->lo->xmin);
        free(xq->lo);
    }
    free(xq->q);
    free(xq->scale);
    free(xq->bsums);
    free(xq->xmin);
    memset(xq, 0, sizeof(*xq));
}

// x = scale * (q + lo / 128): q is x rounded to 8 bits, lo the rest in 1/128 steps
void q4e_xq_set(q4e_xq * xq, const float * x, int n) {
    q4e_xq * lo = xq->lo;
    xq->n = lo->n = n;
    for (int b = 0; b < n / 256; b++) {
        const float * xb = x + b * 256;
        float32x4_t   vmax = vdupq_n_f32(0);
        for (int i = 0; i < 256; i += 4) {
            vmax = vmaxq_f32(vmax, vabsq_f32(vld1q_f32(xb + i)));
        }
        const float amax = vmaxvq_f32(vmax);
        if (!(amax > 0) || !isfinite(amax)) {
            xq->scale[b] = lo->scale[b] = 0;
            memset(xq->q + b * 256, 0, 256);
            memset(lo->q + b * 256, 0, 256);
            memset(xq->bsums + b * 8, 0, 8 * sizeof(int16_t));
            memset(lo->bsums + b * 8, 0, 8 * sizeof(int16_t));
            memset(xq->xmin + b * 8, 0, 8 * sizeof(float));
            continue;
        }
        const float iscale = 127.0f * 128.0f / amax;
        xq->scale[b] = amax / 127.0f;
        lo->scale[b] = amax / (127.0f * 128.0f);
        for (int k = 0; k < 8; k++) {
            int32x4_t sum_hi = vdupq_n_s32(0), sum_lo = vdupq_n_s32(0);
            for (int i = 0; i < 32; i += 4) {
                const int32x4_t v  = vcvtnq_s32_f32(vmulq_n_f32(vld1q_f32(xb + k * 32 + i), iscale));
                const int32x4_t hi = vrshrq_n_s32(v, 7);
                const int32x4_t l  = vsubq_s32(v, vshlq_n_s32(hi, 7));
                sum_hi = vaddq_s32(sum_hi, hi);
                sum_lo = vaddq_s32(sum_lo, l);
                int16x4_t h16 = vmovn_s32(hi), l16 = vmovn_s32(l);
                vst1_lane_s32((int32_t *) (void *) (xq->q + b * 256 + k * 32 + i), vreinterpret_s32_s8(vmovn_s16(vcombine_s16(h16, h16))), 0);
                vst1_lane_s32((int32_t *) (void *) (lo->q + b * 256 + k * 32 + i), vreinterpret_s32_s8(vmovn_s16(vcombine_s16(l16, l16))), 0);
            }
            const int32_t bh = vaddvq_s32(sum_hi), bl = vaddvq_s32(sum_lo);
            xq->bsums[b * 8 + k] = (int16_t) bh;
            lo->bsums[b * 8 + k] = (int16_t) bl;
            xq->xmin[b * 8 + k]  = xq->fine ? lo->scale[b] * (float) (bh * 128 + bl) : xq->scale[b] * (float) bh;
        }
    }
}

// 6-bit scale and min of sub-block j of a K-quant super-block
static inline void scale_min_k4(int j, const uint8_t * q, int * sc, int * m) {
    if (j < 4) {
        *sc = q[j] & 63;
        *m  = q[j + 4] & 63;
    } else {
        *sc = (q[j + 4] & 0xF) | ((q[j - 4] >> 6) << 4);
        *m  = (q[j + 4] >> 4) | ((q[j] >> 6) << 4);
    }
}

static float dot_q8_0(const uint8_t * p, const q4e_xq * x) {
    float32x4_t    acc = vdupq_n_f32(0);
    const int8_t * xq  = x->q;
    for (int b = 0; b < x->n / 32; b++, p += 34, xq += 32) {
        int32x4_t s = vdotq_s32(vdupq_n_s32(0), vld1q_s8((const int8_t *) p + 2), vld1q_s8(xq));
        s   = vdotq_s32(s, vld1q_s8((const int8_t *) p + 18), vld1q_s8(xq + 16));
        acc = vfmaq_n_f32(acc, vcvtq_f32_s32(s), f16(p) * x->scale[b >> 3]);
    }
    return vaddvq_f32(acc);
}

static float dot_iq4_nl(const uint8_t * p, const q4e_xq * x) {
    const int8x16_t  tbl = vld1q_s8(KV_IQ4NL);
    const uint8x16_t m4  = vdupq_n_u8(0xF);
    float32x4_t      acc = vdupq_n_f32(0);
    const int8_t *   xq  = x->q;
    for (int b = 0; b < x->n / 32; b++, p += 18, xq += 32) {
        const uint8x16_t q = vld1q_u8(p + 2);
        int32x4_t        s = vdotq_s32(vdupq_n_s32(0), vqtbl1q_s8(tbl, vandq_u8(q, m4)), vld1q_s8(xq));
        s   = vdotq_s32(s, vqtbl1q_s8(tbl, vshrq_n_u8(q, 4)), vld1q_s8(xq + 16));
        acc = vfmaq_n_f32(acc, vcvtq_f32_s32(s), f16(p) * x->scale[b >> 3]);
    }
    return vaddvq_f32(acc);
}

static float dot_iq4_xs(const uint8_t * p, const q4e_xq * x) {
    const int8x16_t  tbl = vld1q_s8(KV_IQ4NL);
    const uint8x16_t m4  = vdupq_n_u8(0xF);
    float32x4_t      acc = vdupq_n_f32(0);
    const int8_t *   xq  = x->q;
    for (int b = 0; b < x->n / 256; b++, p += 136) {
        uint16_t scales_h;
        memcpy(&scales_h, p + 2, 2);
        const uint8_t * scales_l = p + 4;
        const uint8_t * qs       = p + 8;
        int32x4_t       iacc     = vdupq_n_s32(0);
        for (int ib = 0; ib < 8; ib++, qs += 16, xq += 32) {
            const int        ls = ((scales_l[ib / 2] >> 4 * (ib % 2)) & 0xF) | (((scales_h >> 2 * ib) & 3) << 4);
            const uint8x16_t q  = vld1q_u8(qs);
            int32x4_t        s  = vdotq_s32(vdupq_n_s32(0), vqtbl1q_s8(tbl, vandq_u8(q, m4)), vld1q_s8(xq));
            s    = vdotq_s32(s, vqtbl1q_s8(tbl, vshrq_n_u8(q, 4)), vld1q_s8(xq + 16));
            iacc = vmlaq_n_s32(iacc, s, ls - 32);
        }
        acc = vfmaq_n_f32(acc, vcvtq_f32_s32(iacc), f16(p) * x->scale[b]);
    }
    return vaddvq_f32(acc);
}

static float dot_q4_k(const uint8_t * p, const q4e_xq * x) {
    const uint8x16_t m4   = vdupq_n_u8(0xF);
    float32x4_t      acc  = vdupq_n_f32(0);
    float            mins = 0;
    const int8_t *   xq   = x->q;
    for (int b = 0; b < x->n / 256; b++, p += 144) {
        const uint8_t * scales = p + 4;
        const uint8_t * qs     = p + 16;
        const int16_t * bsums  = x->bsums + b * 8;
        int32x4_t       iacc   = vdupq_n_s32(0);
        int32_t         imin   = 0;
        for (int is = 0; is < 8; is += 2, qs += 32, xq += 64) {
            int sc1, m1, sc2, m2;
            scale_min_k4(is, scales, &sc1, &m1);
            scale_min_k4(is + 1, scales, &sc2, &m2);
            const uint8x16_t q0 = vld1q_u8(qs), q1 = vld1q_u8(qs + 16);
            int32x4_t lo = vdotq_s32(vdupq_n_s32(0), vreinterpretq_s8_u8(vandq_u8(q0, m4)), vld1q_s8(xq));
            lo = vdotq_s32(lo, vreinterpretq_s8_u8(vandq_u8(q1, m4)), vld1q_s8(xq + 16));
            int32x4_t hi = vdotq_s32(vdupq_n_s32(0), vreinterpretq_s8_u8(vshrq_n_u8(q0, 4)), vld1q_s8(xq + 32));
            hi = vdotq_s32(hi, vreinterpretq_s8_u8(vshrq_n_u8(q1, 4)), vld1q_s8(xq + 48));
            iacc  = vmlaq_n_s32(vmlaq_n_s32(iacc, lo, sc1), hi, sc2);
            imin += m1 * bsums[is] + m2 * bsums[is + 1];
        }
        acc   = vfmaq_n_f32(acc, vcvtq_f32_s32(iacc), f16(p) * x->scale[b]);
        mins += f16(p + 2) * x->scale[b] * (float) imin;
    }
    return vaddvq_f32(acc) - mins;
}

static float dot_q5_k(const uint8_t * p, const q4e_xq * x) {
    const uint8x16_t m4   = vdupq_n_u8(0xF);
    const uint8x16_t b16  = vdupq_n_u8(16);
    float32x4_t      acc  = vdupq_n_f32(0);
    float            mins = 0;
    const int8_t *   xq   = x->q;
    for (int b = 0; b < x->n / 256; b++, p += 176) {
        const uint8_t *  scales = p + 4;
        const uint8x16_t h0 = vld1q_u8(p + 16), h1 = vld1q_u8(p + 32);
        const uint8_t *  qs    = p + 48;
        const int16_t *  bsums = x->bsums + b * 8;
        int32x4_t        iacc  = vdupq_n_s32(0);
        int32_t          imin  = 0;
        for (int is = 0; is < 8; is += 2, qs += 32, xq += 64) {
            int sc1, m1, sc2, m2;
            scale_min_k4(is, scales, &sc1, &m1);
            scale_min_k4(is + 1, scales, &sc2, &m2);
            const uint8x16_t u1 = vdupq_n_u8((uint8_t) (1 << is)), u2 = vdupq_n_u8((uint8_t) (2 << is));
            const uint8x16_t q0 = vld1q_u8(qs), q1 = vld1q_u8(qs + 16);
            const uint8x16_t lo0 = vaddq_u8(vandq_u8(q0, m4), vandq_u8(vtstq_u8(h0, u1), b16));
            const uint8x16_t lo1 = vaddq_u8(vandq_u8(q1, m4), vandq_u8(vtstq_u8(h1, u1), b16));
            const uint8x16_t hi0 = vaddq_u8(vshrq_n_u8(q0, 4), vandq_u8(vtstq_u8(h0, u2), b16));
            const uint8x16_t hi1 = vaddq_u8(vshrq_n_u8(q1, 4), vandq_u8(vtstq_u8(h1, u2), b16));
            int32x4_t lo = vdotq_s32(vdupq_n_s32(0), vreinterpretq_s8_u8(lo0), vld1q_s8(xq));
            lo = vdotq_s32(lo, vreinterpretq_s8_u8(lo1), vld1q_s8(xq + 16));
            int32x4_t hi = vdotq_s32(vdupq_n_s32(0), vreinterpretq_s8_u8(hi0), vld1q_s8(xq + 32));
            hi = vdotq_s32(hi, vreinterpretq_s8_u8(hi1), vld1q_s8(xq + 48));
            iacc  = vmlaq_n_s32(vmlaq_n_s32(iacc, lo, sc1), hi, sc2);
            imin += m1 * bsums[is] + m2 * bsums[is + 1];
        }
        acc   = vfmaq_n_f32(acc, vcvtq_f32_s32(iacc), f16(p) * x->scale[b]);
        mins += f16(p + 2) * x->scale[b] * (float) imin;
    }
    return vaddvq_f32(acc) - mins;
}

static float dot_q6_k(const uint8_t * p, const q4e_xq * x) {
    const uint8x16_t m4  = vdupq_n_u8(0xF);
    const uint8x16_t m2  = vdupq_n_u8(3);
    const int8x16_t  off = vdupq_n_s8(32);
    float32x4_t      acc = vdupq_n_f32(0);
    const int8_t *   xq  = x->q;
    for (int b = 0; b < x->n / 256; b++, p += 210) {
        const uint8_t * ql   = p;
        const uint8_t * qh   = p + 128;
        const int8_t *  sc   = (const int8_t *) p + 192;
        int32x4_t       iacc = vdupq_n_s32(0);
        for (int half = 0; half < 2; half++, ql += 64, qh += 32, sc += 8, xq += 128) {
            for (int v = 0; v < 2; v++) {
                const uint8x16_t a = vld1q_u8(ql + 16 * v), c = vld1q_u8(ql + 32 + 16 * v), h = vld1q_u8(qh + 16 * v);
                const int8x16_t q1 = vsubq_s8(vreinterpretq_s8_u8(vorrq_u8(vandq_u8(a, m4), vshlq_n_u8(vandq_u8(h, m2), 4))), off);
                const int8x16_t q2 = vsubq_s8(vreinterpretq_s8_u8(vorrq_u8(vandq_u8(c, m4), vshlq_n_u8(vandq_u8(vshrq_n_u8(h, 2), m2), 4))), off);
                const int8x16_t q3 = vsubq_s8(vreinterpretq_s8_u8(vorrq_u8(vshrq_n_u8(a, 4), vshlq_n_u8(vandq_u8(vshrq_n_u8(h, 4), m2), 4))), off);
                const int8x16_t q4 = vsubq_s8(vreinterpretq_s8_u8(vorrq_u8(vshrq_n_u8(c, 4), vshlq_n_u8(vshrq_n_u8(h, 6), 4))), off);
                iacc = vmlaq_n_s32(iacc, vdotq_s32(vdupq_n_s32(0), q1, vld1q_s8(xq + 16 * v)), sc[v]);
                iacc = vmlaq_n_s32(iacc, vdotq_s32(vdupq_n_s32(0), q2, vld1q_s8(xq + 32 + 16 * v)), sc[2 + v]);
                iacc = vmlaq_n_s32(iacc, vdotq_s32(vdupq_n_s32(0), q3, vld1q_s8(xq + 64 + 16 * v)), sc[4 + v]);
                iacc = vmlaq_n_s32(iacc, vdotq_s32(vdupq_n_s32(0), q4, vld1q_s8(xq + 96 + 16 * v)), sc[6 + v]);
            }
        }
        acc = vfmaq_n_f32(acc, vcvtq_f32_s32(iacc), f16(p + 208) * x->scale[b]);
    }
    return vaddvq_f32(acc);
}

//
// the same kernels with both parts of a fine input in one pass: the weights are unpacked once
// value and rest have their own integer sums and are joined in float, so nothing overflows
//

// both sums of two weight vectors (32 values) with the value and the rest of the input
#define DOT32(hi, lo, w0, w1, xh, xl) \
    do { \
        hi = vdotq_s32(vdotq_s32(vdupq_n_s32(0), w0, vld1q_s8(xh)), w1, vld1q_s8((xh) + 16)); \
        lo = vdotq_s32(vdotq_s32(vdupq_n_s32(0), w0, vld1q_s8(xl)), w1, vld1q_s8((xl) + 16)); \
    } while (0)

// hi * 128 + lo as float
static inline float32x4_t join_f(int32x4_t hi, int32x4_t lo) {
    return vfmaq_n_f32(vcvtq_f32_s32(lo), vcvtq_f32_s32(hi), 128.0f);
}

static float dot2_q8_0(const uint8_t * p, const q4e_xq * x) {
    float32x4_t    acc = vdupq_n_f32(0);
    const int8_t * xh = x->q, * xl = x->lo->q;
    for (int b = 0; b < x->n / 32; b++, p += 34, xh += 32, xl += 32) {
        const int8x16_t w0 = vld1q_s8((const int8_t *) p + 2), w1 = vld1q_s8((const int8_t *) p + 18);
        int32x4_t       hi, lo;
        DOT32(hi, lo, w0, w1, xh, xl);
        acc = vfmaq_n_f32(acc, join_f(hi, lo), f16(p) * x->lo->scale[b >> 3]);
    }
    return vaddvq_f32(acc);
}

static float dot2_iq4_nl(const uint8_t * p, const q4e_xq * x) {
    const int8x16_t  tbl = vld1q_s8(KV_IQ4NL);
    const uint8x16_t m4  = vdupq_n_u8(0xF);
    float32x4_t      acc = vdupq_n_f32(0);
    const int8_t *   xh = x->q, * xl = x->lo->q;
    for (int b = 0; b < x->n / 32; b++, p += 18, xh += 32, xl += 32) {
        const uint8x16_t q  = vld1q_u8(p + 2);
        const int8x16_t  w0 = vqtbl1q_s8(tbl, vandq_u8(q, m4)), w1 = vqtbl1q_s8(tbl, vshrq_n_u8(q, 4));
        int32x4_t        hi, lo;
        DOT32(hi, lo, w0, w1, xh, xl);
        acc = vfmaq_n_f32(acc, join_f(hi, lo), f16(p) * x->lo->scale[b >> 3]);
    }
    return vaddvq_f32(acc);
}

static float dot2_iq4_xs(const uint8_t * p, const q4e_xq * x) {
    const int8x16_t  tbl = vld1q_s8(KV_IQ4NL);
    const uint8x16_t m4  = vdupq_n_u8(0xF);
    float32x4_t      acc = vdupq_n_f32(0);
    const int8_t *   xh = x->q, * xl = x->lo->q;
    for (int b = 0; b < x->n / 256; b++, p += 136) {
        uint16_t scales_h;
        memcpy(&scales_h, p + 2, 2);
        const uint8_t * scales_l = p + 4;
        const uint8_t * qs       = p + 8;
        int32x4_t       ihi = vdupq_n_s32(0), ilo = vdupq_n_s32(0);
        for (int ib = 0; ib < 8; ib++, qs += 16, xh += 32, xl += 32) {
            const int        ls = ((scales_l[ib / 2] >> 4 * (ib % 2)) & 0xF) | (((scales_h >> 2 * ib) & 3) << 4);
            const uint8x16_t q  = vld1q_u8(qs);
            const int8x16_t  w0 = vqtbl1q_s8(tbl, vandq_u8(q, m4)), w1 = vqtbl1q_s8(tbl, vshrq_n_u8(q, 4));
            int32x4_t        hi, lo;
            DOT32(hi, lo, w0, w1, xh, xl);
            ihi = vmlaq_n_s32(ihi, hi, ls - 32);
            ilo = vmlaq_n_s32(ilo, lo, ls - 32);
        }
        acc = vfmaq_n_f32(acc, join_f(ihi, ilo), f16(p) * x->lo->scale[b]);
    }
    return vaddvq_f32(acc);
}

// Q4_K, and Q5_K with its extra high bit
static inline float dot2_k45(const uint8_t * p, const q4e_xq * x, bool q5) {
    const uint8x16_t m4   = vdupq_n_u8(0xF);
    const uint8x16_t b16  = vdupq_n_u8(16);
    float32x4_t      acc  = vdupq_n_f32(0);
    float            mins = 0;
    const int8_t *   xh = x->q, * xl = x->lo->q;
    for (int b = 0; b < x->n / 256; b++, p += q5 ? 176 : 144) {
        const uint8_t *  scales = p + 4;
        const uint8_t *  qs     = p + (q5 ? 48 : 16);
        const uint8x16_t h0 = q5 ? vld1q_u8(p + 16) : vdupq_n_u8(0), h1 = q5 ? vld1q_u8(p + 32) : vdupq_n_u8(0);
        const int16_t *  bh = x->bsums + b * 8, * bl = x->lo->bsums + b * 8;
        int32x4_t        ihi = vdupq_n_s32(0), ilo = vdupq_n_s32(0);
        int32_t          mhi = 0, mlo = 0;
        for (int is = 0; is < 8; is += 2, qs += 32, xh += 64, xl += 64) {
            int sc1, m1, sc2, m2;
            scale_min_k4(is, scales, &sc1, &m1);
            scale_min_k4(is + 1, scales, &sc2, &m2);
            const uint8x16_t q0 = vld1q_u8(qs), q1 = vld1q_u8(qs + 16);
            uint8x16_t       a0 = vandq_u8(q0, m4), a1 = vandq_u8(q1, m4), c0 = vshrq_n_u8(q0, 4), c1 = vshrq_n_u8(q1, 4);
            if (q5) {
                const uint8x16_t u1 = vdupq_n_u8((uint8_t) (1 << is)), u2 = vdupq_n_u8((uint8_t) (2 << is));
                a0 = vaddq_u8(a0, vandq_u8(vtstq_u8(h0, u1), b16));
                a1 = vaddq_u8(a1, vandq_u8(vtstq_u8(h1, u1), b16));
                c0 = vaddq_u8(c0, vandq_u8(vtstq_u8(h0, u2), b16));
                c1 = vaddq_u8(c1, vandq_u8(vtstq_u8(h1, u2), b16));
            }
            int32x4_t hi, lo;
            DOT32(hi, lo, vreinterpretq_s8_u8(a0), vreinterpretq_s8_u8(a1), xh, xl);
            ihi = vmlaq_n_s32(ihi, hi, sc1);
            ilo = vmlaq_n_s32(ilo, lo, sc1);
            DOT32(hi, lo, vreinterpretq_s8_u8(c0), vreinterpretq_s8_u8(c1), xh + 32, xl + 32);
            ihi = vmlaq_n_s32(ihi, hi, sc2);
            ilo = vmlaq_n_s32(ilo, lo, sc2);
            mhi += m1 * bh[is] + m2 * bh[is + 1];
            mlo += m1 * bl[is] + m2 * bl[is + 1];
        }
        const float s = x->lo->scale[b];
        acc   = vfmaq_n_f32(acc, join_f(ihi, ilo), f16(p) * s);
        mins += f16(p + 2) * s * ((float) mhi * 128.0f + (float) mlo);
    }
    return vaddvq_f32(acc) - mins;
}

static float dot2_q4_k(const uint8_t * p, const q4e_xq * x) {
    return dot2_k45(p, x, false);
}

static float dot2_q5_k(const uint8_t * p, const q4e_xq * x) {
    return dot2_k45(p, x, true);
}

static float dot2_q6_k(const uint8_t * p, const q4e_xq * x) {
    const uint8x16_t m4  = vdupq_n_u8(0xF);
    const uint8x16_t m2  = vdupq_n_u8(3);
    const int8x16_t  off = vdupq_n_s8(32);
    float32x4_t      acc = vdupq_n_f32(0);
    const int8_t *   xh = x->q, * xl = x->lo->q;
    for (int b = 0; b < x->n / 256; b++, p += 210) {
        const uint8_t * ql  = p;
        const uint8_t * qh  = p + 128;
        const int8_t *  sc  = (const int8_t *) p + 192;
        int32x4_t       ihi = vdupq_n_s32(0), ilo = vdupq_n_s32(0);
        for (int half = 0; half < 2; half++, ql += 64, qh += 32, sc += 8, xh += 128, xl += 128) {
            for (int v = 0; v < 2; v++) {
                const uint8x16_t a = vld1q_u8(ql + 16 * v), c = vld1q_u8(ql + 32 + 16 * v), h = vld1q_u8(qh + 16 * v);
                const int8x16_t  w[4] = {
                    vsubq_s8(vreinterpretq_s8_u8(vorrq_u8(vandq_u8(a, m4), vshlq_n_u8(vandq_u8(h, m2), 4))), off),
                    vsubq_s8(vreinterpretq_s8_u8(vorrq_u8(vandq_u8(c, m4), vshlq_n_u8(vandq_u8(vshrq_n_u8(h, 2), m2), 4))), off),
                    vsubq_s8(vreinterpretq_s8_u8(vorrq_u8(vshrq_n_u8(a, 4), vshlq_n_u8(vandq_u8(vshrq_n_u8(h, 4), m2), 4))), off),
                    vsubq_s8(vreinterpretq_s8_u8(vorrq_u8(vshrq_n_u8(c, 4), vshlq_n_u8(vshrq_n_u8(h, 6), 4))), off),
                };
                for (int k = 0; k < 4; k++) {
                    const int o = 32 * k + 16 * v;
                    ihi = vmlaq_n_s32(ihi, vdotq_s32(vdupq_n_s32(0), w[k], vld1q_s8(xh + o)), sc[2 * k + v]);
                    ilo = vmlaq_n_s32(ilo, vdotq_s32(vdupq_n_s32(0), w[k], vld1q_s8(xl + o)), sc[2 * k + v]);
                }
            }
        }
        acc = vfmaq_n_f32(acc, join_f(ihi, ilo), f16(p + 208) * x->lo->scale[b]);
    }
    return vaddvq_f32(acc);
}

static float dot_f32(const uint8_t * p, const float * x, int n) {
    float32x4_t a0 = vdupq_n_f32(0), a1 = a0, a2 = a0, a3 = a0;
    for (int i = 0; i < n; i += 16) {
        a0 = vfmaq_f32(a0, vld1q_f32((const float *) (const void *) p + i), vld1q_f32(x + i));
        a1 = vfmaq_f32(a1, vld1q_f32((const float *) (const void *) p + i + 4), vld1q_f32(x + i + 4));
        a2 = vfmaq_f32(a2, vld1q_f32((const float *) (const void *) p + i + 8), vld1q_f32(x + i + 8));
        a3 = vfmaq_f32(a3, vld1q_f32((const float *) (const void *) p + i + 12), vld1q_f32(x + i + 12));
    }
    return vaddvq_f32(vaddq_f32(vaddq_f32(a0, a1), vaddq_f32(a2, a3)));
}

static float dot_bf16(const uint8_t * p, const float * x, int n) {
    float32x4_t a0 = vdupq_n_f32(0), a1 = a0;
    for (int i = 0; i < n; i += 8) {
        const uint16x8_t h = vld1q_u16((const uint16_t *) (const void *) p + i);
        a0 = vfmaq_f32(a0, vreinterpretq_f32_u32(vshll_n_u16(vget_low_u16(h), 16)), vld1q_f32(x + i));
        a1 = vfmaq_f32(a1, vreinterpretq_f32_u32(vshll_n_u16(vget_high_u16(h), 16)), vld1q_f32(x + i + 4));
    }
    return vaddvq_f32(vaddq_f32(a0, a1));
}

static float dot_f16(const uint8_t * p, const float * x, int n) {
    float32x4_t a0 = vdupq_n_f32(0), a1 = a0;
    for (int i = 0; i < n; i += 8) {
        const float16x8_t h = vreinterpretq_f16_u16(vld1q_u16((const uint16_t *) (const void *) p + i));
        a0 = vfmaq_f32(a0, vcvt_f32_f16(vget_low_f16(h)), vld1q_f32(x + i));
        a1 = vfmaq_f32(a1, vcvt_f32_f16(vget_high_f16(h)), vld1q_f32(x + i + 4));
    }
    return vaddvq_f32(vaddq_f32(a0, a1));
}

bool q4e_type_is_float(uint32_t type) {
    return type == Q4E_T_F32 || type == Q4E_T_F16 || type == Q4E_T_BF16;
}

bool q4e_matvec(uint32_t type, const void * w, int n_cols, int row0, int row1, const float * x, const q4e_xq * xq, float * y) {
    const uint64_t  row_bytes = q4e_type_bytes(type, (uint64_t) n_cols);
    const uint8_t * p         = (const uint8_t *) w + (uint64_t) row0 * row_bytes;
    if (row_bytes == 0) {
        return false;
    }
    if (q4e_type_is_float(type)) {
        if (!x || n_cols % 16 != 0) {
            return false;
        }
        float (*dot)(const uint8_t *, const float *, int) = type == Q4E_T_F32 ? dot_f32 : type == Q4E_T_BF16 ? dot_bf16 : dot_f16;
        for (int r = row0; r < row1; r++, p += row_bytes) {
            y[r] = dot(p, x, n_cols);
        }
        return true;
    }
    float (*dot)(const uint8_t *, const q4e_xq *);
    float (*dot2)(const uint8_t *, const q4e_xq *);
    switch (type) {
        case Q4E_T_Q8_0:   dot = dot_q8_0;   dot2 = dot2_q8_0; break;
        case Q4E_T_Q4_K:   dot = dot_q4_k;   dot2 = dot2_q4_k; break;
        case Q4E_T_Q5_K:   dot = dot_q5_k;   dot2 = dot2_q5_k; break;
        case Q4E_T_Q6_K:   dot = dot_q6_k;   dot2 = dot2_q6_k; break;
        case Q4E_T_IQ4_NL: dot = dot_iq4_nl; dot2 = dot2_iq4_nl; break;
        case Q4E_T_IQ4_XS: dot = dot_iq4_xs; dot2 = dot2_iq4_xs; break;
        default:           return false;
    }
    if (!xq || xq->n != n_cols || n_cols % 256 != 0) {
        return false;
    }
    if (xq->fine) {
        for (int r = row0; r < row1; r++, p += row_bytes) {
            y[r] = dot2(p, xq);
        }
    } else {
        for (int r = row0; r < row1; r++, p += row_bytes) {
            y[r] = dot(p, xq);
        }
    }
    return true;
}

//
// one row decoded once, for products with many inputs
//

#define MAX_ROW 8192

typedef struct {
    int8_t q[MAX_ROW];          // the weights as int8
    float  scale[MAX_ROW / 16]; // per sub-block of sb values
    float  minv[MAX_ROW / 32];  // Q4_K, Q5_K: the min of each sub-block of 32 values
    int    sb;                  // 16 or 32
    bool   has_min;
} row_t;

static void decode_row(uint32_t type, const uint8_t * p, int n, row_t * r) {
    const int8x16_t  tbl = vld1q_s8(KV_IQ4NL);
    const uint8x16_t m4  = vdupq_n_u8(0xF);
    int8_t *         q   = r->q;
    r->sb      = 32;
    r->has_min = false;
    switch (type) {
        case Q4E_T_Q8_0:
            for (int b = 0; b < n / 32; b++, p += 34, q += 32) {
                memcpy(q, p + 2, 32);
                r->scale[b] = f16(p);
            }
            break;
        case Q4E_T_IQ4_NL:
            for (int b = 0; b < n / 32; b++, p += 18, q += 32) {
                const uint8x16_t v = vld1q_u8(p + 2);
                vst1q_s8(q, vqtbl1q_s8(tbl, vandq_u8(v, m4)));
                vst1q_s8(q + 16, vqtbl1q_s8(tbl, vshrq_n_u8(v, 4)));
                r->scale[b] = f16(p);
            }
            break;
        case Q4E_T_IQ4_XS:
            for (int b = 0; b < n / 256; b++, p += 136) {
                const float d = f16(p);
                uint16_t    scales_h;
                memcpy(&scales_h, p + 2, 2);
                const uint8_t * scales_l = p + 4;
                for (int ib = 0; ib < 8; ib++, q += 32) {
                    const int        ls = ((scales_l[ib / 2] >> 4 * (ib % 2)) & 0xF) | (((scales_h >> 2 * ib) & 3) << 4);
                    const uint8x16_t v  = vld1q_u8(p + 8 + 16 * ib);
                    vst1q_s8(q, vqtbl1q_s8(tbl, vandq_u8(v, m4)));
                    vst1q_s8(q + 16, vqtbl1q_s8(tbl, vshrq_n_u8(v, 4)));
                    r->scale[b * 8 + ib] = d * (float) (ls - 32);
                }
            }
            break;
        case Q4E_T_Q4_K:
        case Q4E_T_Q5_K: {
            const bool       q5  = type == Q4E_T_Q5_K;
            const uint8x16_t b16 = vdupq_n_u8(16);
            r->has_min = true;
            for (int b = 0; b < n / 256; b++, p += q5 ? 176 : 144) {
                const float      d = f16(p), dmin = f16(p + 2);
                const uint8_t *  scales = p + 4;
                const uint8_t *  qs     = p + (q5 ? 48 : 16);
                const uint8x16_t h0 = q5 ? vld1q_u8(p + 16) : vdupq_n_u8(0), h1 = q5 ? vld1q_u8(p + 32) : vdupq_n_u8(0);
                for (int is = 0; is < 8; is += 2, qs += 32, q += 64) {
                    int sc1, m1, sc2, m2;
                    scale_min_k4(is, scales, &sc1, &m1);
                    scale_min_k4(is + 1, scales, &sc2, &m2);
                    const uint8x16_t u1 = vdupq_n_u8((uint8_t) (1 << is)), u2 = vdupq_n_u8((uint8_t) (2 << is));
                    const uint8x16_t q0 = vld1q_u8(qs), q1 = vld1q_u8(qs + 16);
                    // the high bit of Q5_K; h0 and h1 are zero for Q4_K
                    vst1q_u8((uint8_t *) q, vaddq_u8(vandq_u8(q0, m4), vandq_u8(vtstq_u8(h0, u1), b16)));
                    vst1q_u8((uint8_t *) q + 16, vaddq_u8(vandq_u8(q1, m4), vandq_u8(vtstq_u8(h1, u1), b16)));
                    vst1q_u8((uint8_t *) q + 32, vaddq_u8(vshrq_n_u8(q0, 4), vandq_u8(vtstq_u8(h0, u2), b16)));
                    vst1q_u8((uint8_t *) q + 48, vaddq_u8(vshrq_n_u8(q1, 4), vandq_u8(vtstq_u8(h1, u2), b16)));
                    r->scale[b * 8 + is]     = d * (float) sc1;
                    r->scale[b * 8 + is + 1] = d * (float) sc2;
                    r->minv[b * 8 + is]      = dmin * (float) m1;
                    r->minv[b * 8 + is + 1]  = dmin * (float) m2;
                }
            }
        } break;
        case Q4E_T_Q6_K: {
            const uint8x16_t m2  = vdupq_n_u8(3);
            const int8x16_t  off = vdupq_n_s8(32);
            r->sb = 16;
            for (int b = 0; b < n / 256; b++, p += 210) {
                const uint8_t * ql = p;
                const uint8_t * qh = p + 128;
                const int8_t *  sc = (const int8_t *) p + 192;
                const float     d  = f16(p + 208);
                for (int half = 0; half < 2; half++, ql += 64, qh += 32, q += 128) {
                    for (int v = 0; v < 2; v++) {
                        const uint8x16_t a = vld1q_u8(ql + 16 * v), c = vld1q_u8(ql + 32 + 16 * v), h = vld1q_u8(qh + 16 * v);
                        vst1q_s8(q + 16 * v, vsubq_s8(vreinterpretq_s8_u8(vorrq_u8(vandq_u8(a, m4), vshlq_n_u8(vandq_u8(h, m2), 4))), off));
                        vst1q_s8(q + 32 + 16 * v, vsubq_s8(vreinterpretq_s8_u8(vorrq_u8(vandq_u8(c, m4), vshlq_n_u8(vandq_u8(vshrq_n_u8(h, 2), m2), 4))), off));
                        vst1q_s8(q + 64 + 16 * v, vsubq_s8(vreinterpretq_s8_u8(vorrq_u8(vshrq_n_u8(a, 4), vshlq_n_u8(vandq_u8(vshrq_n_u8(h, 4), m2), 4))), off));
                        vst1q_s8(q + 96 + 16 * v, vsubq_s8(vreinterpretq_s8_u8(vorrq_u8(vshrq_n_u8(c, 4), vshlq_n_u8(vshrq_n_u8(h, 6), 4))), off));
                    }
                }
                for (int k = 0; k < 16; k++) {
                    r->scale[b * 16 + k] = d * (float) sc[k];
                }
            }
        } break;
        default:
            break;
    }
}

// the decoded row times one input; with fine, value and rest are joined as int32 before the scale
static float dot_row(const row_t * r, int n, const q4e_xq * x) {
    const int8_t * w   = r->q;
    const int8_t * xh  = x->q;
    const int8_t * xl  = x->lo->q;
    const float *  xs  = x->fine ? x->lo->scale : x->scale;
    float32x4_t    acc = vdupq_n_f32(0);
    if (r->sb == 32) {
        for (int k = 0; k < n / 32; k++, w += 32, xh += 32, xl += 32) {
            const int8x16_t w0 = vld1q_s8(w), w1 = vld1q_s8(w + 16);
            int32x4_t       s  = vdotq_s32(vdotq_s32(vdupq_n_s32(0), w0, vld1q_s8(xh)), w1, vld1q_s8(xh + 16));
            if (x->fine) {
                s = vaddq_s32(vshlq_n_s32(s, 7), vdotq_s32(vdotq_s32(vdupq_n_s32(0), w0, vld1q_s8(xl)), w1, vld1q_s8(xl + 16)));
            }
            acc = vfmaq_n_f32(acc, vcvtq_f32_s32(s), r->scale[k] * xs[k >> 3]);
        }
    } else {
        for (int k = 0; k < n / 16; k++, w += 16, xh += 16, xl += 16) {
            const int8x16_t w0 = vld1q_s8(w);
            int32x4_t       s  = vdotq_s32(vdupq_n_s32(0), w0, vld1q_s8(xh));
            if (x->fine) {
                s = vaddq_s32(vshlq_n_s32(s, 7), vdotq_s32(vdupq_n_s32(0), w0, vld1q_s8(xl)));
            }
            acc = vfmaq_n_f32(acc, vcvtq_f32_s32(s), r->scale[k] * xs[k >> 4]);
        }
    }
    float y = vaddvq_f32(acc);
    if (r->has_min) {
        float32x4_t m = vdupq_n_f32(0);
        for (int k = 0; k < n / 32; k += 4) {
            m = vfmaq_f32(m, vld1q_f32(r->minv + k), vld1q_f32(x->xmin + k));
        }
        y -= vaddvq_f32(m);
    }
    return y;
}

bool q4e_matmul(uint32_t type, const void * w, int n_cols, int row0, int row1, int n_in, const float * const * x, const q4e_xq * const * xq,
                float * const * y) {
    const uint64_t  row_bytes = q4e_type_bytes(type, (uint64_t) n_cols);
    const uint8_t * p         = (const uint8_t *) w + (uint64_t) row0 * row_bytes;
    if (row_bytes == 0) {
        return false;
    }
    if (q4e_type_is_float(type)) {
        if (!x || n_cols % 16 != 0) {
            return false;
        }
        float (*dot)(const uint8_t *, const float *, int) = type == Q4E_T_F32 ? dot_f32 : type == Q4E_T_BF16 ? dot_bf16 : dot_f16;
        for (int r = row0; r < row1; r++, p += row_bytes) {
            for (int t = 0; t < n_in; t++) {
                y[t][r] = dot(p, x[t], n_cols);
            }
        }
        return true;
    }
    if (!xq || n_cols % 256 != 0 || n_cols > MAX_ROW ||
        !(type == Q4E_T_Q8_0 || type == Q4E_T_Q4_K || type == Q4E_T_Q5_K || type == Q4E_T_Q6_K || type == Q4E_T_IQ4_NL || type == Q4E_T_IQ4_XS)) {
        return false;
    }
    row_t row;
    for (int r = row0; r < row1; r++, p += row_bytes) {
        decode_row(type, p, n_cols, &row);
        for (int t = 0; t < n_in; t++) {
            y[t][r] = dot_row(&row, n_cols, xq[t]);
        }
    }
    return true;
}

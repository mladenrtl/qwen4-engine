#include "q4e_quant.h"

#include "q4e_gguf.h"

#include <string.h>

// scalar reference decoders for the block formats of ggml; the fast kernels are checked against these

static const int8_t KV_IQ4NL[16] = { -127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113 };

static float f16(const uint8_t * p) {
    __fp16 h;
    memcpy(&h, p, 2);
    return (float) h;
}

static float bf16(const uint8_t * p) {
    uint16_t h;
    memcpy(&h, p, 2);
    uint32_t u = (uint32_t) h << 16;
    float    f;
    memcpy(&f, &u, 4);
    return f;
}

// 6-bit scale and min of sub-block j of a K-quant super-block
static void scale_min_k4(int j, const uint8_t * q, uint8_t * sc, uint8_t * m) {
    if (j < 4) {
        *sc = q[j] & 63;
        *m  = q[j + 4] & 63;
    } else {
        *sc = (uint8_t) ((q[j + 4] & 0xF) | ((q[j - 4] >> 6) << 4));
        *m  = (uint8_t) ((q[j + 4] >> 4) | ((q[j] >> 6) << 4));
    }
}

static void dequant_q8_0(const uint8_t * p, float * y, uint64_t n_blocks) {
    for (uint64_t b = 0; b < n_blocks; b++, p += 34, y += 32) {
        const float d = f16(p);
        for (int j = 0; j < 32; j++) {
            y[j] = d * (int8_t) p[2 + j];
        }
    }
}

static void dequant_q4_k(const uint8_t * p, float * y, uint64_t n_blocks) {
    for (uint64_t b = 0; b < n_blocks; b++, p += 144) {
        const float     d      = f16(p);
        const float     dmin   = f16(p + 2);
        const uint8_t * scales = p + 4;
        const uint8_t * q      = p + 16;
        for (int is = 0; is < 8; is += 2, q += 32) {
            uint8_t sc, m;
            scale_min_k4(is, scales, &sc, &m);
            const float d1 = d * sc, m1 = dmin * m;
            scale_min_k4(is + 1, scales, &sc, &m);
            const float d2 = d * sc, m2 = dmin * m;
            for (int l = 0; l < 32; l++) {
                *y++ = d1 * (q[l] & 0xF) - m1;
            }
            for (int l = 0; l < 32; l++) {
                *y++ = d2 * (q[l] >> 4) - m2;
            }
        }
    }
}

static void dequant_q5_k(const uint8_t * p, float * y, uint64_t n_blocks) {
    for (uint64_t b = 0; b < n_blocks; b++, p += 176) {
        const float     d      = f16(p);
        const float     dmin   = f16(p + 2);
        const uint8_t * scales = p + 4;
        const uint8_t * qh     = p + 16;
        const uint8_t * ql     = p + 48;
        uint8_t         u1 = 1, u2 = 2;
        for (int is = 0; is < 8; is += 2, ql += 32, u1 <<= 2, u2 <<= 2) {
            uint8_t sc, m;
            scale_min_k4(is, scales, &sc, &m);
            const float d1 = d * sc, m1 = dmin * m;
            scale_min_k4(is + 1, scales, &sc, &m);
            const float d2 = d * sc, m2 = dmin * m;
            for (int l = 0; l < 32; l++) {
                *y++ = d1 * ((ql[l] & 0xF) + (qh[l] & u1 ? 16 : 0)) - m1;
            }
            for (int l = 0; l < 32; l++) {
                *y++ = d2 * ((ql[l] >> 4) + (qh[l] & u2 ? 16 : 0)) - m2;
            }
        }
    }
}

static void dequant_q6_k(const uint8_t * p, float * y, uint64_t n_blocks) {
    for (uint64_t b = 0; b < n_blocks; b++, p += 210) {
        const uint8_t * ql = p;
        const uint8_t * qh = p + 128;
        const int8_t *  sc = (const int8_t *) p + 192;
        const float     d  = f16(p + 208);
        for (int n = 0; n < 256; n += 128, y += 128, ql += 64, qh += 32, sc += 8) {
            for (int l = 0; l < 32; l++) {
                const int    is = l / 16;
                const int8_t q1 = (int8_t) ((ql[l] & 0xF) | (((qh[l] >> 0) & 3) << 4)) - 32;
                const int8_t q2 = (int8_t) ((ql[l + 32] & 0xF) | (((qh[l] >> 2) & 3) << 4)) - 32;
                const int8_t q3 = (int8_t) ((ql[l] >> 4) | (((qh[l] >> 4) & 3) << 4)) - 32;
                const int8_t q4 = (int8_t) ((ql[l + 32] >> 4) | (((qh[l] >> 6) & 3) << 4)) - 32;
                y[l]      = d * sc[is + 0] * q1;
                y[l + 32] = d * sc[is + 2] * q2;
                y[l + 64] = d * sc[is + 4] * q3;
                y[l + 96] = d * sc[is + 6] * q4;
            }
        }
    }
}

static void dequant_iq4_nl(const uint8_t * p, float * y, uint64_t n_blocks) {
    for (uint64_t b = 0; b < n_blocks; b++, p += 18, y += 32) {
        const float d = f16(p);
        for (int j = 0; j < 16; j++) {
            y[j]      = d * KV_IQ4NL[p[2 + j] & 0xF];
            y[j + 16] = d * KV_IQ4NL[p[2 + j] >> 4];
        }
    }
}

static void dequant_iq4_xs(const uint8_t * p, float * y, uint64_t n_blocks) {
    for (uint64_t b = 0; b < n_blocks; b++, p += 136) {
        const float d = f16(p);
        uint16_t    scales_h;
        memcpy(&scales_h, p + 2, 2);
        const uint8_t * scales_l = p + 4;
        const uint8_t * qs       = p + 8;
        for (int ib = 0; ib < 8; ib++, qs += 16, y += 32) {
            const int   ls = ((scales_l[ib / 2] >> 4 * (ib % 2)) & 0xF) | (((scales_h >> 2 * ib) & 3) << 4);
            const float dl = d * (ls - 32);
            for (int j = 0; j < 16; j++) {
                y[j]      = dl * KV_IQ4NL[qs[j] & 0xF];
                y[j + 16] = dl * KV_IQ4NL[qs[j] >> 4];
            }
        }
    }
}

bool q4e_dequant(uint32_t type, const void * src, float * dst, uint64_t n) {
    const uint8_t * p = src;
    switch (type) {
        case Q4E_T_F32:    memcpy(dst, src, n * 4); return true;
        case Q4E_T_F16:    for (uint64_t i = 0; i < n; i++) { dst[i] = f16(p + 2 * i); } return true;
        case Q4E_T_BF16:   for (uint64_t i = 0; i < n; i++) { dst[i] = bf16(p + 2 * i); } return true;
        case Q4E_T_Q8_0:   dequant_q8_0(p, dst, n / 32); return true;
        case Q4E_T_Q4_K:   dequant_q4_k(p, dst, n / 256); return true;
        case Q4E_T_Q5_K:   dequant_q5_k(p, dst, n / 256); return true;
        case Q4E_T_Q6_K:   dequant_q6_k(p, dst, n / 256); return true;
        case Q4E_T_IQ4_NL: dequant_iq4_nl(p, dst, n / 32); return true;
        case Q4E_T_IQ4_XS: dequant_iq4_xs(p, dst, n / 256); return true;
        default:           return false;
    }
}

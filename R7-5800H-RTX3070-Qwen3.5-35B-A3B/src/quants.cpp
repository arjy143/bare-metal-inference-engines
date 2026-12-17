#include "quants.h"
#include "iq_tables.h"
#include <immintrin.h>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>

static inline float f16(uint16_t h) { return _cvtsh_ss(h); }

struct BQ8_0 { uint16_t d; int8_t qs[32]; };
struct BQ5K { uint16_t d, dmin; uint8_t scales[12]; uint8_t qh[32]; uint8_t qs[128]; };
struct BQ6K { uint8_t ql[128]; uint8_t qh[64]; int8_t scales[16]; uint16_t d; };
struct BIQ3 { uint16_t d; uint8_t qs[96]; };
struct BIQ4 { uint16_t d; uint16_t scales_h; uint8_t scales_l[4]; uint8_t qs[128]; };
static_assert(sizeof(BQ8_0) == 34 && sizeof(BQ5K) == 176 && sizeof(BQ6K) == 210, "block sizes");
static_assert(sizeof(BIQ3) == 98 && sizeof(BIQ4) == 136, "block sizes");

static inline void scale_min_k4(int j, const uint8_t *q, uint8_t *d, uint8_t *m) {
    if (j < 4) { *d = q[j] & 63; *m = q[j + 4] & 63; }
    else { *d = (q[j + 4] & 0xF) | ((q[j - 4] >> 6) << 4); *m = (q[j + 4] >> 4) | ((q[j - 0] >> 6) << 4); }
}

// ---- integer views of the blocks (used by the reference dot and the repacker)
// q6k: q[256] in 0..63 (stored value, subtract 32), sc[16]
static void q6k_ints(const BQ6K *b, uint8_t *q) {
    for (int h = 0; h < 2; h++) {
        const uint8_t *ql = b->ql + 64 * h, *qh = b->qh + 32 * h;
        for (int l = 0; l < 32; l++) {
            q[128 * h + l] = (ql[l] & 0xF) | (((qh[l] >> 0) & 3) << 4);
            q[128 * h + 32 + l] = (ql[l + 32] & 0xF) | (((qh[l] >> 2) & 3) << 4);
            q[128 * h + 64 + l] = (ql[l] >> 4) | (((qh[l] >> 4) & 3) << 4);
            q[128 * h + 96 + l] = (ql[l + 32] >> 4) | (((qh[l] >> 6) & 3) << 4);
        }
    }
}
static void q5k_ints(const BQ5K *b, uint8_t *q, uint8_t *sc, uint8_t *mn) {
    for (int j = 0; j < 4; j++) {
        const uint8_t *ql = b->qs + 32 * j;
        for (int l = 0; l < 32; l++) {
            q[64 * j + l] = (ql[l] & 0xF) + (((b->qh[l] >> (2 * j)) & 1) << 4);
            q[64 * j + 32 + l] = (ql[l] >> 4) + (((b->qh[l] >> (2 * j + 1)) & 1) << 4);
        }
    }
    for (int s = 0; s < 8; s++) scale_min_k4(s, b->scales, &sc[s], &mn[s]);
}
static void iq3_ints(const BIQ3 *b, int8_t *q, int *sub_scale /*8: 2*ls+1*/) {
    const uint8_t *qs = b->qs, *ss = b->qs + 64;
    for (int ib = 0; ib < 8; ib++) {
        uint32_t aux;
        memcpy(&aux, ss + 4 * ib, 4);
        sub_scale[ib] = 2 * (int)(aux >> 28) + 1;
        for (int l = 0; l < 4; l++) {
            uint8_t signs = ksigns_iq2xs[(aux >> 7 * l) & 127];
            const uint8_t *g1 = (const uint8_t *)(iq3xxs_grid + qs[8 * ib + 2 * l]);
            const uint8_t *g2 = (const uint8_t *)(iq3xxs_grid + qs[8 * ib + 2 * l + 1]);
            for (int j = 0; j < 4; j++) {
                q[32 * ib + 8 * l + j] = (int8_t)(signs & kmask_iq2xs[j] ? -g1[j] : g1[j]);
                q[32 * ib + 8 * l + 4 + j] = (int8_t)(signs & kmask_iq2xs[j + 4] ? -g2[j] : g2[j]);
            }
        }
    }
}
static void iq4_ints(const BIQ4 *b, int8_t *q, int *ls) {
    for (int ib = 0; ib < 8; ib++) {
        ls[ib] = (((b->scales_l[ib / 2] >> 4 * (ib % 2)) & 0xf) | (((b->scales_h >> 2 * ib) & 3) << 4)) - 32;
        for (int j = 0; j < 16; j++) {
            q[32 * ib + j] = kvalues_iq4nl[b->qs[16 * ib + j] & 0xf];
            q[32 * ib + 16 + j] = kvalues_iq4nl[b->qs[16 * ib + j] >> 4];
        }
    }
}

static const int8_t q4l_values[16] = {4, 12, 20, 28, 36, 44, 52, 62, -4, -12, -20, -28, -36, -44, -52, -62};

void iq3_to_q4l(const void *src, void *dst, int64_t n) {
    const BIQ3 *b = (const BIQ3 *)src;
    uint8_t *o = (uint8_t *)dst;
    int8_t q[256];
    int ss[8];
    for (int64_t i = 0; i < n / 256; i++, o += Q4L_BLOCK_BYTES) {
        iq3_ints(&b[i], q, ss);
        memcpy(o, &b[i].d, 2);
        for (int u = 0; u < 8; u++) o[2 + u] = (uint8_t)ss[u];
        uint8_t *nb = o + 10;
        for (int u = 0; u < 8; u++)
            for (int j = 0; j < 16; j++) {
                uint8_t c[2];
                for (int h = 0; h < 2; h++) {
                    int v = q[32 * u + 16 * h + j];
                    int a = v < 0 ? -v : v;
                    int code = a == 62 ? 7 : (a - 4) >> 3;
                    if (v < 0) code += 8;
                    c[h] = (uint8_t)code;
                }
                nb[16 * u + j] = c[0] | (c[1] << 4);
            }
    }
}

void dequant_row(uint32_t type, const void *src, float *y, int64_t n) {
    switch (type) {
    case GT_Q4L: {
        const uint8_t *b = (const uint8_t *)src;
        for (int64_t i = 0; i < n / 256; i++, b += Q4L_BLOCK_BYTES) {
            uint16_t dh;
            memcpy(&dh, b, 2);
            float d = f16(dh);
            for (int u = 0; u < 8; u++)
                for (int j = 0; j < 16; j++) {
                    y[256 * i + 32 * u + j] = d * b[2 + u] * 0.25f * q4l_values[b[10 + 16 * u + j] & 15];
                    y[256 * i + 32 * u + 16 + j] = d * b[2 + u] * 0.25f * q4l_values[b[10 + 16 * u + j] >> 4];
                }
        }
        return;
    }
    case GT_F32: memcpy(y, src, n * 4); return;
    case GT_F16: for (int64_t i = 0; i < n; i++) y[i] = f16(((const uint16_t *)src)[i]); return;
    case GT_Q8_0: {
        const BQ8_0 *b = (const BQ8_0 *)src;
        for (int64_t i = 0; i < n / 32; i++) for (int j = 0; j < 32; j++) y[32 * i + j] = f16(b[i].d) * b[i].qs[j];
        return;
    }
    case GT_Q6_K: {
        const BQ6K *b = (const BQ6K *)src;
        uint8_t q[256];
        for (int64_t i = 0; i < n / 256; i++) {
            q6k_ints(&b[i], q);
            float d = f16(b[i].d);
            for (int w = 0; w < 256; w++) y[256 * i + w] = d * b[i].scales[w / 16] * ((int)q[w] - 32);
        }
        return;
    }
    case GT_Q5_K: {
        const BQ5K *b = (const BQ5K *)src;
        uint8_t q[256], sc[8], mn[8];
        for (int64_t i = 0; i < n / 256; i++) {
            q5k_ints(&b[i], q, sc, mn);
            float d = f16(b[i].d), dm = f16(b[i].dmin);
            for (int w = 0; w < 256; w++) y[256 * i + w] = d * sc[w / 32] * q[w] - dm * mn[w / 32];
        }
        return;
    }
    case GT_IQ3_XXS: {
        const BIQ3 *b = (const BIQ3 *)src;
        int8_t q[256];
        int ss[8];
        for (int64_t i = 0; i < n / 256; i++) {
            iq3_ints(&b[i], q, ss);
            float d = f16(b[i].d);
            for (int w = 0; w < 256; w++) y[256 * i + w] = d * ss[w / 32] * 0.25f * q[w];
        }
        return;
    }
    case GT_IQ4_XS: {
        const BIQ4 *b = (const BIQ4 *)src;
        int8_t q[256];
        int ls[8];
        for (int64_t i = 0; i < n / 256; i++) {
            iq4_ints(&b[i], q, ls);
            float d = f16(b[i].d);
            for (int w = 0; w < 256; w++) y[256 * i + w] = d * ls[w / 32] * q[w];
        }
        return;
    }
    }
    fprintf(stderr, "dequant_row: type %u unsupported\n", type);
    exit(1);
}

void quantize_q8k(const float *x, BlockQ8K *y, int64_t n) {
    for (int64_t i = 0; i < n / QK_K; i++) {
        const float *xb = x + i * QK_K;
        float amax = 0, mx = 0;
        for (int j = 0; j < QK_K; j++) {
            float a = fabsf(xb[j]);
            if (a > amax) { amax = a; mx = xb[j]; }
        }
        if (amax == 0) { memset(&y[i], 0, sizeof(BlockQ8K)); continue; }
        const float iscale = -127.f / mx;
        for (int j = 0; j < QK_K; j++) {
            int v = (int)nearbyintf(iscale * xb[j]);
            y[i].qs[j] = (int8_t)(v > 127 ? 127 : v < -128 ? -128 : v);
        }
        for (int j = 0; j < QK_K / 16; j++) {
            int s = 0;
            for (int k = 0; k < 16; k++) s += y[i].qs[16 * j + k];
            y[i].bsums[j] = (int16_t)s;
        }
        y[i].d = 1 / iscale;
    }
}

float vec_dot_ref(uint32_t type, const void *row, const BlockQ8K *y, int n) {
    float w[4096];
    dequant_row(type, row, w, n);
    double s = 0;
    for (int i = 0; i < n; i++) s += (double)w[i] * y[i / 256].d * y[i / 256].qs[i % 256];
    return (float)s;
}

// ---------------------------------------------------------------------------
// AVX2 kernels
// ---------------------------------------------------------------------------
static inline float hsum8(__m256 v) {
    __m128 lo = _mm_add_ps(_mm256_castps256_ps128(v), _mm256_extractf128_ps(v, 1));
    lo = _mm_add_ps(lo, _mm_movehl_ps(lo, lo));
    lo = _mm_add_ss(lo, _mm_movehdup_ps(lo));
    return _mm_cvtss_f32(lo);
}

static uint64_t g_signs64[128];
static struct SignInit {
    SignInit() {
        for (int i = 0; i < 128; i++) {
            uint8_t s = ksigns_iq2xs[i];
            uint64_t v = 0;
            for (int j = 0; j < 8; j++) v |= (uint64_t)((s >> j) & 1 ? 0xFF : 0x01) << (8 * j);
            g_signs64[i] = v;
        }
    }
} g_sign_init;

static inline __m256i mul_add_epi8(__m256i x, __m256i y) {
    return _mm256_maddubs_epi16(_mm256_sign_epi8(x, x), _mm256_sign_epi8(y, x));
}

// 65536-entry table: two grid entries per 16-bit index pair (512 KB, lives in L2/L3)
static uint64_t *g_iq3_pair = nullptr;
static struct PairInit {
    PairInit() {
        g_iq3_pair = (uint64_t *)aligned_alloc(4096, 65536 * 8);
        for (int i = 0; i < 65536; i++) g_iq3_pair[i] = (uint64_t)iq3xxs_grid[i & 255] | ((uint64_t)iq3xxs_grid[i >> 8] << 32);
    }
} g_pair_init;

static inline __m256i iq3_unit_pair(const uint8_t *q3, const uint8_t *gas, const int8_t *q8) {
#ifdef IQ3_PAIR
    {
        uint16_t p[8];
        memcpy(p, q3, 16);
        const __m256i q8_1 = _mm256_loadu_si256((const __m256i *)q8);
        const __m256i q8_2 = _mm256_loadu_si256((const __m256i *)(q8 + 32));
        const __m256i q2_1 = _mm256_set_epi64x(g_iq3_pair[p[3]], g_iq3_pair[p[2]], g_iq3_pair[p[1]], g_iq3_pair[p[0]]);
        const __m256i q2_2 = _mm256_set_epi64x(g_iq3_pair[p[7]], g_iq3_pair[p[6]], g_iq3_pair[p[5]], g_iq3_pair[p[4]]);
        uint32_t a0, a1;
        memcpy(&a0, gas, 4);
        memcpy(&a1, gas + 4, 4);
        const __m256i s2_1 = _mm256_set_epi64x(g_signs64[(a0 >> 21) & 127], g_signs64[(a0 >> 14) & 127],
                                               g_signs64[(a0 >> 7) & 127], g_signs64[a0 & 127]);
        const __m256i s2_2 = _mm256_set_epi64x(g_signs64[(a1 >> 21) & 127], g_signs64[(a1 >> 14) & 127],
                                               g_signs64[(a1 >> 7) & 127], g_signs64[a1 & 127]);
        const __m256i d1 = _mm256_maddubs_epi16(q2_1, _mm256_sign_epi8(q8_1, s2_1));
        const __m256i d2 = _mm256_maddubs_epi16(q2_2, _mm256_sign_epi8(q8_2, s2_2));
        const __m256i p1 = _mm256_madd_epi16(d1, _mm256_set1_epi16((short)(2 * (a0 >> 28) + 1)));
        const __m256i p2 = _mm256_madd_epi16(d2, _mm256_set1_epi16((short)(2 * (a1 >> 28) + 1)));
        return _mm256_add_epi32(p1, p2);
    }
#endif
    // two 32-weight units; returns int32x8 partial sums scaled by (2*ls+1)
    const __m256i q8_1 = _mm256_loadu_si256((const __m256i *)q8);
    const __m256i q8_2 = _mm256_loadu_si256((const __m256i *)(q8 + 32));
#ifdef IQ3_GATHER
    const __m256i q2_1 = _mm256_i32gather_epi32((const int *)iq3xxs_grid, _mm256_cvtepu8_epi32(_mm_loadl_epi64((const __m128i *)q3)), 4);
    const __m256i q2_2 = _mm256_i32gather_epi32((const int *)iq3xxs_grid, _mm256_cvtepu8_epi32(_mm_loadl_epi64((const __m128i *)(q3 + 8))), 4);
#else
    const __m256i q2_1 = _mm256_set_epi32(iq3xxs_grid[q3[7]], iq3xxs_grid[q3[6]], iq3xxs_grid[q3[5]], iq3xxs_grid[q3[4]],
                                          iq3xxs_grid[q3[3]], iq3xxs_grid[q3[2]], iq3xxs_grid[q3[1]], iq3xxs_grid[q3[0]]);
    const __m256i q2_2 = _mm256_set_epi32(iq3xxs_grid[q3[15]], iq3xxs_grid[q3[14]], iq3xxs_grid[q3[13]], iq3xxs_grid[q3[12]],
                                          iq3xxs_grid[q3[11]], iq3xxs_grid[q3[10]], iq3xxs_grid[q3[9]], iq3xxs_grid[q3[8]]);
#endif
    uint32_t a0, a1;
    memcpy(&a0, gas, 4);
    memcpy(&a1, gas + 4, 4);
    const __m256i s2_1 = _mm256_set_epi64x(g_signs64[(a0 >> 21) & 127], g_signs64[(a0 >> 14) & 127],
                                           g_signs64[(a0 >> 7) & 127], g_signs64[a0 & 127]);
    const __m256i s2_2 = _mm256_set_epi64x(g_signs64[(a1 >> 21) & 127], g_signs64[(a1 >> 14) & 127],
                                           g_signs64[(a1 >> 7) & 127], g_signs64[a1 & 127]);
    const __m256i d1 = _mm256_maddubs_epi16(q2_1, _mm256_sign_epi8(q8_1, s2_1));
    const __m256i d2 = _mm256_maddubs_epi16(q2_2, _mm256_sign_epi8(q8_2, s2_2));
    const __m256i p1 = _mm256_madd_epi16(d1, _mm256_set1_epi16((short)(2 * (a0 >> 28) + 1)));
    const __m256i p2 = _mm256_madd_epi16(d2, _mm256_set1_epi16((short)(2 * (a1 >> 28) + 1)));
    return _mm256_add_epi32(p1, p2);
}

static float dot_iq3_xxs(const void *vx, const BlockQ8K *y, int n) {
    const BIQ3 *x = (const BIQ3 *)vx;
    __m256 acc = _mm256_setzero_ps();
    for (int i = 0; i < n / QK_K; i++) {
        const uint8_t *q3 = x[i].qs, *gas = x[i].qs + 64;
        const int8_t *q8 = y[i].qs;
        __m256i s = _mm256_setzero_si256();
        for (int ib = 0; ib < 8; ib += 2) {
            s = _mm256_add_epi32(s, iq3_unit_pair(q3, gas, q8));
            q3 += 16; gas += 8; q8 += 64;
        }
        acc = _mm256_fmadd_ps(_mm256_set1_ps(f16(x[i].d) * y[i].d), _mm256_cvtepi32_ps(s), acc);
    }
    return 0.25f * hsum8(acc);
}

static void dot2_iq3_xxs(const void *vx0, const void *vx1, const BlockQ8K *y, int n, float *out) {
    const BIQ3 *x0 = (const BIQ3 *)vx0, *x1 = (const BIQ3 *)vx1;
    __m256 acc0 = _mm256_setzero_ps(), acc1 = _mm256_setzero_ps();
    for (int i = 0; i < n / QK_K; i++) {
        const uint8_t *qa = x0[i].qs, *ga = x0[i].qs + 64, *qb = x1[i].qs, *gb = x1[i].qs + 64;
        const int8_t *q8 = y[i].qs;
        __m256i s0 = _mm256_setzero_si256(), s1 = _mm256_setzero_si256();
        for (int ib = 0; ib < 8; ib += 2) {
            s0 = _mm256_add_epi32(s0, iq3_unit_pair(qa, ga, q8));
            s1 = _mm256_add_epi32(s1, iq3_unit_pair(qb, gb, q8));
            qa += 16; ga += 8; qb += 16; gb += 8; q8 += 64;
        }
        acc0 = _mm256_fmadd_ps(_mm256_set1_ps(f16(x0[i].d) * y[i].d), _mm256_cvtepi32_ps(s0), acc0);
        acc1 = _mm256_fmadd_ps(_mm256_set1_ps(f16(x1[i].d) * y[i].d), _mm256_cvtepi32_ps(s1), acc1);
    }
    out[0] = 0.25f * hsum8(acc0);
    out[1] = 0.25f * hsum8(acc1);
}

static inline __m256i iq4_block(const BIQ4 *x, const int8_t *q8, const __m128i values) {
    const __m128i m4 = _mm_set1_epi8(0xf);
    const uint8_t *qs = x->qs;
    uint16_t sh = x->scales_h;
    __m256i s1 = _mm256_setzero_si256(), s2 = _mm256_setzero_si256();
    for (int ib = 0; ib < 8; ib += 2) {
        const __m128i b1 = _mm_loadu_si128((const __m128i *)qs);
        const __m128i b2 = _mm_loadu_si128((const __m128i *)(qs + 16));
        qs += 32;
        const __m256i y1 = _mm256_loadu_si256((const __m256i *)q8);
        const __m256i y2 = _mm256_loadu_si256((const __m256i *)(q8 + 32));
        q8 += 64;
        const __m256i w1 = _mm256_set_m128i(_mm_shuffle_epi8(values, _mm_and_si128(_mm_srli_epi16(b1, 4), m4)),
                                            _mm_shuffle_epi8(values, _mm_and_si128(b1, m4)));
        const __m256i w2 = _mm256_set_m128i(_mm_shuffle_epi8(values, _mm_and_si128(_mm_srli_epi16(b2, 4), m4)),
                                            _mm_shuffle_epi8(values, _mm_and_si128(b2, m4)));
        const __m256i p1 = mul_add_epi8(w1, y1), p2 = mul_add_epi8(w2, y2);
        const int ls1 = ((x->scales_l[ib / 2] & 0xf) | ((sh << 4) & 0x30)) - 32;
        const int ls2 = ((x->scales_l[ib / 2] >> 4) | ((sh << 2) & 0x30)) - 32;
        sh >>= 4;
        s1 = _mm256_add_epi32(s1, _mm256_madd_epi16(p1, _mm256_set1_epi16((short)ls1)));
        s2 = _mm256_add_epi32(s2, _mm256_madd_epi16(p2, _mm256_set1_epi16((short)ls2)));
    }
    return _mm256_add_epi32(s1, s2);
}

static float dot_iq4_xs(const void *vx, const BlockQ8K *y, int n) {
    const BIQ4 *x = (const BIQ4 *)vx;
    const __m128i values = _mm_loadu_si128((const __m128i *)kvalues_iq4nl);
    __m256 acc = _mm256_setzero_ps();
    for (int i = 0; i < n / QK_K; i++) {
        __m256i s = iq4_block(&x[i], y[i].qs, values);
        acc = _mm256_fmadd_ps(_mm256_set1_ps(f16(x[i].d) * y[i].d), _mm256_cvtepi32_ps(s), acc);
    }
    return hsum8(acc);
}

static float dot_q6_k(const void *vx, const BlockQ8K *y, int n) {
    const BQ6K *x = (const BQ6K *)vx;
    const __m256i m4 = _mm256_set1_epi8(0xF), m2 = _mm256_set1_epi8(3), m32s = _mm256_set1_epi8(32);
    __m256 acc = _mm256_setzero_ps();
    for (int i = 0; i < n / QK_K; i++) {
        const uint8_t *q4 = x[i].ql, *qh = x[i].qh;
        const int8_t *q8 = y[i].qs, *sc = x[i].scales;
        __m256i sumi = _mm256_setzero_si256();
        for (int j = 0; j < 2; j++) {
            const __m256i hb = _mm256_loadu_si256((const __m256i *)qh);
            qh += 32;
            const __m256i h0 = _mm256_slli_epi16(_mm256_and_si256(hb, m2), 4);
            const __m256i h1 = _mm256_slli_epi16(_mm256_and_si256(_mm256_srli_epi16(hb, 2), m2), 4);
            const __m256i h2 = _mm256_slli_epi16(_mm256_and_si256(_mm256_srli_epi16(hb, 4), m2), 4);
            const __m256i h3 = _mm256_slli_epi16(_mm256_and_si256(_mm256_srli_epi16(hb, 6), m2), 4);
            const __m256i b1 = _mm256_loadu_si256((const __m256i *)q4);
            const __m256i b2 = _mm256_loadu_si256((const __m256i *)(q4 + 32));
            q4 += 64;
            const __m256i w[4] = {_mm256_or_si256(_mm256_and_si256(b1, m4), h0),
                                  _mm256_or_si256(_mm256_and_si256(b2, m4), h1),
                                  _mm256_or_si256(_mm256_and_si256(_mm256_srli_epi16(b1, 4), m4), h2),
                                  _mm256_or_si256(_mm256_and_si256(_mm256_srli_epi16(b2, 4), m4), h3)};
            for (int k = 0; k < 4; k++) {
                const __m256i a = _mm256_loadu_si256((const __m256i *)(q8 + 32 * k));
                __m256i p = _mm256_sub_epi16(_mm256_maddubs_epi16(w[k], a), _mm256_maddubs_epi16(m32s, a));
                const __m256i scv = _mm256_set_m128i(_mm_set1_epi16(sc[2 * k + 1]), _mm_set1_epi16(sc[2 * k]));
                sumi = _mm256_add_epi32(sumi, _mm256_madd_epi16(scv, p));
            }
            q8 += 128;
            sc += 8;
        }
        acc = _mm256_fmadd_ps(_mm256_set1_ps(f16(x[i].d) * y[i].d), _mm256_cvtepi32_ps(sumi), acc);
    }
    return hsum8(acc);
}

static float dot_q5_k(const void *vx, const BlockQ8K *y, int n) {
    const BQ5K *x = (const BQ5K *)vx;
    const __m256i m4 = _mm256_set1_epi8(0xF), m1 = _mm256_set1_epi8(1);
    __m256 acc = _mm256_setzero_ps();
    float summs = 0;
    for (int i = 0; i < n / QK_K; i++) {
        uint8_t sc[8], mn[8];
        for (int s = 0; s < 8; s++) scale_min_k4(s, x[i].scales, &sc[s], &mn[s]);
        int msum = 0;
        for (int s = 0; s < 8; s++) msum += mn[s] * (y[i].bsums[2 * s] + y[i].bsums[2 * s + 1]);
        summs -= f16(x[i].dmin) * y[i].d * msum;
        const uint8_t *q5 = x[i].qs;
        const int8_t *q8 = y[i].qs;
        const __m256i hb = _mm256_loadu_si256((const __m256i *)x[i].qh);
        __m256i sumi = _mm256_setzero_si256();
        for (int j = 0; j < 4; j++) {
            const __m256i b = _mm256_loadu_si256((const __m256i *)q5);
            q5 += 32;
            const __m256i w0 = _mm256_add_epi8(_mm256_and_si256(b, m4),
                                               _mm256_slli_epi16(_mm256_and_si256(_mm256_srli_epi16(hb, 2 * j), m1), 4));
            const __m256i w1 = _mm256_add_epi8(_mm256_and_si256(_mm256_srli_epi16(b, 4), m4),
                                               _mm256_slli_epi16(_mm256_and_si256(_mm256_srli_epi16(hb, 2 * j + 1), m1), 4));
            const __m256i a0 = _mm256_loadu_si256((const __m256i *)q8);
            const __m256i a1 = _mm256_loadu_si256((const __m256i *)(q8 + 32));
            q8 += 64;
            sumi = _mm256_add_epi32(sumi, _mm256_madd_epi16(_mm256_set1_epi16(sc[2 * j]), _mm256_maddubs_epi16(w0, a0)));
            sumi = _mm256_add_epi32(sumi, _mm256_madd_epi16(_mm256_set1_epi16(sc[2 * j + 1]), _mm256_maddubs_epi16(w1, a1)));
        }
        acc = _mm256_fmadd_ps(_mm256_set1_ps(f16(x[i].d) * y[i].d), _mm256_cvtepi32_ps(sumi), acc);
    }
    return hsum8(acc) + summs;
}

static float dot_q8_0(const void *vx, const BlockQ8K *y, int n) {
    const BQ8_0 *x = (const BQ8_0 *)vx;
    __m256 acc = _mm256_setzero_ps();
    for (int i = 0; i < n / 32; i++) {
        const BlockQ8K *yb = &y[i / 8];
        const __m256i w = _mm256_loadu_si256((const __m256i *)x[i].qs);
        const __m256i a = _mm256_loadu_si256((const __m256i *)(yb->qs + 32 * (i % 8)));
        const __m256i p = _mm256_madd_epi16(mul_add_epi8(w, a), _mm256_set1_epi16(1));
        acc = _mm256_fmadd_ps(_mm256_set1_ps(f16(x[i].d) * yb->d), _mm256_cvtepi32_ps(p), acc);
    }
    return hsum8(acc);
}

static inline __m256i q4l_block(const uint8_t *x, const int8_t *q8, const __m128i values) {
    const __m128i m4 = _mm_set1_epi8(0xf);
    const uint8_t *sc = x + 2, *qs = x + 10;
    __m256i s1 = _mm256_setzero_si256(), s2 = _mm256_setzero_si256();
    for (int ib = 0; ib < 8; ib += 2) {
        const __m128i b1 = _mm_loadu_si128((const __m128i *)qs);
        const __m128i b2 = _mm_loadu_si128((const __m128i *)(qs + 16));
        qs += 32;
        const __m256i y1 = _mm256_loadu_si256((const __m256i *)q8);
        const __m256i y2 = _mm256_loadu_si256((const __m256i *)(q8 + 32));
        q8 += 64;
        const __m256i w1 = _mm256_set_m128i(_mm_shuffle_epi8(values, _mm_and_si128(_mm_srli_epi16(b1, 4), m4)),
                                            _mm_shuffle_epi8(values, _mm_and_si128(b1, m4)));
        const __m256i w2 = _mm256_set_m128i(_mm_shuffle_epi8(values, _mm_and_si128(_mm_srli_epi16(b2, 4), m4)),
                                            _mm_shuffle_epi8(values, _mm_and_si128(b2, m4)));
        s1 = _mm256_add_epi32(s1, _mm256_madd_epi16(mul_add_epi8(w1, y1), _mm256_set1_epi16(sc[ib])));
        s2 = _mm256_add_epi32(s2, _mm256_madd_epi16(mul_add_epi8(w2, y2), _mm256_set1_epi16(sc[ib + 1])));
    }
    return _mm256_add_epi32(s1, s2);
}

static float dot_q4l(const void *vx, const BlockQ8K *y, int n) {
    const uint8_t *x = (const uint8_t *)vx;
    const __m128i values = _mm_loadu_si128((const __m128i *)q4l_values);
    __m256 acc = _mm256_setzero_ps();
    for (int i = 0; i < n / QK_K; i++, x += Q4L_BLOCK_BYTES) {
        uint16_t dh;
        memcpy(&dh, x, 2);
        __m256i s = q4l_block(x, y[i].qs, values);
        acc = _mm256_fmadd_ps(_mm256_set1_ps(f16(dh) * y[i].d), _mm256_cvtepi32_ps(s), acc);
    }
    return 0.25f * hsum8(acc);
}

static void dot2_q4l(const void *vx0, const void *vx1, const BlockQ8K *y, int n, float *out) {
    const uint8_t *x0 = (const uint8_t *)vx0, *x1 = (const uint8_t *)vx1;
    const __m128i values = _mm_loadu_si128((const __m128i *)q4l_values);
    __m256 acc0 = _mm256_setzero_ps(), acc1 = _mm256_setzero_ps();
    for (int i = 0; i < n / QK_K; i++, x0 += Q4L_BLOCK_BYTES, x1 += Q4L_BLOCK_BYTES) {
        uint16_t d0, d1;
        memcpy(&d0, x0, 2);
        memcpy(&d1, x1, 2);
        __m256i s0 = q4l_block(x0, y[i].qs, values);
        __m256i s1 = q4l_block(x1, y[i].qs, values);
        acc0 = _mm256_fmadd_ps(_mm256_set1_ps(f16(d0) * y[i].d), _mm256_cvtepi32_ps(s0), acc0);
        acc1 = _mm256_fmadd_ps(_mm256_set1_ps(f16(d1) * y[i].d), _mm256_cvtepi32_ps(s1), acc1);
    }
    out[0] = 0.25f * hsum8(acc0);
    out[1] = 0.25f * hsum8(acc1);
}

float vec_dot(uint32_t type, const void *row, const BlockQ8K *y, int n) {
    switch (type) {
    case GT_Q4L: return dot_q4l(row, y, n);
    case GT_IQ3_XXS: return dot_iq3_xxs(row, y, n);
    case GT_IQ4_XS: return dot_iq4_xs(row, y, n);
    case GT_Q6_K: return dot_q6_k(row, y, n);
    case GT_Q5_K: return dot_q5_k(row, y, n);
    case GT_Q8_0: return dot_q8_0(row, y, n);
    }
    return vec_dot_ref(type, row, y, n);
}

void vec_dot2(uint32_t type, const void *r0, const void *r1, const BlockQ8K *y, int n, float *out) {
    if (type == GT_IQ3_XXS) { dot2_iq3_xxs(r0, r1, y, n, out); return; }
    if (type == GT_Q4L) { dot2_q4l(r0, r1, y, n, out); return; }
    out[0] = vec_dot(type, r0, y, n);
    out[1] = vec_dot(type, r1, y, n);
}

// ---------------------------------------------------------------------------
// GPU plane repacking
// ---------------------------------------------------------------------------
static size_t al256(size_t x) { return (x + 255) & ~(size_t)255; }

PlaneLayout gpu_plane_layout(uint32_t type, int64_t rows, int64_t cols) {
    size_t n = (size_t)rows * cols, sz[4] = {0, 0, 0, 0};
    switch (type) {
    case GT_F32: sz[0] = n * 4; break;
    case GT_Q8_0: sz[0] = n; sz[1] = n / 32 * 2; break;
    case GT_IQ3_XXS: sz[0] = n / 4; sz[1] = n / 32 * 4; sz[2] = n / 256 * 2; break;
    case GT_IQ4_XS: sz[0] = n / 2; sz[1] = n / 32; sz[2] = n / 256 * 2; break;
    case GT_Q6_K: sz[0] = n / 2; sz[1] = n / 4; sz[2] = n / 16; sz[3] = n / 256 * 2; break;
    case GT_Q5_K: sz[0] = n / 2; sz[1] = n / 8; sz[2] = n / 32 * 2; sz[3] = n / 256 * 4; break;
    default: fprintf(stderr, "gpu_plane_layout: type %u unsupported\n", type); exit(1);
    }
    PlaneLayout L;
    size_t o = 0;
    for (int i = 0; i < 4; i++) { L.off[i] = o; o += al256(sz[i]); }
    L.bytes = o;
    return L;
}

// group g (0..7) of a 32-weight unit, element b (0..3) -> weight index in unit
static inline int gw(int g, int b) { return g < 4 ? 4 * g + b : 16 + 4 * (g - 4) + b; }

void gpu_repack(uint32_t type, const uint8_t *src, int64_t rows, int64_t cols, uint8_t *dst) {
    PlaneLayout L = gpu_plane_layout(type, rows, cols);
    uint8_t *P0 = dst + L.off[0], *P1 = dst + L.off[1], *P2 = dst + L.off[2], *P3 = dst + L.off[3];
    const size_t n = (size_t)rows * cols;
    switch (type) {
    case GT_F32: memcpy(P0, src, n * 4); return;
    case GT_Q8_0: {
        const BQ8_0 *b = (const BQ8_0 *)src;
        for (size_t u = 0; u < n / 32; u++) {
            memcpy(P0 + 32 * u, b[u].qs, 32);
            memcpy(P1 + 2 * u, &b[u].d, 2);
        }
        return;
    }
    case GT_IQ3_XXS: {
        const BIQ3 *b = (const BIQ3 *)src;
        for (size_t s = 0; s < n / 256; s++) {
            memcpy(P2 + 2 * s, &b[s].d, 2);
            for (int u = 0; u < 8; u++) {
                memcpy(P0 + 8 * (8 * s + u), b[s].qs + 8 * u, 8);
                memcpy(P1 + 4 * (8 * s + u), b[s].qs + 64 + 4 * u, 4);
            }
        }
        return;
    }
    case GT_IQ4_XS: {
        const BIQ4 *b = (const BIQ4 *)src;
        int8_t q[256];
        int ls[8];
        for (size_t s = 0; s < n / 256; s++) {
            iq4_ints(&b[s], q, ls);
            memcpy(P2 + 2 * s, &b[s].d, 2);
            memcpy(P0 + 128 * s, b[s].qs, 128);
            for (int u = 0; u < 8; u++) P1[8 * s + u] = (uint8_t)(int8_t)ls[u];
        }
        return;
    }
    case GT_Q6_K: {
        const BQ6K *b = (const BQ6K *)src;
        uint8_t q[256];
        for (size_t s = 0; s < n / 256; s++) {
            q6k_ints(&b[s], q);
            memcpy(P3 + 2 * s, &b[s].d, 2);
            memcpy(P2 + 16 * s, b[s].scales, 16);
            for (int u = 0; u < 8; u++) {
                const uint8_t *qu = q + 32 * u;
                uint8_t *ql = P0 + 16 * (8 * s + u), *qh = P1 + 8 * (8 * s + u);
                for (int j = 0; j < 16; j++) ql[j] = (qu[j] & 15) | ((qu[16 + j] & 15) << 4);
                memset(qh, 0, 8);
                for (int g = 0; g < 8; g++)
                    for (int e = 0; e < 4; e++) qh[(g / 4) * 4 + e] |= ((qu[gw(g, e)] >> 4) & 3) << (2 * (g % 4));
            }
        }
        return;
    }
    case GT_Q5_K: {
        const BQ5K *b = (const BQ5K *)src;
        uint8_t q[256], sc[8], mn[8];
        for (size_t s = 0; s < n / 256; s++) {
            q5k_ints(&b[s], q, sc, mn);
            memcpy(P3 + 4 * s, &b[s].d, 2);
            memcpy(P3 + 4 * s + 2, &b[s].dmin, 2);
            for (int u = 0; u < 8; u++) {
                const uint8_t *qu = q + 32 * u;
                uint8_t *ql = P0 + 16 * (8 * s + u), *qh = P1 + 4 * (8 * s + u);
                for (int j = 0; j < 16; j++) ql[j] = (qu[j] & 15) | ((qu[16 + j] & 15) << 4);
                memset(qh, 0, 4);
                for (int g = 0; g < 8; g++)
                    for (int e = 0; e < 4; e++) qh[e] |= ((qu[gw(g, e)] >> 4) & 1) << g;
                P2[2 * (8 * s + u)] = sc[u];
                P2[2 * (8 * s + u) + 1] = mn[u];
            }
        }
        return;
    }
    }
    fprintf(stderr, "gpu_repack: type %u unsupported\n", type);
    exit(1);
}

// ---------------------------------------------------------------------------
// plane-layout kernels
// ---------------------------------------------------------------------------
void plane_dequant_row(const PlaneMat &m, int row, float *y) {
    const int nu = m.cols / 32, nsb = m.cols / 256;
    const size_t U0 = (size_t)row * nu, S0 = (size_t)row * nsb;
    switch (m.type) {
    case GT_IQ3_XXS:
        for (int u = 0; u < nu; u++) {
            const uint8_t *idx = m.p[0] + 8 * (U0 + u);
            uint32_t aux;
            memcpy(&aux, m.p[1] + 4 * (U0 + u), 4);
            uint16_t dh;
            memcpy(&dh, m.p[2] + 2 * (S0 + u / 8), 2);
            float db = f16(dh) * (2 * (aux >> 28) + 1) * 0.25f;
            for (int l = 0; l < 4; l++) {
                uint8_t sg = ksigns_iq2xs[(aux >> 7 * l) & 127];
                const uint8_t *g1 = (const uint8_t *)(iq3xxs_grid + idx[2 * l]), *g2 = (const uint8_t *)(iq3xxs_grid + idx[2 * l + 1]);
                for (int j = 0; j < 4; j++) {
                    y[32 * u + 8 * l + j] = db * g1[j] * (sg & kmask_iq2xs[j] ? -1.f : 1.f);
                    y[32 * u + 8 * l + 4 + j] = db * g2[j] * (sg & kmask_iq2xs[j + 4] ? -1.f : 1.f);
                }
            }
        }
        return;
    case GT_IQ4_XS:
        for (int u = 0; u < nu; u++) {
            const uint8_t *q = m.p[0] + 16 * (U0 + u);
            int sc = (int8_t)m.p[1][U0 + u];
            uint16_t dh;
            memcpy(&dh, m.p[2] + 2 * (S0 + u / 8), 2);
            float dl = f16(dh) * sc;
            for (int j = 0; j < 16; j++) {
                y[32 * u + j] = dl * kvalues_iq4nl[q[j] & 15];
                y[32 * u + 16 + j] = dl * kvalues_iq4nl[q[j] >> 4];
            }
        }
        return;
    case GT_Q6_K:
        for (int u = 0; u < nu; u++) {
            const uint8_t *ql = m.p[0] + 16 * (U0 + u), *qh = m.p[1] + 8 * (U0 + u);
            const int8_t *sc = (const int8_t *)m.p[2] + 2 * (U0 + u);
            uint16_t dh;
            memcpy(&dh, m.p[3] + 2 * (S0 + u / 8), 2);
            float d = f16(dh);
            for (int g = 0; g < 8; g++)
                for (int e = 0; e < 4; e++) {
                    int w = g < 4 ? 4 * g + e : 16 + 4 * (g - 4) + e;
                    int lo = w < 16 ? (ql[w] & 15) : (ql[w - 16] >> 4);
                    int hi = (qh[(g / 4) * 4 + e] >> (2 * (g % 4))) & 3;
                    y[32 * u + w] = d * sc[w / 16] * ((lo | (hi << 4)) - 32);
                }
        }
        return;
    case GT_Q5_K:
        for (int u = 0; u < nu; u++) {
            const uint8_t *ql = m.p[0] + 16 * (U0 + u), *qh = m.p[1] + 4 * (U0 + u);
            const uint8_t *scm = m.p[2] + 2 * (U0 + u);
            uint16_t dh[2];
            memcpy(dh, m.p[3] + 4 * (S0 + u / 8), 4);
            float d = f16(dh[0]), dm = f16(dh[1]);
            for (int g = 0; g < 8; g++)
                for (int e = 0; e < 4; e++) {
                    int w = g < 4 ? 4 * g + e : 16 + 4 * (g - 4) + e;
                    int lo = w < 16 ? (ql[w] & 15) : (ql[w - 16] >> 4);
                    int hb = (qh[e] >> g) & 1;
                    y[32 * u + w] = d * scm[0] * (lo | (hb << 4)) - dm * scm[1];
                }
        }
        return;
    case GT_Q8_0:
        for (int u = 0; u < nu; u++) {
            uint16_t dh;
            memcpy(&dh, m.p[1] + 2 * (U0 + u), 2);
            for (int j = 0; j < 32; j++) y[32 * u + j] = f16(dh) * (int8_t)m.p[0][32 * (U0 + u) + j];
        }
        return;
    }
    fprintf(stderr, "plane_dequant_row: type %u\n", m.type);
    exit(1);
}

float plane_dot_ref(const PlaneMat &m, int row, const BlockQ8K *y) {
    float w[4096];
    plane_dequant_row(m, row, w);
    double s = 0;
    for (int i = 0; i < m.cols; i++) s += (double)w[i] * y[i / 256].d * y[i / 256].qs[i % 256];
    return (float)s;
}

// IQ3 super-block from planes
static inline __m256i iq3p_sb(const uint8_t *q3, const uint8_t *gas, const int8_t *q8) {
    __m256i s = _mm256_setzero_si256();
    for (int ib = 0; ib < 8; ib += 2) {
        s = _mm256_add_epi32(s, iq3_unit_pair(q3, gas, q8));
        q3 += 16; gas += 8; q8 += 64;
    }
    return s;
}

static void plane_dot_iq3(const PlaneMat &m, int row, int nr, const BlockQ8K *y, float *out) {
    const int nsb = m.cols / 256;
    for (int r = 0; r < nr; r++) {
        const size_t S0 = (size_t)(row + r) * nsb;
        const uint8_t *idx = m.p[0] + 64 * S0, *sg = m.p[1] + 32 * S0;
        const uint16_t *dp = (const uint16_t *)m.p[2] + S0;
        __m256 acc = _mm256_setzero_ps();
        for (int i = 0; i < nsb; i++) {
            __m256i s = iq3p_sb(idx + 64 * i, sg + 32 * i, y[i].qs);
            acc = _mm256_fmadd_ps(_mm256_set1_ps(f16(dp[i]) * y[i].d), _mm256_cvtepi32_ps(s), acc);
        }
        out[r] = 0.25f * hsum8(acc);
    }
}

static void plane_dot_iq4(const PlaneMat &m, int row, int nr, const BlockQ8K *y, float *out) {
    const int nsb = m.cols / 256;
    const __m128i values = _mm_loadu_si128((const __m128i *)kvalues_iq4nl);
    const __m128i m4 = _mm_set1_epi8(0xf);
    for (int r = 0; r < nr; r++) {
        const size_t S0 = (size_t)(row + r) * nsb;
        const uint8_t *qs = m.p[0] + 128 * S0;
        const int8_t *sc = (const int8_t *)m.p[1] + 8 * S0;
        const uint16_t *dp = (const uint16_t *)m.p[2] + S0;
        __m256 acc = _mm256_setzero_ps();
        for (int i = 0; i < nsb; i++) {
            const int8_t *q8 = y[i].qs;
            __m256i s1 = _mm256_setzero_si256(), s2 = _mm256_setzero_si256();
            for (int ib = 0; ib < 8; ib += 2) {
                const __m128i b1 = _mm_loadu_si128((const __m128i *)qs);
                const __m128i b2 = _mm_loadu_si128((const __m128i *)(qs + 16));
                qs += 32;
                const __m256i y1 = _mm256_loadu_si256((const __m256i *)q8);
                const __m256i y2 = _mm256_loadu_si256((const __m256i *)(q8 + 32));
                q8 += 64;
                const __m256i w1 = _mm256_set_m128i(_mm_shuffle_epi8(values, _mm_and_si128(_mm_srli_epi16(b1, 4), m4)),
                                                    _mm_shuffle_epi8(values, _mm_and_si128(b1, m4)));
                const __m256i w2 = _mm256_set_m128i(_mm_shuffle_epi8(values, _mm_and_si128(_mm_srli_epi16(b2, 4), m4)),
                                                    _mm_shuffle_epi8(values, _mm_and_si128(b2, m4)));
                s1 = _mm256_add_epi32(s1, _mm256_madd_epi16(mul_add_epi8(w1, y1), _mm256_set1_epi16(sc[8 * i + ib])));
                s2 = _mm256_add_epi32(s2, _mm256_madd_epi16(mul_add_epi8(w2, y2), _mm256_set1_epi16(sc[8 * i + ib + 1])));
            }
            acc = _mm256_fmadd_ps(_mm256_set1_ps(f16(dp[i]) * y[i].d), _mm256_cvtepi32_ps(_mm256_add_epi32(s1, s2)), acc);
        }
        out[r] = hsum8(acc);
    }
}

// high bits of a unit (32 weights) for the Q6_K / Q5_K planes: returns the 32
// high-part values (already shifted left by 4) in natural weight order
static inline __m256i q6p_high(const uint8_t *qh) {
    uint32_t h0, h1;
    memcpy(&h0, qh, 4);
    memcpy(&h1, qh + 4, 4);
    const __m256i v = _mm256_set_epi32(h1, h1, h1, h1, h0, h0, h0, h0);
    const __m256i sh = _mm256_set_epi32(6, 4, 2, 0, 6, 4, 2, 0);
    const __m256i x = _mm256_and_si256(_mm256_srlv_epi32(v, sh), _mm256_set1_epi8(3));
    return _mm256_slli_epi16(x, 4); // values < 64 per byte, no cross-byte carry
}
static inline __m256i q5p_high(const uint8_t *qh) {
    uint32_t h;
    memcpy(&h, qh, 4);
    const __m256i v = _mm256_set1_epi32(h);
    const __m256i sh = _mm256_set_epi32(7, 6, 5, 4, 3, 2, 1, 0);
    const __m256i x = _mm256_and_si256(_mm256_srlv_epi32(v, sh), _mm256_set1_epi8(1));
    return _mm256_slli_epi16(x, 4);
}
static inline __m256i nib_unit(const uint8_t *ql) {
    const __m128i b = _mm_loadu_si128((const __m128i *)ql);
    const __m128i m4 = _mm_set1_epi8(0xf);
    return _mm256_set_m128i(_mm_and_si128(_mm_srli_epi16(b, 4), m4), _mm_and_si128(b, m4));
}

static void plane_dot_q6k(const PlaneMat &m, int row, int nr, const BlockQ8K *y, float *out) {
    const int nu = m.cols / 32, nsb = m.cols / 256;
    const __m256i m32 = _mm256_set1_epi8(32);
    for (int r = 0; r < nr; r++) {
        const size_t U0 = (size_t)(row + r) * nu, S0 = (size_t)(row + r) * nsb;
        __m256 acc = _mm256_setzero_ps();
        for (int i = 0; i < nsb; i++) {
            __m256i sumi = _mm256_setzero_si256();
            for (int u = 0; u < 8; u++) {
                const size_t U = U0 + 8 * i + u;
                const __m256i w = _mm256_or_si256(nib_unit(m.p[0] + 16 * U), q6p_high(m.p[1] + 8 * U));
                const __m256i a = _mm256_loadu_si256((const __m256i *)(y[i].qs + 32 * u));
                const __m256i p = _mm256_sub_epi16(_mm256_maddubs_epi16(w, a), _mm256_maddubs_epi16(m32, a));
                const int8_t *sc = (const int8_t *)m.p[2] + 2 * U;
                const __m256i scv = _mm256_set_m128i(_mm_set1_epi16(sc[1]), _mm_set1_epi16(sc[0]));
                sumi = _mm256_add_epi32(sumi, _mm256_madd_epi16(scv, p));
            }
            uint16_t dh;
            memcpy(&dh, m.p[3] + 2 * (S0 + i), 2);
            acc = _mm256_fmadd_ps(_mm256_set1_ps(f16(dh) * y[i].d), _mm256_cvtepi32_ps(sumi), acc);
        }
        out[r] = hsum8(acc);
    }
}

static void plane_dot_q5k(const PlaneMat &m, int row, int nr, const BlockQ8K *y, float *out) {
    const int nu = m.cols / 32, nsb = m.cols / 256;
    for (int r = 0; r < nr; r++) {
        const size_t U0 = (size_t)(row + r) * nu, S0 = (size_t)(row + r) * nsb;
        __m256 acc = _mm256_setzero_ps();
        float summ = 0;
        for (int i = 0; i < nsb; i++) {
            __m256i sumi = _mm256_setzero_si256();
            int msum = 0;
            for (int u = 0; u < 8; u++) {
                const size_t U = U0 + 8 * i + u;
                const __m256i w = _mm256_or_si256(nib_unit(m.p[0] + 16 * U), q5p_high(m.p[1] + 4 * U));
                const __m256i a = _mm256_loadu_si256((const __m256i *)(y[i].qs + 32 * u));
                const uint8_t *scm = m.p[2] + 2 * U;
                sumi = _mm256_add_epi32(sumi, _mm256_madd_epi16(_mm256_set1_epi16(scm[0]), _mm256_maddubs_epi16(w, a)));
                msum += scm[1] * (y[i].bsums[2 * u] + y[i].bsums[2 * u + 1]);
            }
            uint16_t dh[2];
            memcpy(dh, m.p[3] + 4 * (S0 + i), 4);
            acc = _mm256_fmadd_ps(_mm256_set1_ps(f16(dh[0]) * y[i].d), _mm256_cvtepi32_ps(sumi), acc);
            summ -= f16(dh[1]) * y[i].d * msum;
        }
        out[r] = hsum8(acc) + summ;
    }
}

void plane_dot2(const PlaneMat &m, int row, const BlockQ8K *y, float *out) {
    switch (m.type) {
    case GT_IQ3_XXS: plane_dot_iq3(m, row, 2, y, out); return;
    case GT_IQ4_XS: plane_dot_iq4(m, row, 2, y, out); return;
    case GT_Q6_K: plane_dot_q6k(m, row, 2, y, out); return;
    case GT_Q5_K: plane_dot_q5k(m, row, 2, y, out); return;
    }
    out[0] = plane_dot_ref(m, row, y);
    out[1] = plane_dot_ref(m, row + 1, y);
}
float plane_dot(const PlaneMat &m, int row, const BlockQ8K *y) {
    float o[2];
    switch (m.type) {
    case GT_IQ3_XXS: plane_dot_iq3(m, row, 1, y, o); return o[0];
    case GT_IQ4_XS: plane_dot_iq4(m, row, 1, y, o); return o[0];
    case GT_Q6_K: plane_dot_q6k(m, row, 1, y, o); return o[0];
    case GT_Q5_K: plane_dot_q5k(m, row, 1, y, o); return o[0];
    }
    return plane_dot_ref(m, row, y);
}

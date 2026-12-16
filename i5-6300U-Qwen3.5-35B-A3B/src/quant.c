#include "quant.h"

static const char *TYPE_NAMES[IK_TYPE_COUNT] = {"f32", "f16", "q8", "q4", "q3", "q2", "bf16"};

const char *ik_type_name(int type) {
    return (type >= 0 && type < IK_TYPE_COUNT) ? TYPE_NAMES[type] : "?";
}

int ik_type_from_name(const char *name) {
    for (int i = 0; i < IK_TYPE_COUNT; i++)
        if (strcmp(name, TYPE_NAMES[i]) == 0) return i;
    return -1;
}

int ik_type_is_quant(int type) { return type == IK_Q8 || type == IK_Q4 || type == IK_Q3 || type == IK_Q2; }

size_t ik_row_size(int type, int64_t n) {
    switch (type) {
    case IK_F32: return (size_t)n * 4;
    case IK_F16:
    case IK_BF16: return (size_t)n * 2;
    case IK_Q8: return (size_t)(n / QK) * sizeof(blk_q8);
    case IK_Q4: return IK_ROW_HDR + (size_t)(n / QK) * sizeof(blk_q4);
    case IK_Q3: return IK_ROW_HDR + (size_t)(n / QK) * sizeof(blk_q3);
    case IK_Q2: return IK_ROW_HDR + (size_t)(n / QK) * sizeof(blk_q2);
    }
    IK_DIE("bad type %d", type);
}

// ============================================================================
// Weight quantisation
// ============================================================================

static inline int nearest_int(float f) { return (int)lrintf(f); }

// Fit x ~= scale * L - mn  (L in [0, nmax], mn >= 0) minimising weighted squared
// error. Returns scale, writes mn.
static float fit_asym(int n, int nmax, const float *x, const float *w, float *mn_out, int ntry) {
    float mn = x[0], mx = x[0];
    float sum_w = 0, sum_x = 0;
    for (int i = 0; i < n; i++) {
        if (x[i] < mn) mn = x[i];
        if (x[i] > mx) mx = x[i];
        sum_w += w[i];
        sum_x += w[i] * x[i];
    }
    if (mn > 0) mn = 0;
    if (mx <= mn) {
        *mn_out = -mn;
        return 0.f;
    }
    float scale = (mx - mn) / nmax;
    float best_err = 0;
    for (int i = 0; i < n; i++) {
        int l = nearest_int((x[i] - mn) / scale);
        l = l < 0 ? 0 : (l > nmax ? nmax : l);
        float diff = scale * l + mn - x[i];
        best_err += w[i] * diff * diff;
    }
    uint8_t Laux[64];
    for (int is = 0; is <= ntry; is++) {
        float isc = (nmax - 1.0f + 2.0f * is / (float)ntry) / (mx - mn);
        float sum_l = 0, sum_l2 = 0, sum_xl = 0;
        for (int i = 0; i < n; i++) {
            int l = nearest_int(isc * (x[i] - mn));
            l = l < 0 ? 0 : (l > nmax ? nmax : l);
            Laux[i] = (uint8_t)l;
            sum_l += w[i] * l;
            sum_l2 += w[i] * l * l;
            sum_xl += w[i] * l * x[i];
        }
        float D = sum_w * sum_l2 - sum_l * sum_l;
        if (D <= 0) continue;
        float this_scale = (sum_w * sum_xl - sum_x * sum_l) / D;
        float this_min = (sum_l2 * sum_x - sum_l * sum_xl) / D;
        if (this_min > 0) {
            this_min = 0;
            this_scale = sum_l2 > 0 ? sum_xl / sum_l2 : 0;
        }
        if (this_scale <= 0) continue;
        float err = 0;
        for (int i = 0; i < n; i++) {
            float diff = this_scale * Laux[i] + this_min - x[i];
            err += w[i] * diff * diff;
        }
        if (err < best_err) {
            best_err = err;
            scale = this_scale;
            mn = this_min;
        }
    }
    *mn_out = -mn;
    return scale;
}

// Quantise a row into per-64-group levels L[n], 8-bit sc/mn and row d/dmin.
static void quant_row_asym(const float *x, int64_t n, int nmax, float *d_out, float *dmin_out, uint8_t *sc,
                           uint8_t *mn, uint8_t *L) {
    const int64_t ng = n / 64;
    float *scales = malloc(sizeof(float) * ng * 2), *mins = scales + ng;
    float w[QK];
    float max_scale = 0, max_min = 0;
    for (int64_t b = 0; b < n / QK; b++) {
        const float *xb = x + b * QK;
        float sumx2 = 0;
        for (int i = 0; i < QK; i++) sumx2 += xb[i] * xb[i];
        float sigma = sqrtf(sumx2 / QK);
        for (int i = 0; i < QK; i++) w[i] = sigma + fabsf(xb[i]);
        for (int g = 0; g < 4; g++) {
            int64_t gi = b * 4 + g;
            scales[gi] = fit_asym(64, nmax, xb + 64 * g, w + 64 * g, &mins[gi], 16);
            if (scales[gi] > max_scale) max_scale = scales[gi];
            if (mins[gi] > max_min) max_min = mins[gi];
        }
    }
    float d = max_scale / 255.0f, dmin = max_min / 255.0f;
    *d_out = d;
    *dmin_out = dmin;
    for (int64_t g = 0; g < ng; g++) {
        int ls = d > 0 ? nearest_int(scales[g] / d) : 0;
        int lm = dmin > 0 ? nearest_int(mins[g] / dmin) : 0;
        ls = IK_MAX(0, IK_MIN(255, ls));
        lm = IK_MAX(0, IK_MIN(255, lm));
        // a group whose scale rounds to 0 can only represent -min: keep >= 1
        if (ls == 0 && scales[g] > 0) ls = 1;
        sc[g] = (uint8_t)ls;
        mn[g] = (uint8_t)lm;
        float s = d * ls, m = dmin * lm;
        for (int i = 0; i < 64; i++) {
            int l = s > 0 ? nearest_int((x[64 * g + i] + m) / s) : 0;
            L[64 * g + i] = (uint8_t)IK_MAX(0, IK_MIN(nmax, l));
        }
    }
    free(scales);
}

static void quantize_row_q4(const float *x, void *dst, int64_t n) {
    uint8_t *L = malloc(n), *sc = malloc(n / 64), *mn = malloc(n / 64);
    float *hdr = dst;
    quant_row_asym(x, n, 15, &hdr[0], &hdr[1], sc, mn, L);
    blk_q4 *y = (blk_q4 *)((uint8_t *)dst + IK_ROW_HDR);
    for (int64_t b = 0; b < n / QK; b++) {
        memcpy(y[b].sc, sc + 4 * b, 4);
        memcpy(y[b].mn, mn + 4 * b, 4);
        const uint8_t *Lb = L + b * QK;
        for (int c = 0; c < 4; c++)
            for (int i = 0; i < 32; i++) y[b].qs[32 * c + i] = (uint8_t)(Lb[64 * c + i] | (Lb[64 * c + 32 + i] << 4));
    }
    free(L); free(sc); free(mn);
}

// bit position of slice s (0..3) within a Q2/Q3 chunk byte
static const int Q2_SHIFT[4] = {0, 4, 2, 6};

static void quantize_row_q2(const float *x, void *dst, int64_t n) {
    uint8_t *L = malloc(n), *sc = malloc(n / 64), *mn = malloc(n / 64);
    float *hdr = dst;
    quant_row_asym(x, n, 3, &hdr[0], &hdr[1], sc, mn, L);
    blk_q2 *y = (blk_q2 *)((uint8_t *)dst + IK_ROW_HDR);
    for (int64_t b = 0; b < n / QK; b++) {
        memcpy(y[b].sc, sc + 4 * b, 4);
        memcpy(y[b].mn, mn + 4 * b, 4);
        memset(y[b].qs, 0, sizeof y[b].qs);
        const uint8_t *Lb = L + b * QK;
        for (int c = 0; c < 2; c++)
            for (int s = 0; s < 4; s++)
                for (int i = 0; i < 32; i++) y[b].qs[32 * c + i] |= (uint8_t)(Lb[128 * c + 32 * s + i] << Q2_SHIFT[s]);
    }
    free(L); free(sc); free(mn);
}

static void quantize_row_q3(const float *x, void *dst, int64_t n) {
    uint8_t *L = malloc(n), *sc = malloc(n / 64), *mn = malloc(n / 64);
    float *hdr = dst;
    quant_row_asym(x, n, 7, &hdr[0], &hdr[1], sc, mn, L);
    blk_q3 *y = (blk_q3 *)((uint8_t *)dst + IK_ROW_HDR);
    for (int64_t b = 0; b < n / QK; b++) {
        memcpy(y[b].sc, sc + 4 * b, 4);
        memcpy(y[b].mn, mn + 4 * b, 4);
        memset(y[b].ql, 0, sizeof y[b].ql);
        memset(y[b].qh, 0, sizeof y[b].qh);
        const uint8_t *Lb = L + b * QK;
        for (int c = 0; c < 2; c++)
            for (int s = 0; s < 4; s++)
                for (int i = 0; i < 32; i++) {
                    int l = Lb[128 * c + 32 * s + i];
                    y[b].ql[32 * c + i] |= (uint8_t)((l & 3) << Q2_SHIFT[s]);
                    y[b].qh[i] |= (uint8_t)(((l >> 2) & 1) << (4 * c + s));
                }
    }
    free(L); free(sc); free(mn);
}

static void quantize_row_q8(const float *x, blk_q8 *y, int64_t n) {
    for (int64_t b = 0; b < n / QK; b++) {
        for (int g = 0; g < 8; g++) {
            const float *xg = x + b * QK + 32 * g;
            float amax = 0;
            for (int i = 0; i < 32; i++) amax = fmaxf(amax, fabsf(xg[i]));
            float d = amax / 127.0f;
            uint16_t dh = ik_f32_to_f16(d);
            d = ik_f16_to_f32(dh);
            float id = d > 0 ? 1.0f / d : 0.0f;
            y[b].d[g] = dh;
            for (int i = 0; i < 32; i++) {
                int q = nearest_int(xg[i] * id);
                y[b].qs[32 * g + i] = (int8_t)IK_MAX(-127, IK_MIN(127, q));
            }
        }
    }
}

void ik_quantize_row(int type, const float *x, void *dst, int64_t n) {
    switch (type) {
    case IK_F32: memcpy(dst, x, n * 4); return;
    case IK_F16: {
        uint16_t *h = dst;
        for (int64_t i = 0; i < n; i++) h[i] = ik_f32_to_f16(x[i]);
        return;
    }
    case IK_Q8: quantize_row_q8(x, dst, n); return;
    case IK_Q4: quantize_row_q4(x, dst, n); return;
    case IK_Q3: quantize_row_q3(x, dst, n); return;
    case IK_Q2: quantize_row_q2(x, dst, n); return;
    }
    IK_DIE("quantize: unsupported type %s", ik_type_name(type));
}

void ik_dequantize_row(int type, const void *src, float *y, int64_t n) {
    switch (type) {
    case IK_F32: memcpy(y, src, n * 4); return;
    case IK_F16: {
        const uint16_t *h = src;
        for (int64_t i = 0; i < n; i++) y[i] = ik_f16_to_f32(h[i]);
        return;
    }
    case IK_BF16: {
        const uint16_t *h = src;
        for (int64_t i = 0; i < n; i++) y[i] = ik_bf16_to_f32(h[i]);
        return;
    }
    case IK_Q8: {
        const blk_q8 *x = src;
        for (int64_t b = 0; b < n / QK; b++)
            for (int i = 0; i < QK; i++) y[b * QK + i] = ik_f16_to_f32(x[b].d[i / 32]) * x[b].qs[i];
        return;
    }
    case IK_Q4: {
        const float *hdr = src;
        const float d = hdr[0], dm = hdr[1];
        const blk_q4 *x = (const blk_q4 *)((const uint8_t *)src + IK_ROW_HDR);
        for (int64_t b = 0; b < n / QK; b++)
            for (int c = 0; c < 4; c++) {
                const float s = d * x[b].sc[c], m = dm * x[b].mn[c];
                for (int i = 0; i < 32; i++) {
                    y[b * QK + 64 * c + i] = s * (x[b].qs[32 * c + i] & 15) - m;
                    y[b * QK + 64 * c + 32 + i] = s * (x[b].qs[32 * c + i] >> 4) - m;
                }
            }
        return;
    }
    case IK_Q2:
    case IK_Q3: {
        const float *hdr = src;
        const float d = hdr[0], dm = hdr[1];
        const size_t bs = type == IK_Q2 ? sizeof(blk_q2) : sizeof(blk_q3);
        const uint8_t *base = (const uint8_t *)src + IK_ROW_HDR;
        for (int64_t b = 0; b < n / QK; b++) {
            const uint8_t *blk = base + b * bs;
            const uint8_t *sc = blk, *mn = blk + 4, *ql = blk + 8, *qh = blk + 8 + 64;
            for (int c = 0; c < 2; c++)
                for (int s = 0; s < 4; s++) {
                    const int g = 2 * c + s / 2;
                    const float fs = d * sc[g], fm = dm * mn[g];
                    for (int i = 0; i < 32; i++) {
                        int l = (ql[32 * c + i] >> Q2_SHIFT[s]) & 3;
                        if (type == IK_Q3) l |= ((qh[i] >> (4 * c + s)) & 1) << 2;
                        y[b * QK + 128 * c + 32 * s + i] = fs * l - fm;
                    }
                }
        }
        return;
    }
    }
    IK_DIE("dequantize: unsupported type %s", ik_type_name(type));
}

// ============================================================================
// Activation quantisation
// ============================================================================

void ik_quantize_q8k(const float *x, blk_q8k *y, int64_t n) {
    const __m256 signbit = _mm256_set1_ps(-0.0f);
    const int64_t nb = n / QK;
    float amax_stack[64];
    float *amax = nb <= 64 ? amax_stack : malloc(sizeof(float) * nb);
    float M = 0;
    for (int64_t b = 0; b < nb; b++) {
        const float *xb = x + b * QK;
        __m256 vmax = _mm256_setzero_ps();
        for (int i = 0; i < QK; i += 8) vmax = _mm256_max_ps(vmax, _mm256_andnot_ps(signbit, _mm256_loadu_ps(xb + i)));
        amax[b] = ik_hmax_ps(vmax);
        if (amax[b] > M) M = amax[b];
    }
    const float D = M / (127.0f * 16.0f);
    for (int64_t b = 0; b < nb; b++) {
        const float *xb = x + b * QK;
        int k = D > 0 ? (int)ceilf(amax[b] / (127.0f * D) - 1e-4f) : 1;
        k = IK_MAX(1, IK_MIN(16, k));
        const float d = D * k;
        const float id = d > 0 ? 1.0f / d : 0.0f;
        y[b].d = d;
        y[b].D = D;
        y[b].k = (int16_t)k;
        const __m256 vid = _mm256_set1_ps(id);
        const __m256i lim = _mm256_set1_epi32(127), nlim = _mm256_set1_epi32(-127);
        for (int g = 0; g < 8; g++) {
            const float *xg = xb + 32 * g;
            __m256i i0 = _mm256_cvtps_epi32(_mm256_mul_ps(_mm256_loadu_ps(xg + 0), vid));
            __m256i i1 = _mm256_cvtps_epi32(_mm256_mul_ps(_mm256_loadu_ps(xg + 8), vid));
            __m256i i2 = _mm256_cvtps_epi32(_mm256_mul_ps(_mm256_loadu_ps(xg + 16), vid));
            __m256i i3 = _mm256_cvtps_epi32(_mm256_mul_ps(_mm256_loadu_ps(xg + 24), vid));
            i0 = _mm256_max_epi32(_mm256_min_epi32(i0, lim), nlim);
            i1 = _mm256_max_epi32(_mm256_min_epi32(i1, lim), nlim);
            i2 = _mm256_max_epi32(_mm256_min_epi32(i2, lim), nlim);
            i3 = _mm256_max_epi32(_mm256_min_epi32(i3, lim), nlim);
            __m256i p = _mm256_packs_epi16(_mm256_packs_epi32(i0, i1), _mm256_packs_epi32(i2, i3));
            p = _mm256_permutevar8x32_epi32(p, _mm256_setr_epi32(0, 4, 1, 5, 2, 6, 3, 7));
            _mm256_store_si256((__m256i *)(y[b].qs + 32 * g), p);
        }
        for (int g = 0; g < 4; g++) {
            int s = 0;
            for (int i = 0; i < 64; i++) s += y[b].qs[64 * g + i];
            y[b].x[g] = 0;
            y[b].x[4 + g] = (int16_t)s;
            y[b].bf[g] = d * s;
        }
    }
    if (amax != amax_stack) free(amax);
}

// ============================================================================
// Kernels
// ============================================================================

// shuffle masks broadcasting int16 lane g (of 8) to all lanes
static const uint8_t SHUF16[8][32] __attribute__((aligned(32))) = {
#define R(g) {2*g,2*g+1,2*g,2*g+1,2*g,2*g+1,2*g,2*g+1,2*g,2*g+1,2*g,2*g+1,2*g,2*g+1,2*g,2*g+1,\
              2*g,2*g+1,2*g,2*g+1,2*g,2*g+1,2*g,2*g+1,2*g,2*g+1,2*g,2*g+1,2*g,2*g+1,2*g,2*g+1}
    R(0), R(1), R(2), R(3), R(4), R(5), R(6), R(7)
#undef R
};
#define BCAST16(v, g) _mm256_shuffle_epi8((v), _mm256_load_si256((const __m256i *)SHUF16[g]))

// Unpack the 64-weight groups of one super-block into 2 x 32-byte operands per
// group, with a per-group multiplier (1 or 4) that the scale vector compensates.
// FMT: 4 = Q4, 2 = Q2, 3 = Q3.
#define Q2LIKE_SLICES(q, qh, c, FMT, e0, e1, e2, e3)                                                         \
    do {                                                                                                      \
        const __m256i _m03 = _mm256_set1_epi8(0x03), _m0c = _mm256_set1_epi8(0x0C);                            \
        const __m256i _q4 = _mm256_srli_epi16(q, 4);                                                          \
        e0 = _mm256_and_si256(q, _m03);                                                                       \
        e1 = _mm256_and_si256(_q4, _m03);                                                                     \
        e2 = _mm256_and_si256(q, _m0c);                                                                       \
        e3 = _mm256_and_si256(_q4, _m0c);                                                                     \
        if (FMT == 3) {                                                                                       \
            const __m256i _b2 = _mm256_set1_epi8(0x04), _b4 = _mm256_set1_epi8(0x10);                          \
            /* high bit of slice s (bit 4c+s of qh) -> bit 2 (slices 0,1) or bit 4 (slices 2,3) */             \
            e0 = _mm256_or_si256(e0, _mm256_and_si256(c == 0 ? _mm256_slli_epi16(qh, 2) : _mm256_srli_epi16(qh, 2), _b2)); \
            e1 = _mm256_or_si256(e1, _mm256_and_si256(c == 0 ? _mm256_slli_epi16(qh, 1) : _mm256_srli_epi16(qh, 3), _b2)); \
            e2 = _mm256_or_si256(e2, _mm256_and_si256(c == 0 ? _mm256_slli_epi16(qh, 2) : _mm256_srli_epi16(qh, 2), _b4)); \
            e3 = _mm256_or_si256(e3, _mm256_and_si256(c == 0 ? _mm256_slli_epi16(qh, 1) : _mm256_srli_epi16(qh, 3), _b4)); \
        }                                                                                                     \
    } while (0)

// Final per-(row, column) result. Every kernel path ends here with identical
// int32 accumulators and flush points, so results are bit-identical whether a
// token is computed alone, in a pair of rows, or batched with other tokens
// (speculative decoding relies on this to reproduce plain decoding exactly).
IK_INLINE float finish_row(const uint8_t *wrow, float D, int FMT, __m256 accf, __m128 accmf) {
    const float *hdr = (const float *)wrow;
    const float scale = FMT == 4 ? 1.0f : 0.25f;
    float mins = _mm_cvtss_f32(_mm_add_ss(_mm_movehl_ps(accmf, accmf), _mm_shuffle_ps(accmf, accmf, 3)));
    return hdr[0] * D * scale * ik_hsum_ps(accf) - hdr[1] * D * mins;
}

// -------- single column, integer-folded kernel (decode path) --------
// Whole row accumulates in int32: scale vector = [sc*k (x4 for Q2/Q3 group A), mn*k].
IK_INLINE void gemv1_impl(int n, const uint8_t *wrow, const blk_q8k *y, float *out, const int FMT) {
    const int nb = n / QK;
    const float *hdr = (const float *)wrow;
    const uint8_t *blocks = wrow + IK_ROW_HDR;
    const size_t bsz = FMT == 4 ? sizeof(blk_q4) : FMT == 2 ? sizeof(blk_q2) : sizeof(blk_q3);
    const int flush = FMT == 3 ? 4 : 8;
    const __m256i m4 = _mm256_set1_epi8(0x0F);
    const __m128i mul4 = FMT == 4 ? _mm_set1_epi16(1) : _mm_setr_epi16(4, 1, 4, 1, 1, 1, 1, 1);
    __m256 accf = _mm256_setzero_ps();
    __m256i acc = _mm256_setzero_si256();
    __m128i accm = _mm_setzero_si128();
    __m128 accmf = _mm_setzero_ps();
    for (int ib = 0; ib < nb; ib++) {
        const uint8_t *b = blocks + ib * bsz;
        const __m128i k = _mm_set1_epi16(y[ib].k);
        __m128i v = _mm_mullo_epi16(_mm_cvtepu8_epi16(_mm_loadl_epi64((const __m128i *)b)), k);
        accm = _mm_add_epi32(accm, _mm_madd_epi16(v, _mm_load_si128((const __m128i *)y[ib].x)));
        if (FMT != 4) v = _mm_mullo_epi16(v, mul4);
        const __m256i sv = _mm256_broadcastsi128_si256(v);
        const int8_t *a = y[ib].qs;
        if (FMT == 4) {
            for (int c = 0; c < 4; c++) {
                const __m256i q = _mm256_loadu_si256((const __m256i *)(b + 8 + 32 * c));
                const __m256i lo = _mm256_and_si256(q, m4);
                const __m256i hi = _mm256_and_si256(_mm256_srli_epi16(q, 4), m4);
                __m256i p = _mm256_add_epi16(_mm256_maddubs_epi16(lo, _mm256_load_si256((const __m256i *)(a + 64 * c))),
                                             _mm256_maddubs_epi16(hi, _mm256_load_si256((const __m256i *)(a + 64 * c + 32))));
                acc = _mm256_add_epi32(acc, _mm256_madd_epi16(p, BCAST16(sv, c)));
            }
        } else {
            const __m256i qh = FMT == 3 ? _mm256_loadu_si256((const __m256i *)(b + 8 + 64)) : _mm256_setzero_si256();
            for (int c = 0; c < 2; c++) {
                const __m256i q = _mm256_loadu_si256((const __m256i *)(b + 8 + 32 * c));
                __m256i e0, e1, e2, e3;
                Q2LIKE_SLICES(q, qh, c, FMT, e0, e1, e2, e3);
                const int8_t *ac = a + 128 * c;
                __m256i pA = _mm256_add_epi16(_mm256_maddubs_epi16(e0, _mm256_load_si256((const __m256i *)(ac + 0))),
                                              _mm256_maddubs_epi16(e1, _mm256_load_si256((const __m256i *)(ac + 32))));
                __m256i pB = _mm256_add_epi16(_mm256_maddubs_epi16(e2, _mm256_load_si256((const __m256i *)(ac + 64))),
                                              _mm256_maddubs_epi16(e3, _mm256_load_si256((const __m256i *)(ac + 96))));
                acc = _mm256_add_epi32(acc, _mm256_add_epi32(_mm256_madd_epi16(pA, BCAST16(sv, 2 * c)),
                                                             _mm256_madd_epi16(pB, BCAST16(sv, 2 * c + 1))));
            }
        }
        if ((ib + 1) % flush == 0 || ib + 1 == nb) {
            accf = _mm256_add_ps(accf, _mm256_cvtepi32_ps(acc));
            acc = _mm256_setzero_si256();
            accmf = _mm_add_ps(accmf, _mm_cvtepi32_ps(accm));
            accm = _mm_setzero_si128();
        }
    }
    (void)hdr;
    *out = finish_row(wrow, y[0].D, FMT, accf, accmf);
}

// -------- two rows, single column, integer-folded --------
IK_INLINE void gemv2_impl(int n, const uint8_t *w0, size_t ldw, const blk_q8k *y, float *out, size_t ldo,
                          const int FMT) {
    const int nb = n / QK;
    const uint8_t *wr[2] = {w0, w0 + ldw};
    const size_t bsz = FMT == 4 ? sizeof(blk_q4) : FMT == 2 ? sizeof(blk_q2) : sizeof(blk_q3);
    const int flush = FMT == 3 ? 4 : 8;
    const __m256i m4 = _mm256_set1_epi8(0x0F);
    const __m128i mul4 = FMT == 4 ? _mm_set1_epi16(1) : _mm_setr_epi16(4, 1, 4, 1, 1, 1, 1, 1);
    __m256 accf[2] = {_mm256_setzero_ps(), _mm256_setzero_ps()};
    __m256i acc[2] = {_mm256_setzero_si256(), _mm256_setzero_si256()};
    __m128i accm[2] = {_mm_setzero_si128(), _mm_setzero_si128()};
    __m128 accmf[2] = {_mm_setzero_ps(), _mm_setzero_ps()};
    for (int ib = 0; ib < nb; ib++) {
        const __m128i k = _mm_set1_epi16(y[ib].k);
        const __m128i xs = _mm_load_si128((const __m128i *)y[ib].x);
        const int8_t *a = y[ib].qs;
        __m256i sv[2];
        const uint8_t *b[2];
        for (int r = 0; r < 2; r++) {
            b[r] = wr[r] + IK_ROW_HDR + ib * bsz;
            __m128i v = _mm_mullo_epi16(_mm_cvtepu8_epi16(_mm_loadl_epi64((const __m128i *)b[r])), k);
            accm[r] = _mm_add_epi32(accm[r], _mm_madd_epi16(v, xs));
            if (FMT != 4) v = _mm_mullo_epi16(v, mul4);
            sv[r] = _mm256_broadcastsi128_si256(v);
        }
        if (FMT == 4) {
            for (int c = 0; c < 4; c++) {
                const __m256i a0 = _mm256_load_si256((const __m256i *)(a + 64 * c));
                const __m256i a1 = _mm256_load_si256((const __m256i *)(a + 64 * c + 32));
                for (int r = 0; r < 2; r++) {
                    const __m256i q = _mm256_loadu_si256((const __m256i *)(b[r] + 8 + 32 * c));
                    const __m256i lo = _mm256_and_si256(q, m4);
                    const __m256i hi = _mm256_and_si256(_mm256_srli_epi16(q, 4), m4);
                    __m256i p = _mm256_add_epi16(_mm256_maddubs_epi16(lo, a0), _mm256_maddubs_epi16(hi, a1));
                    acc[r] = _mm256_add_epi32(acc[r], _mm256_madd_epi16(p, BCAST16(sv[r], c)));
                }
            }
        } else {
            for (int c = 0; c < 2; c++) {
                const int8_t *ac = a + 128 * c;
                for (int r = 0; r < 2; r++) {
                    const __m256i q = _mm256_loadu_si256((const __m256i *)(b[r] + 8 + 32 * c));
                    const __m256i qh = FMT == 3 ? _mm256_loadu_si256((const __m256i *)(b[r] + 8 + 64)) : _mm256_setzero_si256();
                    __m256i e0, e1, e2, e3;
                    Q2LIKE_SLICES(q, qh, c, FMT, e0, e1, e2, e3);
                    __m256i pA = _mm256_add_epi16(_mm256_maddubs_epi16(e0, _mm256_load_si256((const __m256i *)(ac + 0))),
                                                  _mm256_maddubs_epi16(e1, _mm256_load_si256((const __m256i *)(ac + 32))));
                    __m256i pB = _mm256_add_epi16(_mm256_maddubs_epi16(e2, _mm256_load_si256((const __m256i *)(ac + 64))),
                                                  _mm256_maddubs_epi16(e3, _mm256_load_si256((const __m256i *)(ac + 96))));
                    acc[r] = _mm256_add_epi32(acc[r], _mm256_add_epi32(_mm256_madd_epi16(pA, BCAST16(sv[r], 2 * c)),
                                                                       _mm256_madd_epi16(pB, BCAST16(sv[r], 2 * c + 1))));
                }
            }
        }
        if ((ib + 1) % flush == 0 || ib + 1 == nb) {
            for (int r = 0; r < 2; r++) {
                accf[r] = _mm256_add_ps(accf[r], _mm256_cvtepi32_ps(acc[r]));
                acc[r] = _mm256_setzero_si256();
                accmf[r] = _mm_add_ps(accmf[r], _mm_cvtepi32_ps(accm[r]));
                accm[r] = _mm_setzero_si128();
            }
        }
    }
    for (int r = 0; r < 2; r++) out[r * ldo] = finish_row(wr[r], y[0].D, FMT, accf[r], accmf[r]);
}

// -------- multi-row x multi-column kernel --------
// Same integer arithmetic as gemv (k folded into each column's int16 scale
// vector, int32 accumulation, identical flush points and final reduction), so
// results are bit-identical to the single-column path.
IK_INLINE void gemm_impl(int n, const uint8_t *w, size_t ldw, const void *const *vy, float *out, size_t ldo,
                         const int NR, const int NY, const int FMT) {
    const int nb = n / QK;
    const size_t bsz = FMT == 4 ? sizeof(blk_q4) : FMT == 2 ? sizeof(blk_q2) : sizeof(blk_q3);
    const int flush = FMT == 3 ? 4 : 8;
    const blk_q8k *y[4];
    for (int j = 0; j < NY; j++) y[j] = vy[j];
    __m256 accf[8];
    __m256i acci[8];
    __m128i accm[8];
    __m128 accmf[8];
    for (int k = 0; k < NR * NY; k++) {
        accf[k] = _mm256_setzero_ps();
        acci[k] = _mm256_setzero_si256();
        accm[k] = _mm_setzero_si128();
        accmf[k] = _mm_setzero_ps();
    }
    const __m256i m4 = _mm256_set1_epi8(0x0F);
    const __m128i mul4 = FMT == 4 ? _mm_set1_epi16(1) : _mm_setr_epi16(4, 1, 4, 1, 1, 1, 1, 1);
    for (int ib = 0; ib < nb; ib++) {
        const uint8_t *b[2];
        __m256i sv[8];
        for (int r = 0; r < NR; r++) {
            b[r] = w + r * ldw + IK_ROW_HDR + ib * bsz;
            const __m128i v8 = _mm_cvtepu8_epi16(_mm_loadl_epi64((const __m128i *)b[r]));
            for (int j = 0; j < NY; j++) {
                __m128i v = _mm_mullo_epi16(v8, _mm_set1_epi16(y[j][ib].k));
                const int k = r * NY + j;
                accm[k] = _mm_add_epi32(accm[k], _mm_madd_epi16(v, _mm_load_si128((const __m128i *)y[j][ib].x)));
                if (FMT != 4) v = _mm_mullo_epi16(v, mul4);
                sv[k] = _mm256_broadcastsi128_si256(v);
            }
        }
        if (FMT == 4) {
            for (int c = 0; c < 4; c++) {
                for (int r = 0; r < NR; r++) {
                    const __m256i q = _mm256_loadu_si256((const __m256i *)(b[r] + 8 + 32 * c));
                    const __m256i lo = _mm256_and_si256(q, m4);
                    const __m256i hi = _mm256_and_si256(_mm256_srli_epi16(q, 4), m4);
                    for (int j = 0; j < NY; j++) {
                        const int8_t *a = y[j][ib].qs + 64 * c;
                        __m256i p = _mm256_add_epi16(_mm256_maddubs_epi16(lo, _mm256_load_si256((const __m256i *)a)),
                                                     _mm256_maddubs_epi16(hi, _mm256_load_si256((const __m256i *)(a + 32))));
                        acci[r * NY + j] = _mm256_add_epi32(acci[r * NY + j], _mm256_madd_epi16(p, BCAST16(sv[r * NY + j], c)));
                    }
                }
            }
        } else {
            for (int c = 0; c < 2; c++) {
                for (int r = 0; r < NR; r++) {
                    const __m256i q = _mm256_loadu_si256((const __m256i *)(b[r] + 8 + 32 * c));
                    const __m256i qh = FMT == 3 ? _mm256_loadu_si256((const __m256i *)(b[r] + 8 + 64)) : _mm256_setzero_si256();
                    __m256i e0, e1, e2, e3;
                    Q2LIKE_SLICES(q, qh, c, FMT, e0, e1, e2, e3);
                    for (int j = 0; j < NY; j++) {
                        const int8_t *a = y[j][ib].qs + 128 * c;
                        __m256i pA = _mm256_add_epi16(_mm256_maddubs_epi16(e0, _mm256_load_si256((const __m256i *)(a + 0))),
                                                      _mm256_maddubs_epi16(e1, _mm256_load_si256((const __m256i *)(a + 32))));
                        __m256i pB = _mm256_add_epi16(_mm256_maddubs_epi16(e2, _mm256_load_si256((const __m256i *)(a + 64))),
                                                      _mm256_maddubs_epi16(e3, _mm256_load_si256((const __m256i *)(a + 96))));
                        const int k = r * NY + j;
                        acci[k] = _mm256_add_epi32(acci[k], _mm256_add_epi32(_mm256_madd_epi16(pA, BCAST16(sv[k], 2 * c)),
                                                                             _mm256_madd_epi16(pB, BCAST16(sv[k], 2 * c + 1))));
                    }
                }
            }
        }
        if ((ib + 1) % flush == 0 || ib + 1 == nb) {
            for (int k = 0; k < NR * NY; k++) {
                accf[k] = _mm256_add_ps(accf[k], _mm256_cvtepi32_ps(acci[k]));
                acci[k] = _mm256_setzero_si256();
                accmf[k] = _mm_add_ps(accmf[k], _mm_cvtepi32_ps(accm[k]));
                accm[k] = _mm_setzero_si128();
            }
        }
    }
    for (int r = 0; r < NR; r++)
        for (int j = 0; j < NY; j++)
            out[r * ldo + j] = finish_row(w + r * ldw, y[j][0].D, FMT, accf[r * NY + j], accmf[r * NY + j]);
}

// hand-scheduled assembly versions of gemv2_impl (src/kernels_x86.S)
void ik_gemv2_q4_asm(const uint8_t *b0, const uint8_t *b1, const void *y, long nb, float *acc);
void ik_gemv2_q2_asm(const uint8_t *b0, const uint8_t *b1, const void *y, long nb, float *acc);
static int use_asm = -1;

IK_INLINE void gemv2_dispatch(int n, const uint8_t *w0, size_t ldw, const blk_q8k *y, float *out, size_t ldo,
                              const int FMT) {
    if (FMT != 3 && use_asm) {
        float acc[24] __attribute__((aligned(32)));
        if (FMT == 4) ik_gemv2_q4_asm(w0 + IK_ROW_HDR, w0 + ldw + IK_ROW_HDR, y, n / QK, acc);
        else ik_gemv2_q2_asm(w0 + IK_ROW_HDR, w0 + ldw + IK_ROW_HDR, y, n / QK, acc);
        out[0] = finish_row(w0, y[0].D, FMT, _mm256_load_ps(acc), _mm_load_ps(acc + 16));
        out[ldo] = finish_row(w0 + ldw, y[0].D, FMT, _mm256_load_ps(acc + 8), _mm_load_ps(acc + 20));
        return;
    }
    gemv2_impl(n, w0, ldw, y, out, ldo, FMT);
}

#define GEMM_ASYM(name, FMT)                                                                                    \
    static void name(int n, const void *w, size_t ldw, int nr, const void *const *y, int ny, float *out,       \
                     size_t ldo) {                                                                              \
        const uint8_t *wb = w;                                                                                  \
        if (ny == 1) {                                                                                          \
            const blk_q8k *y0 = y[0];                                                                           \
            int r = 0;                                                                                          \
            if (IK_UNLIKELY(use_asm < 0)) use_asm = getenv("IK_NO_ASM") ? 0 : 1;                                \
            for (; r + 2 <= nr; r += 2) gemv2_dispatch(n, wb + r * ldw, ldw, y0, out + r * ldo, ldo, FMT);      \
            for (; r < nr; r++) gemv1_impl(n, wb + r * ldw, y0, out + r * ldo, FMT);                            \
            return;                                                                                             \
        }                                                                                                       \
        for (int j0 = 0; j0 < ny; j0 += 4) {                                                                    \
            const int nyy = IK_MIN(4, ny - j0);                                                                 \
            int r = 0;                                                                                          \
            for (; r + 2 <= nr && nyy <= 3; r += 2) {                                                           \
                const uint8_t *wr = wb + r * ldw;                                                               \
                float *o = out + r * ldo + j0;                                                                  \
                switch (nyy) {                                                                                  \
                case 1: gemm_impl(n, wr, ldw, y + j0, o, ldo, 2, 1, FMT); break;                                \
                case 2: gemm_impl(n, wr, ldw, y + j0, o, ldo, 2, 2, FMT); break;                                \
                case 3: gemm_impl(n, wr, ldw, y + j0, o, ldo, 2, 3, FMT); break;                                \
                default: gemm_impl(n, wr, ldw, y + j0, o, ldo, 2, 4, FMT); break;                               \
                }                                                                                               \
            }                                                                                                   \
            for (; r < nr; r++) {                                                                               \
                const uint8_t *wr = wb + r * ldw;                                                               \
                float *o = out + r * ldo + j0;                                                                  \
                switch (nyy) {                                                                                  \
                case 1: gemm_impl(n, wr, ldw, y + j0, o, ldo, 1, 1, FMT); break;                                \
                case 2: gemm_impl(n, wr, ldw, y + j0, o, ldo, 1, 2, FMT); break;                                \
                case 3: gemm_impl(n, wr, ldw, y + j0, o, ldo, 1, 3, FMT); break;                                \
                default: gemm_impl(n, wr, ldw, y + j0, o, ldo, 1, 4, FMT); break;                               \
                }                                                                                               \
            }                                                                                                   \
        }                                                                                                       \
    }

GEMM_ASYM(gemm_q4, 4)
GEMM_ASYM(gemm_q2, 2)
GEMM_ASYM(gemm_q3, 3)

// ---------------- Q8 (symmetric, per-32 fp16 scales) ----------------
IK_INLINE void dot_q8_impl(int n, const void *vw, const void *const *vy, float *out, const int NY) {
    const int nb = n / QK;
    const blk_q8 *w = vw;
    const blk_q8k *y[4];
    for (int j = 0; j < NY; j++) y[j] = vy[j];
    __m256 acc[4];
    for (int j = 0; j < NY; j++) acc[j] = _mm256_setzero_ps();
    const __m256i ones = _mm256_set1_epi16(1);
    for (int ib = 0; ib < nb; ib++) {
        const blk_q8 *b = w + ib;
        float dw[8];
        _mm256_storeu_ps(dw, _mm256_cvtph_ps(_mm_loadu_si128((const __m128i *)b->d)));
        for (int g = 0; g < 8; g++) {
            const __m256i q = _mm256_loadu_si256((const __m256i *)(b->qs + 32 * g));
            const __m256i aq = _mm256_sign_epi8(q, q);
            for (int j = 0; j < NY; j++) {
                const __m256i a = _mm256_load_si256((const __m256i *)(y[j][ib].qs + 32 * g));
                __m256i p = _mm256_madd_epi16(_mm256_maddubs_epi16(aq, _mm256_sign_epi8(a, q)), ones);
                acc[j] = _mm256_fmadd_ps(_mm256_set1_ps(dw[g] * y[j][ib].d), _mm256_cvtepi32_ps(p), acc[j]);
            }
        }
    }
    for (int j = 0; j < NY; j++) out[j] = ik_hsum_ps(acc[j]);
}

// ---------------- F32 ----------------
IK_INLINE void dot_f32_impl(int n, const void *vw, const void *const *vy, float *out, const int NY) {
    const float *w = vw;
    __m256 acc[4][2];
    for (int j = 0; j < NY; j++) acc[j][0] = acc[j][1] = _mm256_setzero_ps();
    int i = 0;
    for (; i + 16 <= n; i += 16) {
        __m256 w0 = _mm256_loadu_ps(w + i), w1 = _mm256_loadu_ps(w + i + 8);
        for (int j = 0; j < NY; j++) {
            const float *y = vy[j];
            acc[j][0] = _mm256_fmadd_ps(w0, _mm256_loadu_ps(y + i), acc[j][0]);
            acc[j][1] = _mm256_fmadd_ps(w1, _mm256_loadu_ps(y + i + 8), acc[j][1]);
        }
    }
    for (int j = 0; j < NY; j++) {
        float s = ik_hsum_ps(_mm256_add_ps(acc[j][0], acc[j][1]));
        const float *y = vy[j];
        for (int k = i; k < n; k++) s += w[k] * y[k];
        out[j] = s;
    }
}

// ---------------- F16 ----------------
IK_INLINE void dot_f16_impl(int n, const void *vw, const void *const *vy, float *out, const int NY) {
    const uint16_t *w = vw;
    __m256 acc[4];
    for (int j = 0; j < NY; j++) acc[j] = _mm256_setzero_ps();
    int i = 0;
    for (; i + 8 <= n; i += 8) {
        __m256 w0 = _mm256_cvtph_ps(_mm_loadu_si128((const __m128i *)(w + i)));
        for (int j = 0; j < NY; j++) acc[j] = _mm256_fmadd_ps(w0, _mm256_loadu_ps((const float *)vy[j] + i), acc[j]);
    }
    for (int j = 0; j < NY; j++) {
        float s = ik_hsum_ps(acc[j]);
        for (int k = i; k < n; k++) s += ik_f16_to_f32(w[k]) * ((const float *)vy[j])[k];
        out[j] = s;
    }
}

#define DISPATCH_NY(name)                                                                          \
    static void name(int n, const void *w, const void *const *y, int ny, float *out) {             \
        switch (ny) {                                                                              \
        case 1: name##_impl(n, w, y, out, 1); break;                                               \
        case 2: name##_impl(n, w, y, out, 2); break;                                               \
        case 3: name##_impl(n, w, y, out, 3); break;                                               \
        default: name##_impl(n, w, y, out, 4); break;                                              \
        }                                                                                          \
    }

DISPATCH_NY(dot_q8)
DISPATCH_NY(dot_f32)
DISPATCH_NY(dot_f16)

#define GEMM_FALLBACK(name, dotfn)                                                                             \
    static void name(int n, const void *w, size_t ldw, int nr, const void *const *y, int ny, float *out,      \
                     size_t ldo) {                                                                             \
        const uint8_t *wb = w;                                                                                 \
        float tmp[4];                                                                                          \
        for (int r = 0; r < nr; r++)                                                                           \
            for (int j0 = 0; j0 < ny; j0 += 4) {                                                               \
                int nyy = IK_MIN(4, ny - j0);                                                                  \
                dotfn(n, wb + r * ldw, y + j0, nyy, tmp);                                                      \
                for (int j = 0; j < nyy; j++) out[r * ldo + j0 + j] = tmp[j];                                  \
            }                                                                                                  \
    }

GEMM_FALLBACK(gemm_q8, dot_q8)
GEMM_FALLBACK(gemm_f32, dot_f32)
GEMM_FALLBACK(gemm_f16, dot_f16)

ik_gemm_fn ik_get_gemm(int type) {
    switch (type) {
    case IK_F32: return gemm_f32;
    case IK_F16: return gemm_f16;
    case IK_Q8: return gemm_q8;
    case IK_Q4: return gemm_q4;
    case IK_Q3: return gemm_q3;
    case IK_Q2: return gemm_q2;
    }
    IK_DIE("no gemm for type %s", ik_type_name(type));
}

// vec_dot compatibility wrappers (one row, up to 4 columns)
#define VEC_FROM_GEMM(name, gname)                                                                             \
    static void name(int n, const void *w, const void *const *y, int ny, float *out) { gname(n, w, 0, 1, y, ny, out, 0); }
VEC_FROM_GEMM(vdot_q4, gemm_q4)
VEC_FROM_GEMM(vdot_q3, gemm_q3)
VEC_FROM_GEMM(vdot_q2, gemm_q2)

ik_vec_dot_fn ik_get_vec_dot(int type) {
    switch (type) {
    case IK_F32: return dot_f32;
    case IK_F16: return dot_f16;
    case IK_Q8: return dot_q8;
    case IK_Q4: return vdot_q4;
    case IK_Q3: return vdot_q3;
    case IK_Q2: return vdot_q2;
    }
    IK_DIE("no vec_dot for type %s", ik_type_name(type));
}

float ik_ref_dot(int type, const void *w, const blk_q8k *y, int64_t n) {
    float *wf = malloc(n * sizeof(float));
    ik_dequantize_row(type, w, wf, n);
    double s = 0;
    for (int64_t i = 0; i < n; i++) s += (double)wf[i] * (double)(y[i / QK].qs[i % QK] * y[i / QK].d);
    free(wf);
    return (float)s;
}

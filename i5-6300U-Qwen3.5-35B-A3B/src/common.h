// Common utilities for the IK inference engine.
#pragma once
#include <immintrin.h>
#include <math.h>
#include <stdint.h>
#include <stddef.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

#define IK_ALIGN 64
#define IK_INLINE static inline __attribute__((always_inline))
#define IK_LIKELY(x) __builtin_expect(!!(x), 1)
#define IK_UNLIKELY(x) __builtin_expect(!!(x), 0)
#define IK_MIN(a, b) ((a) < (b) ? (a) : (b))
#define IK_MAX(a, b) ((a) > (b) ? (a) : (b))

#define IK_DIE(...)                                                            \
    do {                                                                       \
        fprintf(stderr, "fatal: " __VA_ARGS__);                                \
        fputc('\n', stderr);                                                   \
        exit(1);                                                               \
    } while (0)

#define IK_CHECK(cond, ...)                                                    \
    do {                                                                       \
        if (IK_UNLIKELY(!(cond))) IK_DIE(__VA_ARGS__);                         \
    } while (0)

static inline double ik_time(void) {
    struct timespec t;
    clock_gettime(CLOCK_MONOTONIC, &t);
    return (double)t.tv_sec + (double)t.tv_nsec * 1e-9;
}

static inline void *ik_malloc(size_t n) {
    void *p = NULL;
    size_t sz = (n + IK_ALIGN - 1) & ~(size_t)(IK_ALIGN - 1);
    if (sz == 0) sz = IK_ALIGN;
    if (posix_memalign(&p, IK_ALIGN, sz) != 0 || !p) IK_DIE("out of memory allocating %zu bytes", n);
    return p;
}

static inline void *ik_calloc(size_t n) {
    if (n > ((size_t)1 << 40)) IK_DIE("allocation of %zu bytes is not plausible", n);
    void *p = ik_malloc(n);
    memset(p, 0, n);
    return p;
}

// ---- half / bfloat16 conversion -------------------------------------------
static inline float ik_f16_to_f32(uint16_t h) { return _cvtsh_ss(h); }
static inline uint16_t ik_f32_to_f16(float f) { return _cvtss_sh(f, _MM_FROUND_TO_NEAREST_INT); }

static inline float ik_bf16_to_f32(uint16_t h) {
    union { uint32_t u; float f; } v;
    v.u = (uint32_t)h << 16;
    return v.f;
}

// ---- small AVX2 helpers ----------------------------------------------------
IK_INLINE float ik_hsum_ps(__m256 v) {
    __m128 lo = _mm256_castps256_ps128(v);
    __m128 hi = _mm256_extractf128_ps(v, 1);
    lo = _mm_add_ps(lo, hi);
    __m128 sh = _mm_movehdup_ps(lo);
    lo = _mm_add_ps(lo, sh);
    sh = _mm_movehl_ps(sh, lo);
    lo = _mm_add_ss(lo, sh);
    return _mm_cvtss_f32(lo);
}

IK_INLINE int ik_hsum_epi32(__m256i v) {
    __m128i lo = _mm256_castsi256_si128(v);
    __m128i hi = _mm256_extracti128_si256(v, 1);
    lo = _mm_add_epi32(lo, hi);
    lo = _mm_add_epi32(lo, _mm_shuffle_epi32(lo, 0x4e));
    lo = _mm_add_epi32(lo, _mm_shuffle_epi32(lo, 0xb1));
    return _mm_cvtsi128_si32(lo);
}

IK_INLINE float ik_hmax_ps(__m256 v) {
    __m128 lo = _mm_max_ps(_mm256_castps256_ps128(v), _mm256_extractf128_ps(v, 1));
    lo = _mm_max_ps(lo, _mm_movehl_ps(lo, lo));
    lo = _mm_max_ss(lo, _mm_movehdup_ps(lo));
    return _mm_cvtss_f32(lo);
}

// Fast vectorised exp (Cephes-style polynomial), accurate to ~1-2 ulp in float.
IK_INLINE __m256 ik_exp_ps(__m256 x) {
    const __m256 exp_hi = _mm256_set1_ps(88.3762626647949f);
    const __m256 exp_lo = _mm256_set1_ps(-88.3762626647949f);
    const __m256 log2e = _mm256_set1_ps(1.44269504088896341f);
    const __m256 c1 = _mm256_set1_ps(0.693359375f);
    const __m256 c2 = _mm256_set1_ps(-2.12194440e-4f);
    x = _mm256_min_ps(x, exp_hi);
    x = _mm256_max_ps(x, exp_lo);
    __m256 fx = _mm256_fmadd_ps(x, log2e, _mm256_set1_ps(0.5f));
    fx = _mm256_floor_ps(fx);
    x = _mm256_fnmadd_ps(fx, c1, x);
    x = _mm256_fnmadd_ps(fx, c2, x);
    __m256 z = _mm256_mul_ps(x, x);
    __m256 y = _mm256_set1_ps(1.9875691500E-4f);
    y = _mm256_fmadd_ps(y, x, _mm256_set1_ps(1.3981999507E-3f));
    y = _mm256_fmadd_ps(y, x, _mm256_set1_ps(8.3334519073E-3f));
    y = _mm256_fmadd_ps(y, x, _mm256_set1_ps(4.1665795894E-2f));
    y = _mm256_fmadd_ps(y, x, _mm256_set1_ps(1.6666665459E-1f));
    y = _mm256_fmadd_ps(y, x, _mm256_set1_ps(5.0000001201E-1f));
    y = _mm256_fmadd_ps(y, z, x);
    y = _mm256_add_ps(y, _mm256_set1_ps(1.0f));
    __m256i imm0 = _mm256_cvttps_epi32(fx);
    imm0 = _mm256_add_epi32(imm0, _mm256_set1_epi32(0x7f));
    imm0 = _mm256_slli_epi32(imm0, 23);
    return _mm256_mul_ps(y, _mm256_castsi256_ps(imm0));
}

// silu(x) = x * sigmoid(x)
IK_INLINE __m256 ik_silu_ps(__m256 x) {
    __m256 e = ik_exp_ps(_mm256_sub_ps(_mm256_setzero_ps(), x));
    return _mm256_div_ps(x, _mm256_add_ps(_mm256_set1_ps(1.0f), e));
}

static inline float ik_silu(float x) { return x / (1.0f + expf(-x)); }
static inline float ik_sigmoid(float x) { return 1.0f / (1.0f + expf(-x)); }
static inline float ik_softplus(float x) { return x > 20.0f ? x : log1pf(expf(x)); }

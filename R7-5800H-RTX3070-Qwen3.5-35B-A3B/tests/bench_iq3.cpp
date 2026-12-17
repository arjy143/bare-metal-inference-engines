// Micro-benchmark of IQ3_XXS plane-layout dot kernel variants (single thread,
// L2-resident and DRAM-resident data), checked against plane_dot.
#include "../src/gguf.h"
#include "../src/quants.h"
#include "../src/iq_tables.h"
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <thread>
#include <vector>
#include <atomic>
#include <immintrin.h>
static double now_s() { return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count(); }
static inline float f16(uint16_t h) { return _cvtsh_ss(h); }
static inline float hsum8(__m256 v) {
    __m128 lo = _mm_add_ps(_mm256_castps256_ps128(v), _mm256_extractf128_ps(v, 1));
    lo = _mm_add_ps(lo, _mm_movehl_ps(lo, lo));
    lo = _mm_add_ss(lo, _mm_movehdup_ps(lo));
    return _mm_cvtss_f32(lo);
}
static uint64_t S64[128];

// ---- V0: current kernel ---------------------------------------------------
static inline __m256i unit_pair_v0(const uint8_t *q3, const uint8_t *gas, const int8_t *q8) {
    const __m256i q8_1 = _mm256_loadu_si256((const __m256i *)q8);
    const __m256i q8_2 = _mm256_loadu_si256((const __m256i *)(q8 + 32));
    const __m256i q2_1 = _mm256_set_epi32(iq3xxs_grid[q3[7]], iq3xxs_grid[q3[6]], iq3xxs_grid[q3[5]], iq3xxs_grid[q3[4]],
                                          iq3xxs_grid[q3[3]], iq3xxs_grid[q3[2]], iq3xxs_grid[q3[1]], iq3xxs_grid[q3[0]]);
    const __m256i q2_2 = _mm256_set_epi32(iq3xxs_grid[q3[15]], iq3xxs_grid[q3[14]], iq3xxs_grid[q3[13]], iq3xxs_grid[q3[12]],
                                          iq3xxs_grid[q3[11]], iq3xxs_grid[q3[10]], iq3xxs_grid[q3[9]], iq3xxs_grid[q3[8]]);
    uint32_t a0, a1;
    memcpy(&a0, gas, 4);
    memcpy(&a1, gas + 4, 4);
    const __m256i s2_1 = _mm256_set_epi64x(S64[(a0 >> 21) & 127], S64[(a0 >> 14) & 127], S64[(a0 >> 7) & 127], S64[a0 & 127]);
    const __m256i s2_2 = _mm256_set_epi64x(S64[(a1 >> 21) & 127], S64[(a1 >> 14) & 127], S64[(a1 >> 7) & 127], S64[a1 & 127]);
    const __m256i d1 = _mm256_maddubs_epi16(q2_1, _mm256_sign_epi8(q8_1, s2_1));
    const __m256i d2 = _mm256_maddubs_epi16(q2_2, _mm256_sign_epi8(q8_2, s2_2));
    const __m256i p1 = _mm256_madd_epi16(d1, _mm256_set1_epi16((short)(2 * (a0 >> 28) + 1)));
    const __m256i p2 = _mm256_madd_epi16(d2, _mm256_set1_epi16((short)(2 * (a1 >> 28) + 1)));
    return _mm256_add_epi32(p1, p2);
}

// ---- V1: grid pairs composed in 64-bit GPRs --------------------------------
static inline uint64_t gp(const uint8_t *q) {
    return (uint64_t)iq3xxs_grid[q[0]] | ((uint64_t)iq3xxs_grid[q[1]] << 32);
}
static inline __m256i unit_pair_v1(const uint8_t *q3, const uint8_t *gas, const int8_t *q8) {
    const __m256i q8_1 = _mm256_loadu_si256((const __m256i *)q8);
    const __m256i q8_2 = _mm256_loadu_si256((const __m256i *)(q8 + 32));
    uint64_t ix0, ix1;
    memcpy(&ix0, q3, 8);
    memcpy(&ix1, q3 + 8, 8);
#define G(ix, k) ((uint64_t)iq3xxs_grid[(ix >> (16 * k)) & 255] | ((uint64_t)iq3xxs_grid[(ix >> (16 * k + 8)) & 255] << 32))
    const __m256i q2_1 = _mm256_set_epi64x(G(ix0, 3), G(ix0, 2), G(ix0, 1), G(ix0, 0));
    const __m256i q2_2 = _mm256_set_epi64x(G(ix1, 3), G(ix1, 2), G(ix1, 1), G(ix1, 0));
#undef G
    uint32_t a0, a1;
    memcpy(&a0, gas, 4);
    memcpy(&a1, gas + 4, 4);
    const __m256i s2_1 = _mm256_set_epi64x(S64[(a0 >> 21) & 127], S64[(a0 >> 14) & 127], S64[(a0 >> 7) & 127], S64[a0 & 127]);
    const __m256i s2_2 = _mm256_set_epi64x(S64[(a1 >> 21) & 127], S64[(a1 >> 14) & 127], S64[(a1 >> 7) & 127], S64[a1 & 127]);
    const __m256i d1 = _mm256_maddubs_epi16(q2_1, _mm256_sign_epi8(q8_1, s2_1));
    const __m256i d2 = _mm256_maddubs_epi16(q2_2, _mm256_sign_epi8(q8_2, s2_2));
    const __m256i p1 = _mm256_madd_epi16(d1, _mm256_set1_epi16((short)(2 * (a0 >> 28) + 1)));
    const __m256i p2 = _mm256_madd_epi16(d2, _mm256_set1_epi16((short)(2 * (a1 >> 28) + 1)));
    return _mm256_add_epi32(p1, p2);
}

// ---- V2: vectorised sign expansion (parity by nibble pshufb), GPR grid ------
static inline __m256i signs_vec(uint32_t a) {
    // lanes (dwords) 2g, 2g+1 hold group g's 7 sign bits
    const __m256i sh = _mm256_set_epi32(21, 21, 14, 14, 7, 7, 0, 0);
    __m256i x = _mm256_and_si256(_mm256_srlv_epi32(_mm256_set1_epi32((int)a), sh), _mm256_set1_epi32(127));
    // parity of the 7 bits -> bit 7 (only byte 0 of each dword matters)
    const __m256i par = _mm256_setr_epi8(0, 1, 1, 0, 1, 0, 0, 1, 1, 0, 0, 1, 0, 1, 1, 0, 0, 1, 1, 0, 1, 0, 0, 1, 1, 0, 0, 1, 0, 1, 1, 0);
    __m256i p = _mm256_xor_si256(_mm256_shuffle_epi8(par, _mm256_and_si256(x, _mm256_set1_epi32(15))),
                                 _mm256_shuffle_epi8(par, _mm256_srli_epi32(x, 4)));
    x = _mm256_or_si256(x, _mm256_slli_epi32(p, 7));
    // broadcast byte 0 of each dword to its 4 bytes
    x = _mm256_shuffle_epi8(x, _mm256_setr_epi8(0, 0, 0, 0, 4, 4, 4, 4, 8, 8, 8, 8, 12, 12, 12, 12, 0, 0, 0, 0, 4, 4, 4, 4, 8, 8, 8, 8, 12, 12, 12, 12));
    const __m256i bits = _mm256_setr_epi8(1, 2, 4, 8, 16, 32, 64, -128, 1, 2, 4, 8, 16, 32, 64, -128, 1, 2, 4, 8, 16, 32, 64, -128, 1, 2, 4, 8, 16, 32, 64, -128);
    const __m256i m = _mm256_cmpeq_epi8(_mm256_and_si256(x, bits), bits);
    return _mm256_or_si256(m, _mm256_set1_epi8(1)); // -1 or +1
}
static inline __m256i unit_pair_v2(const uint8_t *q3, const uint8_t *gas, const int8_t *q8) {
    const __m256i q8_1 = _mm256_loadu_si256((const __m256i *)q8);
    const __m256i q8_2 = _mm256_loadu_si256((const __m256i *)(q8 + 32));
    uint64_t ix0, ix1;
    memcpy(&ix0, q3, 8);
    memcpy(&ix1, q3 + 8, 8);
#define G(ix, k) ((uint64_t)iq3xxs_grid[(ix >> (16 * k)) & 255] | ((uint64_t)iq3xxs_grid[(ix >> (16 * k + 8)) & 255] << 32))
    const __m256i q2_1 = _mm256_set_epi64x(G(ix0, 3), G(ix0, 2), G(ix0, 1), G(ix0, 0));
    const __m256i q2_2 = _mm256_set_epi64x(G(ix1, 3), G(ix1, 2), G(ix1, 1), G(ix1, 0));
#undef G
    uint32_t a0, a1;
    memcpy(&a0, gas, 4);
    memcpy(&a1, gas + 4, 4);
    const __m256i d1 = _mm256_maddubs_epi16(q2_1, _mm256_sign_epi8(q8_1, signs_vec(a0)));
    const __m256i d2 = _mm256_maddubs_epi16(q2_2, _mm256_sign_epi8(q8_2, signs_vec(a1)));
    const __m256i p1 = _mm256_madd_epi16(d1, _mm256_set1_epi16((short)(2 * (a0 >> 28) + 1)));
    const __m256i p2 = _mm256_madd_epi16(d2, _mm256_set1_epi16((short)(2 * (a1 >> 28) + 1)));
    return _mm256_add_epi32(p1, p2);
}

// ---- V3: gather grid + vector signs ----------------------------------------
static inline __m256i unit_pair_v3(const uint8_t *q3, const uint8_t *gas, const int8_t *q8) {
    const __m256i q8_1 = _mm256_loadu_si256((const __m256i *)q8);
    const __m256i q8_2 = _mm256_loadu_si256((const __m256i *)(q8 + 32));
    const __m256i q2_1 = _mm256_i32gather_epi32((const int *)iq3xxs_grid, _mm256_cvtepu8_epi32(_mm_loadl_epi64((const __m128i *)q3)), 4);
    const __m256i q2_2 = _mm256_i32gather_epi32((const int *)iq3xxs_grid, _mm256_cvtepu8_epi32(_mm_loadl_epi64((const __m128i *)(q3 + 8))), 4);
    uint32_t a0, a1;
    memcpy(&a0, gas, 4);
    memcpy(&a1, gas + 4, 4);
    const __m256i d1 = _mm256_maddubs_epi16(q2_1, _mm256_sign_epi8(q8_1, signs_vec(a0)));
    const __m256i d2 = _mm256_maddubs_epi16(q2_2, _mm256_sign_epi8(q8_2, signs_vec(a1)));
    const __m256i p1 = _mm256_madd_epi16(d1, _mm256_set1_epi16((short)(2 * (a0 >> 28) + 1)));
    const __m256i p2 = _mm256_madd_epi16(d2, _mm256_set1_epi16((short)(2 * (a1 >> 28) + 1)));
    return _mm256_add_epi32(p1, p2);
}

// ---- V4: v1 grid, table signs, two rows interleaved sharing q8 -------------
static int PF = 0;
template <__m256i (*UP)(const uint8_t *, const uint8_t *, const int8_t *)>
static void dot_rows(const PlaneMat &m, int row, int nr, const BlockQ8K *y, float *out) {
    const int nsb = m.cols / 256;
    for (int r = 0; r < nr; r++) {
        const size_t S0 = (size_t)(row + r) * nsb;
        const uint8_t *idx = m.p[0] + 64 * S0, *sg = m.p[1] + 32 * S0;
        const uint16_t *dp = (const uint16_t *)m.p[2] + S0;
        __m256 acc = _mm256_setzero_ps();
        if (PF) {
            // prefetch row (row + r + PF): 512 B indices, 256 B signs
            const size_t Sp = (size_t)(row + r + PF) * nsb;
            const char *pi = (const char *)(m.p[0] + 64 * Sp), *ps = (const char *)(m.p[1] + 32 * Sp);
            for (int k = 0; k < 8; k++) _mm_prefetch(pi + 64 * k, _MM_HINT_T0);
            for (int k = 0; k < 4; k++) _mm_prefetch(ps + 64 * k, _MM_HINT_T0);
        }
        for (int i = 0; i < nsb; i++) {
            __m256i s = _mm256_setzero_si256();
            const uint8_t *q3 = idx + 64 * i, *gas = sg + 32 * i;
            const int8_t *q8 = y[i].qs;
            for (int ib = 0; ib < 8; ib += 2) {
                s = _mm256_add_epi32(s, UP(q3, gas, q8));
                q3 += 16; gas += 8; q8 += 64;
            }
            acc = _mm256_fmadd_ps(_mm256_set1_ps(f16(dp[i]) * y[i].d), _mm256_cvtepi32_ps(s), acc);
        }
        out[r] = 0.25f * hsum8(acc);
    }
}

typedef void (*DotFn)(const PlaneMat &, int, int, const BlockQ8K *, float *);

int main(int argc, char **argv) {
    PF = getenv("PF") ? atoi(getenv("PF")) : 0;
    for (int i = 0; i < 128; i++) {
        uint8_t s = ksigns_iq2xs[i];
        uint64_t v = 0;
        for (int j = 0; j < 8; j++) v |= (uint64_t)((s >> j) & 1 ? 0xFF : 0x01) << (8 * j);
        S64[i] = v;
    }
    Gguf g;
    g.open(argv[1]);
    auto &t = g.get("blk.0.ffn_gate_exps.weight");
    const int cols = 2048, rows_all = 512 * 64; // 64 experts = ~25 MB... use subsets
    PlaneLayout pl = gpu_plane_layout(t.type, rows_all, cols);
    uint8_t *buf = (uint8_t *)aligned_alloc(4096, (pl.bytes + 4095) & ~4095ul);
    gpu_repack(t.type, t.data, rows_all, cols, buf);
    PlaneMat M{t.type, rows_all, cols, {buf + pl.off[0], buf + pl.off[1], buf + pl.off[2], buf + pl.off[3]}};
    std::vector<float> x(cols);
    for (int i = 0; i < cols; i++) x[i] = sinf(i * 0.37f) * 3;
    std::vector<BlockQ8K> q(cols / 256);
    quantize_q8k(x.data(), q.data(), cols);
    const char *names[] = {"v0 current", "v1 gpr-grid", "v2 gpr-grid+vec-signs", "v3 gather+vec-signs"};
    DotFn fns[] = {dot_rows<unit_pair_v0>, dot_rows<unit_pair_v1>, dot_rows<unit_pair_v2>, dot_rows<unit_pair_v3>};
    // correctness
    for (int v = 0; v < 4; v++) {
        double md = 0;
        for (int r = 0; r < 256; r += 2) {
            float o[2];
            fns[v](M, r, 2, q.data(), o);
            for (int k = 0; k < 2; k++) md = fmax(md, fabs(o[k] - plane_dot(M, r + k, q.data())));
        }
        printf("%-24s max diff vs plane_dot %.2e\n", names[v], md);
    }
    const double bpr = (double)pl.bytes / rows_all;
    for (int v = 0; v < 4; v++) {
        // L2-resident: 128 rows (~100 KB), many passes
        float o[2];
        double t0 = now_s();
        int passes = 2000;
        for (int p = 0; p < passes; p++)
            for (int r = 0; r < 128; r += 2) fns[v](M, r, 2, q.data(), o);
        double l2 = 128.0 * passes * bpr / (now_s() - t0) / 1e9;
        // DRAM, 8 threads on distinct cores, each streaming its share
        int nt = argc > 2 ? atoi(argv[2]) : 8;
        std::vector<std::thread> th;
        std::atomic<int> go{0};
        double t1 = now_s();
        for (int k = 0; k < nt; k++)
            th.emplace_back([&, k] {
                cpu_set_t cs; CPU_ZERO(&cs); CPU_SET(k < 8 ? 2 * k : 2 * (k - 8) + 1, &cs);
                pthread_setaffinity_np(pthread_self(), sizeof cs, &cs);
                float oo[2];
                int per = rows_all / nt / 2 * 2;
                for (int rep = 0; rep < 4; rep++)
                    for (int r = k * per; r < (k + 1) * per; r += 2) fns[v](M, r, 2, q.data(), oo);
            });
        for (auto &h : th) h.join();
        double mt = 4.0 * rows_all * bpr / (now_s() - t1) / 1e9;
        // pool-like: 1 expert (512 rows) split into 16 items of 32 rows across nt threads, random expert each round
        double tp = 0; int rounds = 400;
        {
            std::atomic<int> next{0}, done{0}, round{-1};
            std::vector<std::thread> th2;
            std::atomic<bool> quit{false};
            for (int k = 0; k < nt; k++)
                th2.emplace_back([&, k] {
                    cpu_set_t cs; CPU_ZERO(&cs); CPU_SET(k < 8 ? 2 * k : 2 * (k - 8) + 1, &cs);
                    pthread_setaffinity_np(pthread_self(), sizeof cs, &cs);
                    int last = -1; float oo[2];
                    while (!quit.load()) {
                        int rd = round.load();
                        if (rd == last) { _mm_pause(); continue; }
                        last = rd;
                        int base = (int)((rd * 2654435761u) % 64) * 512;
                        int it;
                        while ((it = next.fetch_add(1)) < 16) {
                            for (int r = 0; r < 32; r += 2) fns[v](M, base + it * 32 + r, 2, q.data(), oo);
                            done.fetch_add(1);
                        }
                    }
                });
            double ts = now_s();
            for (int rd = 0; rd < rounds; rd++) {
                next = 0; done = 0; round = rd;
                while (done.load() < 16) _mm_pause();
            }
            tp = (now_s() - ts) / rounds * 1e6;
            quit = true;
            for (auto &h : th2) h.join();
        }
        printf("%-24s pool-like 1 expert gate (512 rows): %.1f us\n", names[v], tp);
        printf("%-24s 1 thread L2: %.2f GB/s   %d threads DRAM: %.2f GB/s\n", names[v], l2, nt, mt);
    }
}

// Batched (multi-token) kernels for prompt processing.
#pragma once
#include "kernels.cuh"

// ---------------------------------------------------------------------------
// Decode one 32-weight unit into 8 packed int8x4 words plus scales:
//   dot = da * (sA * dot(w[0..3], a[0..3]) + sB * dot(w[4..7], a[4..7])) - mt * sa
template <int T>
__device__ __forceinline__ void decode_unit(const MatDev &m, size_t U, int *w, float &sA, float &sB, float &mt,
                                            const uint32_t *grid, const uint2 *signs) {
    mt = 0.f;
    if (T == GT_Q8_0) {
        const int4 *p = (const int4 *)(m.p[0] + U * 32);
        int4 w0 = __ldg(p), w1 = __ldg(p + 1);
        w[0] = w0.x; w[1] = w0.y; w[2] = w0.z; w[3] = w0.w;
        w[4] = w1.x; w[5] = w1.y; w[6] = w1.z; w[7] = w1.w;
        sA = sB = __half2float(__ldg((const __half *)m.p[1] + U));
    } else if (T == GT_IQ3_XXS) {
        uint2 idx = __ldg((const uint2 *)(m.p[0] + U * 8));
        uint32_t aux = __ldg((const uint32_t *)m.p[1] + U);
        float d = __half2float(__ldg((const __half *)m.p[2] + (U >> 3)));
#pragma unroll
        for (int l = 0; l < 4; l++) {
            uint32_t iw = l < 2 ? idx.x : idx.y;
            int sh = (l & 1) * 16;
            uint32_t g1 = grid[(iw >> sh) & 0xff], g2 = grid[(iw >> (sh + 8)) & 0xff];
            uint2 sm = signs[(aux >> (7 * l)) & 127];
            w[2 * l] = (int)__vsub4(g1 ^ sm.x, sm.x);
            w[2 * l + 1] = (int)__vsub4(g2 ^ sm.y, sm.y);
        }
        sA = sB = d * (float)(2 * (aux >> 28) + 1) * 0.25f;
    } else if (T == GT_IQ4_XS) {
        int4 q = __ldg((const int4 *)(m.p[0] + U * 16));
        int sc = (int)(int8_t)__ldg(m.p[1] + U);
        float d = __half2float(__ldg((const __half *)m.p[2] + (U >> 3)));
        const uint32_t t32[4] = {*(const uint32_t *)&c_kvalues_iq4nl[0], *(const uint32_t *)&c_kvalues_iq4nl[4],
                                 *(const uint32_t *)&c_kvalues_iq4nl[8], *(const uint32_t *)&c_kvalues_iq4nl[12]};
        int qq[4] = {q.x, q.y, q.z, q.w};
#pragma unroll
        for (int i = 0; i < 4; i++) {
            int2 v = iq4_lookup(qq[i], t32);
            w[i] = v.x;
            w[4 + i] = v.y;
        }
        sA = sB = d * (float)sc;
    } else if (T == GT_Q6_K) {
        int4 ql = __ldg((const int4 *)(m.p[0] + U * 16));
        uint2 qh = __ldg((const uint2 *)(m.p[1] + U * 8));
        short scs = __ldg((const short *)(m.p[2] + U * 2));
        float d = __half2float(__ldg((const __half *)m.p[3] + (U >> 3)));
        int qq[4] = {ql.x, ql.y, ql.z, ql.w};
#pragma unroll
        for (int i = 0; i < 4; i++) {
            int lo = qq[i] & 0x0F0F0F0F, hi = (qq[i] >> 4) & 0x0F0F0F0F;
            w[i] = (int)__vsub4(lo | (((qh.x >> (2 * i)) & 0x03030303) << 4), 0x20202020);
            w[4 + i] = (int)__vsub4(hi | (((qh.y >> (2 * i)) & 0x03030303) << 4), 0x20202020);
        }
        sA = d * (float)(int8_t)(scs & 0xff);
        sB = d * (float)(int8_t)(scs >> 8);
    } else if (T == GT_Q5_K) {
        int4 ql = __ldg((const int4 *)(m.p[0] + U * 16));
        uint32_t qh = __ldg((const uint32_t *)(m.p[1] + U * 4));
        uchar2 scm = __ldg((const uchar2 *)(m.p[2] + U * 2));
        __half2 dm = __ldg((const __half2 *)(m.p[3]) + (U >> 3));
        int qq[4] = {ql.x, ql.y, ql.z, ql.w};
#pragma unroll
        for (int i = 0; i < 4; i++) {
            w[i] = (qq[i] & 0x0F0F0F0F) | (((qh >> i) & 0x01010101) << 4);
            w[4 + i] = ((qq[i] >> 4) & 0x0F0F0F0F) | (((qh >> (4 + i)) & 0x01010101) << 4);
        }
        sA = sB = __low2float(dm) * (float)scm.x;
        mt = __high2float(dm) * (float)scm.y;
    }
}

// ---------------------------------------------------------------------------
// Multi-token matrix product: Y[t][row] (op)= W[row] . A[t] for a tile of
// tokens. Activations (Q8, per-token stride `cols`) are staged in shared
// memory; every weight unit is decoded once per token tile.
#define MM_TT 16          // tokens per tile
#define MM_RPB 64         // rows per block (each warp loops over rows; activations staged once)
struct MMArgs {
    MatDev m;
    const int8_t *aq;     // [ntok][cols]
    const float2 *ads;    // [ntok][cols/32]
    const int *tok_idx;   // optional: activation row of tile token i (gather); null = identity
    float *y;             // output
    int ldy;              // output row stride (per token)
    int ntok;
    int mode;             // 0 store, 1 accumulate, 2 atomicAdd scaled by w[t] into y[out_idx[t]]
    const float *tok_w;   // mode 2: per token weight
    const int *out_idx;   // mode 2: output row per token
};

template <int T, int LPR, int R>
__device__ void mm_tile(const MMArgs &a, int row, int sub, int t0, int nt, const int8_t *sq, const float2 *sds,
                        const uint32_t *grid, const uint2 *signs) {
    const int cols = a.m.cols, units = cols >> 5, half = cols >> 1;
    const size_t U0 = (size_t)row * units;
    float acc[R][MM_TT];
#pragma unroll
    for (int r = 0; r < R; r++)
#pragma unroll
        for (int i = 0; i < MM_TT; i++) acc[r][i] = 0.f;
    for (int u = sub; u < units; u += LPR) {
        int w[R][8];
        float sA[R], sB[R], mt[R];
#pragma unroll
        for (int r = 0; r < R; r++) decode_unit<T>(a.m, U0 + (size_t)r * units + u, w[r], sA[r], sB[r], mt[r], grid, signs);
#pragma unroll
        for (int i = 0; i < MM_TT; i++) {
            if (i < nt) {
                const int4 x0 = *(const int4 *)(sq + (size_t)i * cols + u * 16);
                const int4 x1 = *(const int4 *)(sq + (size_t)i * cols + half + u * 16);
                const float2 ds = sds[i * units + u];
#pragma unroll
                for (int r = 0; r < R; r++) {
                    int pa = __dp4a(w[r][0], x0.x, 0);
                    pa = __dp4a(w[r][1], x0.y, pa);
                    pa = __dp4a(w[r][2], x0.z, pa);
                    pa = __dp4a(w[r][3], x0.w, pa);
                    int pb = __dp4a(w[r][4], x1.x, 0);
                    pb = __dp4a(w[r][5], x1.y, pb);
                    pb = __dp4a(w[r][6], x1.z, pb);
                    pb = __dp4a(w[r][7], x1.w, pb);
                    acc[r][i] += ds.x * (sA[r] * (float)pa + sB[r] * (float)pb) - mt[r] * ds.y;
                }
            }
        }
    }
#pragma unroll
    for (int r = 0; r < R; r++)
#pragma unroll
        for (int i = 0; i < MM_TT; i++) {
#pragma unroll
            for (int o = LPR / 2; o > 0; o >>= 1) acc[r][i] += __shfl_xor_sync(0xffffffff, acc[r][i], o);
        }
    if (sub == 0) {
#pragma unroll
        for (int r = 0; r < R; r++)
            for (int i = 0; i < nt; i++) {
                const int t = t0 + i, rw = row + r;
                if (a.mode == 0) a.y[(size_t)t * a.ldy + rw] = acc[r][i];
                else if (a.mode == 1) a.y[(size_t)t * a.ldy + rw] += acc[r][i];
                else atomicAdd(&a.y[(size_t)a.out_idx[t] * a.ldy + rw], a.tok_w[t] * acc[r][i]);
            }
    }
}

// one block: rows block bx, token tile starting at t0 (8 rows for cols>=1024, 16 rows for cols=512)
__device__ void mm_block(const MMArgs &a, int bx, int t0, uint8_t *smem, uint32_t *grid, uint2 *signs) {
    const int nt = min(MM_TT, a.ntok - t0);
    if (nt <= 0) return;
    const int cols = a.m.cols, units = cols >> 5;
    int8_t *sq = (int8_t *)smem;
    float2 *sds = (float2 *)(smem + (size_t)MM_TT * cols);
    if (a.m.type == GT_IQ3_XXS) {
        for (int i = threadIdx.x; i < 256; i += blockDim.x) grid[i] = d_iq3_grid[i];
        for (int i = threadIdx.x; i < 128; i += blockDim.x) signs[i] = d_iq3_signs[i];
    }
    for (int i = 0; i < nt; i++) {
        const int src = a.tok_idx ? a.tok_idx[t0 + i] : t0 + i;
        const int4 *s4 = (const int4 *)(a.aq + (size_t)src * cols);
        int8_t *dt = sq + (size_t)i * cols;
        for (int k = threadIdx.x; k < cols / 16; k += blockDim.x) *(int4 *)(dt + (k & 1) * (cols >> 1) + (k >> 1) * 16) = s4[k];
        for (int k = threadIdx.x; k < units; k += blockDim.x) sds[i * units + k] = a.ads[(size_t)src * units + k];
    }
    __syncthreads();
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    if (cols >= 1024) {
        for (int rr = warp * 2; rr < MM_RPB; rr += 16) {
            const int row = bx * MM_RPB + rr;
            if (row >= a.m.rows) break; // rows are multiples of 2
            switch (a.m.type) {
            case GT_Q8_0: mm_tile<GT_Q8_0, 32, 2>(a, row, lane, t0, nt, sq, sds, grid, signs); break;
            case GT_IQ3_XXS: mm_tile<GT_IQ3_XXS, 32, 2>(a, row, lane, t0, nt, sq, sds, grid, signs); break;
            case GT_IQ4_XS: mm_tile<GT_IQ4_XS, 32, 2>(a, row, lane, t0, nt, sq, sds, grid, signs); break;
            case GT_Q6_K: mm_tile<GT_Q6_K, 32, 2>(a, row, lane, t0, nt, sq, sds, grid, signs); break;
            case GT_Q5_K: mm_tile<GT_Q5_K, 32, 2>(a, row, lane, t0, nt, sq, sds, grid, signs); break;
            }
        }
    } else {
        for (int rr = warp * 2 + (lane >> 4); rr < MM_RPB; rr += 16) {
            const int row = bx * MM_RPB + rr;
            if (row >= a.m.rows) break;
            const int sub = lane & 15;
            switch (a.m.type) {
            case GT_Q8_0: mm_tile<GT_Q8_0, 16, 1>(a, row, sub, t0, nt, sq, sds, grid, signs); break;
            case GT_IQ3_XXS: mm_tile<GT_IQ3_XXS, 16, 1>(a, row, sub, t0, nt, sq, sds, grid, signs); break;
            case GT_IQ4_XS: mm_tile<GT_IQ4_XS, 16, 1>(a, row, sub, t0, nt, sq, sds, grid, signs); break;
            case GT_Q6_K: mm_tile<GT_Q6_K, 16, 1>(a, row, sub, t0, nt, sq, sds, grid, signs); break;
            case GT_Q5_K: mm_tile<GT_Q5_K, 16, 1>(a, row, sub, t0, nt, sq, sds, grid, signs); break;
            }
        }
    }
}

__global__ void __launch_bounds__(256) k_mm(MMArgs a) {
    extern __shared__ __align__(16) uint8_t smem[];
    __shared__ uint32_t grid[256];
    __shared__ uint2 signs[128];
    mm_block(a, blockIdx.x, blockIdx.y * MM_TT, smem, grid, signs);
}

// grouped expert products for prefill. Jobs = experts with a list of (token,
// weight) pairs stored contiguously from pair0; tiles = (job, t0) pairs.
struct GJob {
    MatDev g, u, d;
    int pair0, n;
};
struct GTile {
    int job, t0;
};
struct GroupArgs {
    const GJob *jobs;
    const GTile *tiles;
    const int8_t *aq;      // phase 0: token activations [C][2048]
    const float2 *ads;
    const int *pair_tok;   // [P]
    const float *pair_w;   // [P]
    float *g, *u;          // phase 0 outputs [P][512]
    const int8_t *hq;      // phase 1: pair activations [P][512]
    const float2 *hds;
    float *x;              // phase 1: residual [C][2048] (atomic add)
};

// phase 0: grid (2 * FF / MM_RPB: gate + up row blocks, ntiles)
__global__ void __launch_bounds__(256) k_moe_gu_grouped(GroupArgs ga) {
    extern __shared__ __align__(16) uint8_t smem[];
    __shared__ uint32_t grid[256];
    __shared__ uint2 signs[128];
    const GTile tl = ga.tiles[blockIdx.y];
    const GJob &j = ga.jobs[tl.job];
    const bool up = blockIdx.x >= FF / MM_RPB;
    MMArgs a;
    a.m = up ? j.u : j.g;
    a.aq = ga.aq;
    a.ads = ga.ads;
    a.tok_idx = ga.pair_tok + j.pair0;
    a.y = (up ? ga.u : ga.g) + (size_t)j.pair0 * FF;
    a.ldy = FF;
    a.ntok = j.n;
    a.mode = 0;
    a.tok_w = nullptr;
    a.out_idx = nullptr;
    mm_block(a, up ? blockIdx.x - FF / MM_RPB : blockIdx.x, tl.t0, smem, grid, signs);
}

// phase 1: grid (HID / MM_RPB row blocks, ntiles)
__global__ void __launch_bounds__(256) k_moe_down_grouped(GroupArgs ga) {
    extern __shared__ __align__(16) uint8_t smem[];
    __shared__ uint32_t grid[256];
    __shared__ uint2 signs[128];
    const GTile tl = ga.tiles[blockIdx.y];
    const GJob &j = ga.jobs[tl.job];
    MMArgs a;
    a.m = j.d;
    a.aq = ga.hq + (size_t)j.pair0 * FF;
    a.ads = ga.hds + (size_t)j.pair0 * (FF / 32);
    a.tok_idx = nullptr;
    a.y = ga.x;
    a.ldy = HID;
    a.ntok = j.n;
    a.mode = 2;
    a.tok_w = ga.pair_w + j.pair0;
    a.out_idx = ga.pair_tok + j.pair0;
    mm_block(a, blockIdx.x, tl.t0, smem, grid, signs);
}

// fp32 matrix times fp32 activations: Y[t][row] = W[row] . X[t]; grid (rows, ceil(ntok/16))
__global__ void __launch_bounds__(256) k_mm_f32(const float *W, int cols, const float *X, int ntok, float *Y, int ldy) {
    const int row = blockIdx.x;
    const int t0 = blockIdx.y * 16;
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    __shared__ float part[8][16];
    float wv[8];
    const float *w = W + (size_t)row * cols;
    for (int k = 0; k < 8; k++) wv[k] = w[threadIdx.x + 256 * k];
    for (int i = 0; i < 16 && t0 + i < ntok; i++) {
        const float *x = X + (size_t)(t0 + i) * cols;
        float acc = 0;
        for (int k = 0; k < 8; k++) acc += wv[k] * x[threadIdx.x + 256 * k];
        acc = warp_sum(acc);
        if (lane == 0) part[warp][i] = acc;
    }
    __syncthreads();
    if (threadIdx.x < 16 && t0 + threadIdx.x < ntok) {
        float s = 0;
        for (int k = 0; k < 8; k++) s += part[k][threadIdx.x];
        Y[(size_t)(t0 + threadIdx.x) * ldy + row] = s;
    }
}

// per-token RMSNorm (cols 2048) + Q8 quantisation; block per token
__global__ void __launch_bounds__(256) k_norm_q8(const float *x, const float *w, float eps, float *xn, int8_t *q, float2 *ds) {
    __shared__ float sh[32];
    const int t = blockIdx.x, th = threadIdx.x, lane = th & 31;
    const float *xt = x + (size_t)t * HID;
    float v[8], ss = 0;
#pragma unroll
    for (int k = 0; k < 8; k++) { v[k] = xt[th + 256 * k]; ss += v[k] * v[k]; }
    ss = block_sum(ss, sh);
    const float r = rsqrtf(ss / HID + eps);
#pragma unroll
    for (int k = 0; k < 8; k++) {
        const int i = th + 256 * k;
        const float y = v[k] * r * w[i];
        if (xn) xn[(size_t)t * HID + i] = y;
        warp_quant_unit(y, q + (size_t)t * HID + (i - lane), ds + (size_t)t * (HID / 32) + (i >> 5), lane);
    }
}

// quantise rows of fp32 to Q8 (cols multiple of 32); grid (ntok), 256 threads
__global__ void __launch_bounds__(256) k_quant_rows(const float *x, int cols, int8_t *q, float2 *ds) {
    const int t = blockIdx.x, lane = threadIdx.x & 31;
    for (int i = threadIdx.x; i < cols; i += 256)
        warp_quant_unit(x[(size_t)t * cols + i], q + (size_t)t * cols + (i - lane), ds + (size_t)t * (cols / 32) + (i >> 5), lane);
}

// ---------------------------------------------------------------------------
// Gated DeltaNet over a chunk of tokens: one block per value head, the state
// lives in registers (each thread 8 rows x 4 columns... 512 threads x 32 floats).
struct DeltaSeqArgs {
    const float *qkv;      // [n][8192]
    const float *z;        // [n][4096]
    const float *ab;       // [n][64]
    const float *conv_w;
    float *conv_state;     // [2][3][8192]
    float *state;          // [32][128][128]
    const float *ssm_a, *dt_bias, *ssm_norm;
    float eps;
    int8_t *oq;            // [n][4096]
    float2 *ods;           // [n][128]
    int n, pos0;
};

__global__ void __launch_bounds__(512) k_deltanet_seq(DeltaSeqArgs a) {
    const int h = blockIdx.x, kh = h % 16, t = threadIdx.x, warp = t >> 5, lane = t & 31;
    __shared__ float sq[128], sk[128], sv[128], so[128], red[16];
    __shared__ float hist[3][384];
    // channel of this thread for the conv (t < 384)
    const int j = t >> 7, ci = t & 127;
    const int c = t < 384 ? (j == 0 ? kh * 128 + ci : j == 1 ? 2048 + kh * 128 + ci : 4096 + h * 128 + ci) : 0;
    const int par_in = a.pos0 & 1;
    float4 cw = make_float4(0, 0, 0, 0);
    if (t < 384) {
        const float *cs = a.conv_state + par_in * 3 * 8192;
        hist[0][t] = cs[c];
        hist[1][t] = cs[8192 + c];
        hist[2][t] = cs[16384 + c];
        cw = *(const float4 *)(a.conv_w + c * 4);
    }
    float *S = a.state + (size_t)h * 128 * 128;
    float4 s[8];
#pragma unroll
    for (int r = 0; r < 8; r++) s[r] = *(const float4 *)(S + (warp * 8 + r) * 128 + lane * 4);
    const float dtb = a.dt_bias[h], sa = a.ssm_a[h];
    __syncthreads();
    for (int ti = 0; ti < a.n; ti++) {
        float cv = 0.f;
        if (t < 384) {
            const float xi = a.qkv[(size_t)ti * 8192 + c];
            cv = silu(cw.x * hist[0][t] + cw.y * hist[1][t] + cw.z * hist[2][t] + cw.w * xi);
            hist[0][t] = hist[1][t];
            hist[1][t] = hist[2][t];
            hist[2][t] = xi;
        }
        float ss = warp_sum(cv * cv);
        if (lane == 0) red[warp] = ss;
        __syncthreads();
        if (t < 128) sq[t] = cv / fmaxf(sqrtf(red[0] + red[1] + red[2] + red[3]), a.eps) * rsqrtf(128.f);
        else if (t < 256) sk[t - 128] = cv / fmaxf(sqrtf(red[4] + red[5] + red[6] + red[7]), a.eps);
        else if (t < 384) sv[t - 256] = cv;
        __syncthreads();
        const float alpha = a.ab[(size_t)ti * 64 + h], braw = a.ab[(size_t)ti * 64 + 32 + h];
        const float spv = (alpha + dtb) > 20.f ? (alpha + dtb) : log1pf(__expf(alpha + dtb));
        const float decay = __expf(spv * sa);
        const float beta = sigmoidf_(braw);
        const float4 k4 = *(const float4 *)&sk[lane * 4];
        const float4 q4 = *(const float4 *)&sq[lane * 4];
        float dk[8], oq[8];
#pragma unroll
        for (int r = 0; r < 8; r++) {
            s[r].x *= decay; s[r].y *= decay; s[r].z *= decay; s[r].w *= decay;
            dk[r] = s[r].x * k4.x + s[r].y * k4.y + s[r].z * k4.z + s[r].w * k4.w;
        }
#pragma unroll
        for (int o = 16; o > 0; o >>= 1)
#pragma unroll
            for (int r = 0; r < 8; r++) dk[r] += __shfl_xor_sync(0xffffffff, dk[r], o);
#pragma unroll
        for (int r = 0; r < 8; r++) {
            const float u = (sv[warp * 8 + r] - dk[r]) * beta;
            s[r].x += k4.x * u; s[r].y += k4.y * u; s[r].z += k4.z * u; s[r].w += k4.w * u;
            oq[r] = s[r].x * q4.x + s[r].y * q4.y + s[r].z * q4.z + s[r].w * q4.w;
        }
#pragma unroll
        for (int o = 16; o > 0; o >>= 1)
#pragma unroll
            for (int r = 0; r < 8; r++) oq[r] += __shfl_xor_sync(0xffffffff, oq[r], o);
        if (lane < 8) {
            float v = oq[0];
#pragma unroll
            for (int r = 1; r < 8; r++) if (lane == r) v = oq[r];
            so[warp * 8 + lane] = v;
        }
        __syncthreads();
        if (t < 128) {
            const float o = so[t];
            const float s2 = warp_sum(o * o);
            if (lane == 0) red[8 + warp] = s2;
            asm volatile("bar.sync 1, 128;");
            const float ms = (red[8] + red[9] + red[10] + red[11]) / 128.f;
            const float y = o * rsqrtf(ms + a.eps) * a.ssm_norm[t] * silu(a.z[(size_t)ti * 4096 + h * 128 + t]);
            warp_quant_unit(y, a.oq + (size_t)ti * 4096 + h * 128 + warp * 32, a.ods + (size_t)ti * 128 + h * 4 + warp, lane);
        }
        __syncthreads();
    }
#pragma unroll
    for (int r = 0; r < 8; r++) *(float4 *)(S + (warp * 8 + r) * 128 + lane * 4) = s[r];
    // conv history for the next position (parity of pos0 + n)
    if (t < 384 && (j == 2 || h < 16)) {
        float *cs = a.conv_state + ((a.pos0 + a.n) & 1) * 3 * 8192;
        cs[c] = hist[0][t];
        cs[8192 + c] = hist[1][t];
        cs[16384 + c] = hist[2][t];
    }
}

// ---------------------------------------------------------------------------
// Full attention over a chunk. q in qkv buffer [n][8192] (per head q|gate),
// k/v [n][512]. prep: norm + rope + cache write; grid (n, 18)
struct AttnSeqArgs {
    float *q;
    const float *k, *v;
    int ldk;               // row stride of k/v buffers
    const float *q_norm, *k_norm;
    __half *kc, *vc;
    float eps, theta;
    int n, pos0;
    int8_t *oq;            // [n][4096]
    float2 *ods;           // [n][128]
};

__global__ void __launch_bounds__(256) k_attn_prep_seq(AttnSeqArgs a) {
    __shared__ float buf[256], sh[32];
    const int ti = blockIdx.x, b = blockIdx.y, t = threadIdx.x;
    const int pos = a.pos0 + ti;
    if (b < 16) {
        float *qp = a.q + (size_t)ti * 8192 + b * 512;
        const float v = qp[t];
        const float ss = block_sum(v * v, sh);
        buf[t] = v * rsqrtf(ss / 256.f + a.eps) * a.q_norm[t];
        __syncthreads();
        rope_neox_64(buf, pos, a.theta, t);
        __syncthreads();
        qp[t] = buf[t];
    } else {
        const int kv = b - 16;
        const float v = a.k[(size_t)ti * a.ldk + kv * 256 + t];
        const float ss = block_sum(v * v, sh);
        buf[t] = v * rsqrtf(ss / 256.f + a.eps) * a.k_norm[t];
        __syncthreads();
        rope_neox_64(buf, pos, a.theta, t);
        __syncthreads();
        const size_t off = ((size_t)pos * 2 + kv) * 256 + t;
        a.kc[off] = __float2half(buf[t]);
        a.vc[off] = __float2half(a.v[(size_t)ti * a.ldk + kv * 256 + t]);
    }
}

// causal attention: grid (16 heads, n queries); 256 threads (8 warps over keys)
__global__ void __launch_bounds__(256) k_attn_seq(AttnSeqArgs a) {
    const int h = blockIdx.x, ti = blockIdx.y;
    const int kv = h / 8;
    const int nk = a.pos0 + ti + 1;
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    float q[8];
    {
        const float4 *qp = (const float4 *)(a.q + (size_t)ti * 8192 + h * 512 + lane * 8);
        float4 x0 = qp[0], x1 = qp[1];
        const float sc = rsqrtf(256.f);
        q[0] = x0.x * sc; q[1] = x0.y * sc; q[2] = x0.z * sc; q[3] = x0.w * sc;
        q[4] = x1.x * sc; q[5] = x1.y * sc; q[6] = x1.z * sc; q[7] = x1.w * sc;
    }
    float m = -INFINITY, l = 0.f, acc[8] = {0, 0, 0, 0, 0, 0, 0, 0};
    for (int p = warp; p < nk; p += 8) {
        const uint4 kraw = *(const uint4 *)(a.kc + ((size_t)p * 2 + kv) * 256 + lane * 8);
        const __half2 *kh = (const __half2 *)&kraw;
        float s = 0;
#pragma unroll
        for (int i = 0; i < 4; i++) {
            float2 kf = __half22float2(kh[i]);
            s += q[2 * i] * kf.x + q[2 * i + 1] * kf.y;
        }
        s = warp_sum(s);
        const float mn = fmaxf(m, s);
        const float corr = __expf(m - mn), pw = __expf(s - mn);
        l = l * corr + pw;
        const uint4 vraw = *(const uint4 *)(a.vc + ((size_t)p * 2 + kv) * 256 + lane * 8);
        const __half2 *vh = (const __half2 *)&vraw;
#pragma unroll
        for (int i = 0; i < 4; i++) {
            float2 vf = __half22float2(vh[i]);
            acc[2 * i] = acc[2 * i] * corr + pw * vf.x;
            acc[2 * i + 1] = acc[2 * i + 1] * corr + pw * vf.y;
        }
        m = mn;
    }
    __shared__ float wm[8], wl[8], wacc[8][256];
    if (lane == 0) { wm[warp] = m; wl[warp] = l; }
#pragma unroll
    for (int i = 0; i < 8; i++) wacc[warp][lane * 8 + i] = acc[i];
    __syncthreads();
    const int t = threadIdx.x;
    float M = -INFINITY;
    for (int w = 0; w < 8; w++) M = fmaxf(M, wm[w]);
    float L = 0, A = 0;
    for (int w = 0; w < 8; w++) {
        if (wm[w] == -INFINITY) continue;
        const float cf = __expf(wm[w] - M);
        L += wl[w] * cf;
        A += wacc[w][t] * cf;
    }
    const float o = A / L;
    const float g = a.q[(size_t)ti * 8192 + h * 512 + 256 + t];
    const float y = o * sigmoidf_(g);
    warp_quant_unit(y, a.oq + (size_t)ti * 4096 + h * 256 + warp * 32, a.ods + (size_t)ti * 128 + h * 8 + warp, lane);
}

// ---------------------------------------------------------------------------
// Routing for a chunk: logits [n][257] -> top-8 per token (warp per token)
__global__ void k_topk_seq(const float *logits, int n, int16_t *ids, float *w, float *shw) {
    const int ti = blockIdx.x * 8 + (threadIdx.x >> 5), lane = threadIdx.x & 31;
    if (ti >= n) return;
    const float *lg = logits + (size_t)ti * 264;
    float vals[8];
    for (int k = 0; k < 8; k++) vals[k] = lg[lane * 8 + k];
    int sel[TOPK];
    float sell[TOPK];
    for (int it = 0; it < TOPK; it++) {
        float bv = -INFINITY;
        int bi = 0;
        for (int k = 0; k < 8; k++)
            if (vals[k] > bv) { bv = vals[k]; bi = lane * 8 + k; }
        for (int o = 16; o > 0; o >>= 1) {
            float ov = __shfl_xor_sync(0xffffffff, bv, o);
            int oi = __shfl_xor_sync(0xffffffff, bi, o);
            if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; }
        }
        sel[it] = bi;
        sell[it] = bv;
        if ((bi >> 3) == lane) vals[bi & 7] = -INFINITY;
    }
    if (lane == 0) {
        float tot = 0, wk[TOPK];
        for (int k = 0; k < TOPK; k++) { wk[k] = __expf(sell[k] - sell[0]); tot += wk[k]; }
        for (int k = 0; k < TOPK; k++) { ids[ti * TOPK + k] = (int16_t)sel[k]; w[ti * TOPK + k] = wk[k] / tot; }
        shw[ti] = sigmoidf_(lg[N_EXP]);
    }
}

// h = silu(g) * u for expert pairs, quantised; g/u [npairs][512]
__global__ void k_swiglu_q8(const float *g, const float *u, int npairs, int8_t *q, float2 *ds) {
    const int p = blockIdx.x, lane = threadIdx.x & 31;
    for (int i = threadIdx.x; i < FF; i += blockDim.x) {
        const float v = silu(g[(size_t)p * FF + i]) * u[(size_t)p * FF + i];
        warp_quant_unit(v, q + (size_t)p * FF + (i - lane), ds + (size_t)p * (FF / 32) + (i >> 5), lane);
    }
}

// x[tok] += add[i] (rows of 2048), for CPU expert results
__global__ void k_add_rows(float *x, const float *add, const int *tok, int n) {
    const int i = blockIdx.x;
    if (i >= n) return;
    for (int k = threadIdx.x; k < HID; k += blockDim.x) x[(size_t)tok[i] * HID + k] += add[(size_t)i * HID + k];
}

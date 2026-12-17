// CUDA kernels for single-token decode (sm_86).
#pragma once
#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <cstdint>
#include "mailbox.h"

#define GT_F32 0
#define GT_Q8_0 8
#define GT_Q5_K 13
#define GT_Q6_K 14
#define GT_IQ3_XXS 18
#define GT_IQ4_XS 23

#define HID 2048
#define N_EXP 256
#define TOPK 8
#define FF 512

struct MatDev {
    int type;
    int rows, cols;
    const uint8_t *p[4];
};

// Q8 activation: int8 per element, (scale, scale*sum) per 32-element unit
struct ActQ8 {
    int8_t *q;
    float2 *ds;
};

struct Ctrl {           // device-resident per-token control block
    uint32_t seq;
    int pos;
    int want_logits;
    unsigned long long best; // packed argmax
    unsigned int counter[8]; // last-block counters
};

struct Route {          // GPU-side routing of one layer
    int n_gpu;
    const uint8_t *base[TOPK]; // expert image (slot) on the GPU
    float w[TOPK];
    float sh_w;         // sigmoid(shared expert gate)
};

// ---------------------------------------------------------------------------
// codebook tables (filled from iq_tables.h by the host)
__device__ uint32_t d_iq3_grid[256];
// optional timeline (globaltimer ns): [layer][0]=router publish, [1]=down tail arrive, [2]=cpu result seen; [40][0]=begin, [40][1]=head done
__device__ unsigned long long d_tl[41][4];
__device__ __forceinline__ unsigned long long gtimer() {
    unsigned long long t;
    asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t));
    return t;
}
__device__ unsigned long long d_stamps[1024];
__device__ short d_trace[64][8]; // selected experts per layer of the last token (debug)
__device__ int d_skip;
__device__ unsigned long long d_prev_head, d_gap_sum, d_gap_n; // GPU idle time between tokens
__global__ void k_stamp(int i) { d_stamps[i] = gtimer(); }
__device__ uint2 d_iq3_signs[128];   // per 7-bit sign index: byte masks 0x00/0xFF for 8 weights
__constant__ int8_t c_kvalues_iq4nl[16];

__device__ __forceinline__ float warp_sum(float v) {
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffff, v, o);
    return v;
}
__device__ __forceinline__ float warp_max(float v) {
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) v = fmaxf(v, __shfl_xor_sync(0xffffffff, v, o));
    return v;
}
__device__ __forceinline__ int warp_sum_i(int v) {
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffff, v, o);
    return v;
}
__device__ __forceinline__ float silu(float x) { return x / (1.0f + __expf(-x)); }
__device__ __forceinline__ float sigmoidf_(float x) { return 1.0f / (1.0f + __expf(-x)); }

// block-wide sum (blockDim multiple of 32, <= 1024); sh must hold 32 floats
__device__ float block_sum(float v, float *sh) {
    v = warp_sum(v);
    int w = threadIdx.x >> 5, l = threadIdx.x & 31;
    __syncthreads();
    if (l == 0) sh[w] = v;
    __syncthreads();
    int nw = blockDim.x >> 5;
    v = (threadIdx.x < nw) ? sh[threadIdx.x] : 0.f;
    if (w == 0) v = warp_sum(v);
    if (threadIdx.x == 0) sh[0] = v;
    __syncthreads();
    v = sh[0];
    __syncthreads();
    return v;
}

// quantise 32 consecutive values held one per lane by a warp
__device__ __forceinline__ void warp_quant_unit(float x, int8_t *q, float2 *ds, int lane) {
    float amax = warp_max(fabsf(x));
    float d = amax / 127.f;
    int qi = amax == 0.f ? 0 : __float2int_rn(x / d);
    q[lane] = (int8_t)qi;
    int s = warp_sum_i(qi);
    if (lane == 0) *ds = make_float2(d, d * (float)s);
}

// ---------------------------------------------------------------------------
// table lookup of 8 IQ4 nibbles (llama.cpp's get_int_from_table_16 technique)
__device__ __forceinline__ int2 iq4_lookup(int q4, const uint32_t *t32) {
    uint32_t tmp[2];
    const uint32_t sel = 0x32103210 | ((q4 & 0x88888888) >> 1);
#pragma unroll
    for (int i = 0; i < 2; i++) {
        const uint32_t sh = 16 * i;
        const uint32_t lo = __byte_perm(t32[0], t32[1], q4 >> sh);
        const uint32_t hi = __byte_perm(t32[2], t32[3], q4 >> sh);
        tmp[i] = __byte_perm(lo, hi, sel >> sh);
    }
    return make_int2(__byte_perm(tmp[0], tmp[1], 0x6420), __byte_perm(tmp[0], tmp[1], 0x7531));
}

// dot of 32-weight unit U of matrix m with activation ints a[8] (scale da, da*sum sa)
template <int T>
__device__ __forceinline__ float dot_unit(const MatDev &m, size_t U, const int *a, float da, float sa,
                                          const uint32_t *grid, const uint2 *signs) {
    if (T == GT_Q8_0) {
        const int4 *w = (const int4 *)(m.p[0] + U * 32);
        int4 w0 = __ldg(w), w1 = __ldg(w + 1);
        int s = __dp4a(w0.x, a[0], 0);
        s = __dp4a(w0.y, a[1], s);
        s = __dp4a(w0.z, a[2], s);
        s = __dp4a(w0.w, a[3], s);
        s = __dp4a(w1.x, a[4], s);
        s = __dp4a(w1.y, a[5], s);
        s = __dp4a(w1.z, a[6], s);
        s = __dp4a(w1.w, a[7], s);
        float d = __half2float(__ldg((const __half *)m.p[1] + U));
        return d * da * (float)s;
    } else if (T == GT_IQ3_XXS) {
        uint2 idx = __ldg((const uint2 *)(m.p[0] + U * 8));
        uint32_t aux = __ldg((const uint32_t *)m.p[1] + U);
        float d = __half2float(__ldg((const __half *)m.p[2] + (U >> 3)));
        int s = 0;
#pragma unroll
        for (int l = 0; l < 4; l++) {
            uint32_t iw = l < 2 ? idx.x : idx.y;
            int sh = (l & 1) * 16;
            uint32_t g1 = grid[(iw >> sh) & 0xff];
            uint32_t g2 = grid[(iw >> (sh + 8)) & 0xff];
            uint2 sm = signs[(aux >> (7 * l)) & 127];
            int v1 = (int)__vsub4(g1 ^ sm.x, sm.x);
            int v2 = (int)__vsub4(g2 ^ sm.y, sm.y);
            s = __dp4a(v1, a[2 * l], s);
            s = __dp4a(v2, a[2 * l + 1], s);
        }
        return d * (float)(2 * (aux >> 28) + 1) * 0.25f * da * (float)s;
    } else if (T == GT_IQ4_XS) {
        int4 q = __ldg((const int4 *)(m.p[0] + U * 16));
        int sc = (int)(int8_t)__ldg(m.p[1] + U);
        float d = __half2float(__ldg((const __half *)m.p[2] + (U >> 3)));
        const uint32_t t32[4] = {*(const uint32_t *)&c_kvalues_iq4nl[0], *(const uint32_t *)&c_kvalues_iq4nl[4],
                                 *(const uint32_t *)&c_kvalues_iq4nl[8], *(const uint32_t *)&c_kvalues_iq4nl[12]};
        int qq[4] = {q.x, q.y, q.z, q.w};
        int s = 0;
#pragma unroll
        for (int i = 0; i < 4; i++) {
            int2 v = iq4_lookup(qq[i], t32);
            s = __dp4a(v.x, a[i], s);
            s = __dp4a(v.y, a[4 + i], s);
        }
        return d * (float)sc * da * (float)s;
    } else if (T == GT_Q6_K) {
        int4 ql = __ldg((const int4 *)(m.p[0] + U * 16));
        uint2 qh = __ldg((const uint2 *)(m.p[1] + U * 8));
        short scs = __ldg((const short *)(m.p[2] + U * 2));
        float d = __half2float(__ldg((const __half *)m.p[3] + (U >> 3)));
        int qq[4] = {ql.x, ql.y, ql.z, ql.w};
        int s0 = 0, s1 = 0;
#pragma unroll
        for (int i = 0; i < 4; i++) {
            int lo = qq[i] & 0x0F0F0F0F, hi = (qq[i] >> 4) & 0x0F0F0F0F;
            int hl = ((qh.x >> (2 * i)) & 0x03030303) << 4;
            int hh = ((qh.y >> (2 * i)) & 0x03030303) << 4;
            s0 = __dp4a((int)__vsub4(lo | hl, 0x20202020), a[i], s0);
            s1 = __dp4a((int)__vsub4(hi | hh, 0x20202020), a[4 + i], s1);
        }
        int sc0 = (int)(int8_t)(scs & 0xff), sc1 = (int)(int8_t)(scs >> 8);
        return d * da * (float)(sc0 * s0 + sc1 * s1);
    } else if (T == GT_Q5_K) {
        int4 ql = __ldg((const int4 *)(m.p[0] + U * 16));
        uint32_t qh = __ldg((const uint32_t *)(m.p[1] + U * 4));
        uchar2 scm = __ldg((const uchar2 *)(m.p[2] + U * 2));
        __half2 dm = __ldg((const __half2 *)(m.p[3]) + (U >> 3));
        int qq[4] = {ql.x, ql.y, ql.z, ql.w};
        int s = 0;
#pragma unroll
        for (int i = 0; i < 4; i++) {
            int lo = qq[i] & 0x0F0F0F0F, hi = (qq[i] >> 4) & 0x0F0F0F0F;
            lo |= ((qh >> i) & 0x01010101) << 4;
            hi |= ((qh >> (4 + i)) & 0x01010101) << 4;
            s = __dp4a(lo, a[i], s);
            s = __dp4a(hi, a[4 + i], s);
        }
        return __low2float(dm) * (float)scm.x * da * (float)s - __high2float(dm) * (float)scm.y * sa;
    }
    return 0.f;
}

__device__ __forceinline__ void load_act(const ActQ8 &act, int u, int *a, float &da, float &sa) {
    const int4 *p = (const int4 *)(act.q + u * 32);
    int4 x0 = p[0], x1 = p[1];
    a[0] = x0.x; a[1] = x0.y; a[2] = x0.z; a[3] = x0.w;
    a[4] = x1.x; a[5] = x1.y; a[6] = x1.z; a[7] = x1.w;
    float2 ds = act.ds[u];
    da = ds.x;
    sa = ds.y;
}

// Row dot product computed by a group of LPR lanes (LPR = lanes per row).
// Returns the full sum in every lane of the group.
template <int T, int LPR>
__device__ __forceinline__ float row_dot(const MatDev &m, int row, const ActQ8 &act, int sub,
                                         const uint32_t *grid, const uint2 *signs) {
    const int units = m.cols >> 5;
    const size_t U0 = (size_t)row * units;
    float acc = 0.f;
    for (int u = sub; u < units; u += LPR) {
        int a[8];
        float da, sa;
        load_act(act, u, a, da, sa);
        acc += dot_unit<T>(m, U0 + u, a, da, sa, grid, signs);
    }
#pragma unroll
    for (int o = LPR / 2; o > 0; o >>= 1) acc += __shfl_xor_sync(0xffffffff, acc, o);
    return acc;
}

// fp32 matrix row dot with fp32 activations (cols multiple of 128), full warp
__device__ __forceinline__ float row_dot_f32(const MatDev &m, int row, const float *x, int lane) {
    const float4 *w = (const float4 *)(m.p[0]) + (size_t)row * (m.cols >> 2);
    const float4 *xv = (const float4 *)x;
    float acc = 0.f;
    for (int c = lane; c < (m.cols >> 2); c += 32) {
        float4 a = __ldg(w + c), b = xv[c];
        acc += a.x * b.x + a.y * b.y + a.z * b.z + a.w * b.w;
    }
    return warp_sum(acc);
}

__device__ __forceinline__ void load_tables(uint32_t *grid, uint2 *signs) {
    for (int i = threadIdx.x; i < 256; i += blockDim.x) grid[i] = d_iq3_grid[i];
    for (int i = threadIdx.x; i < 128; i += blockDim.x) signs[i] = d_iq3_signs[i];
    __syncthreads();
}

// Dispatch row dot by runtime type (uniform per warp). LPR derived from cols:
// cols >= 1024 -> 32 lanes per row, 512 -> 16 lanes (2 rows per warp).
template <int LPR>
__device__ __forceinline__ float row_dot_any(const MatDev &m, int row, const ActQ8 &act, int sub, const uint32_t *grid,
                                             const uint2 *signs) {
    switch (m.type) {
    case GT_Q8_0: return row_dot<GT_Q8_0, LPR>(m, row, act, sub, grid, signs);
    case GT_IQ3_XXS: return row_dot<GT_IQ3_XXS, LPR>(m, row, act, sub, grid, signs);
    case GT_IQ4_XS: return row_dot<GT_IQ4_XS, LPR>(m, row, act, sub, grid, signs);
    case GT_Q6_K: return row_dot<GT_Q6_K, LPR>(m, row, act, sub, grid, signs);
    case GT_Q5_K: return row_dot<GT_Q5_K, LPR>(m, row, act, sub, grid, signs);
    }
    return 0.f;
}

// ---------------------------------------------------------------------------
// Generic multi-segment GEMV (all segments share one input vector).
#define GEMV_MAX_SEG 4
#define GEMV_WARPS 8
struct GemvSeg {
    MatDev m;
    float *out;
    int accumulate;   // out += result
    int nblocks;
};
struct GemvJob {
    GemvSeg seg[GEMV_MAX_SEG];
    int nseg;
    ActQ8 act;
    const float *xf;  // fp32 activation (for F32 matrices)
    int has_iq3;
};

__device__ __forceinline__ int gemv_find_seg(const GemvJob &job, int b, int &b0) {
    int s = 0;
    b0 = 0;
    while (s < job.nseg - 1 && b >= b0 + job.seg[s].nblocks) { b0 += job.seg[s].nblocks; s++; }
    return s;
}

// rows per block: GEMV_WARPS rows for cols>=1024 (one warp per row)
__device__ void gemv_block(const GemvJob &job, int bid, uint32_t *grid, uint2 *signs) {
    int b0;
    int s = gemv_find_seg(job, bid, b0);
    const GemvSeg &sg = job.seg[s];
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    if (sg.m.type == GT_F32) {
        // one row per block: 256 threads x 8 floats (cols == 2048)
        __shared__ float red[8];
        const int row = bid - b0;
        const float4 *w = (const float4 *)(sg.m.p[0]) + (size_t)row * (sg.m.cols >> 2);
        const float4 *xv = (const float4 *)job.xf;
        float acc = 0.f;
        for (int c = threadIdx.x; c < (sg.m.cols >> 2); c += 256) {
            float4 a = __ldg(w + c), b = xv[c];
            acc += a.x * b.x + a.y * b.y + a.z * b.z + a.w * b.w;
        }
        acc = warp_sum(acc);
        if (lane == 0) red[warp] = acc;
        __syncthreads();
        if (threadIdx.x == 0) {
            float v = 0;
            for (int i = 0; i < 8; i++) v += red[i];
            if (sg.accumulate) sg.out[row] += v;
            else sg.out[row] = v;
        }
        return;
    }
    const int row = (bid - b0) * GEMV_WARPS + warp;
    if (row >= sg.m.rows) return;
    float v = row_dot_any<32>(sg.m, row, job.act, lane, grid, signs);
    if (lane == 0) {
        if (sg.accumulate) sg.out[row] += v;
        else sg.out[row] = v;
    }
}

__global__ void __launch_bounds__(256) k_gemv(GemvJob job) {
    if (d_skip) return;
    __shared__ uint32_t grid[256];
    __shared__ uint2 signs[128];
    if (job.has_iq3) load_tables(grid, signs);
    gemv_block(job, blockIdx.x, grid, signs);
}

// ---------------------------------------------------------------------------
// RMSNorm of a 2048 vector + Q8 quantisation (single block of 1024 threads,
// 2 elements per thread). Optionally adds `add` vectors into x first.
__device__ void norm_quant_2048(float *x, const float *w, float eps, float *xn, ActQ8 act, float *sh) {
    const int t = threadIdx.x;
    float v0 = x[t], v1 = x[t + 1024];
    float ss = block_sum(v0 * v0 + v1 * v1, sh);
    float r = rsqrtf(ss / HID + eps);
    float y0 = v0 * r * w[t], y1 = v1 * r * w[t + 1024];
    xn[t] = y0;
    xn[t + 1024] = y1;
    const int lane = t & 31;
    warp_quant_unit(y0, act.q + (t - lane), act.ds + (t >> 5), lane);
    warp_quant_unit(y1, act.q + 1024 + (t - lane), act.ds + ((t + 1024) >> 5), lane);
}

// first kernel of a token: wait for the token from the host, load embedding,
// norm for layer 0.
__global__ void __launch_bounds__(1024) k_begin(Mailbox *mb, Ctrl *ctrl, float *x, const float *norm_w, float eps,
                                                float *xn, ActQ8 act) {
    __shared__ float sh[32];
    __shared__ uint32_t s_seq;
    __shared__ int s_skip;
    if (threadIdx.x == 0) {
        uint32_t want = ctrl->seq + 1;
        while (*(volatile uint32_t *)&mb->tok_flag.v != want) {}
        __threadfence_system();
        s_seq = want;
        s_skip = *(volatile int *)&mb->skip;
        unsigned long long now = gtimer();
        if (!s_skip && d_prev_head && now - d_prev_head < 50000000ull) { d_gap_sum += now - d_prev_head; d_gap_n++; }
        d_tl[40][0] = gtimer();
    }
    __syncthreads();
    if (s_skip) { // cancelled pre-launch: consume the sequence number, run nothing
        if (threadIdx.x == 0) { ctrl->seq = s_seq; d_skip = 1; }
        return;
    }
    if (threadIdx.x == 0) d_skip = 0;
    const int t = threadIdx.x;
    volatile float *emb = mb->emb;
    x[t] = emb[t];
    x[t + 1024] = emb[t + 1024];
    __syncthreads();
    if (t == 0) {
        ctrl->seq = s_seq;
        ctrl->pos = *(volatile int *)&mb->tok_pos;
        ctrl->want_logits = *(volatile int *)&mb->want_logits;
        ctrl->best = 0ull;
    }
    norm_quant_2048(x, norm_w, eps, xn, act, sh);
}

// ---------------------------------------------------------------------------
// Router: logits = Wr . xn (256 rows, fp32) and the shared-expert gate.
// The last block does softmax/top-8, splits experts into GPU and CPU sets,
// publishes the CPU part to the host and the GPU part to `route`.
struct RouterArgs {
    const float *w_router;   // [256][2048]
    const float *w_shgate;   // [2048]
    // post-attention RMSNorm is computed here (redundantly per block) from the
    // residual x; block 0 also publishes xn (device, host mailbox) and its Q8 form
    const float *x;
    const float *norm_w;
    float eps;
    float *xn;
    ActQ8 act;
    float *logits;           // [257]
    const volatile int16_t *slot_of;  // [256] GPU slot or -1 (mapped host memory)
    Route *route;
    Mailbox *mb;
    Ctrl *ctrl;
    int layer;
    unsigned int *counts;    // [256] usage counters for this layer
    // slot index -> address: static slots, then dynamic (cache) slots
    const uint8_t *static_base;
    size_t slot_bytes;
    const uint8_t *dyn_base;
    size_t dyn_stride;
    int n_static;
};

__global__ void __launch_bounds__(256) k_router(RouterArgs ra) {
    if (d_skip) return;
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, t = threadIdx.x;
    const int row = blockIdx.x; // 257 blocks: 256 experts + shared-expert gate
    __shared__ bool last;
    __shared__ float red[8];
    {
        const float *w = row < N_EXP ? ra.w_router + (size_t)row * HID : ra.w_shgate;
        const float4 *w4 = (const float4 *)w, *x4 = (const float4 *)ra.x, *n4 = (const float4 *)ra.norm_w;
        float4 a0 = __ldg(w4 + t), a1 = __ldg(w4 + t + 256);
        float4 b0 = x4[t], b1 = x4[t + 256];
        float ss = b0.x * b0.x + b0.y * b0.y + b0.z * b0.z + b0.w * b0.w + b1.x * b1.x + b1.y * b1.y + b1.z * b1.z + b1.w * b1.w;
        ss = warp_sum(ss);
        if (lane == 0) red[warp] = ss;
        __syncthreads();
        ss = 0;
        for (int i = 0; i < 8; i++) ss += red[i];
        __syncthreads();
        const float rs = rsqrtf(ss / HID + ra.eps);
        const float4 g0 = __ldg(n4 + t), g1 = __ldg(n4 + t + 256);
        b0.x *= rs * g0.x; b0.y *= rs * g0.y; b0.z *= rs * g0.z; b0.w *= rs * g0.w;
        b1.x *= rs * g1.x; b1.y *= rs * g1.y; b1.z *= rs * g1.z; b1.w *= rs * g1.w;
        if (row == 0) {
            // publish xn: device copy, Q8 activation for the GPU experts, host copy for the CPU
            ((float4 *)ra.xn)[t] = b0;
            ((float4 *)ra.xn)[t + 256] = b1;
            ((float4 *)ra.mb->xn)[t] = b0;
            ((float4 *)ra.mb->xn)[t + 256] = b1;
            const float vv[8] = {b0.x, b0.y, b0.z, b0.w, b1.x, b1.y, b1.z, b1.w};
#pragma unroll
            for (int k = 0; k < 8; k++) {
                // element index: k<4 -> 4t+k, else 1024 + 4t + (k-4); unit-wise quantisation needs
                // 32 consecutive elements -> use a warp-level pass over shared memory instead
                (void)vv;
            }
        }
        float acc = a0.x * b0.x + a0.y * b0.y + a0.z * b0.z + a0.w * b0.w + a1.x * b1.x + a1.y * b1.y + a1.z * b1.z + a1.w * b1.w;
        acc = warp_sum(acc);
        if (lane == 0) red[warp] = acc;
        __syncthreads();
        if (row == 0) {
            // Q8 activation for the GPU experts: 2048 values, 8 per thread, unit-major
            __threadfence_block();
#pragma unroll
            for (int k = 0; k < 8; k++) {
                const int i = 256 * k + t;
                const float v = ra.xn[i];
                warp_quant_unit(v, ra.act.q + (i - lane), ra.act.ds + (i >> 5), lane);
            }
            __threadfence_system();
            __syncthreads();
        }
        if (t == 0) {
            float v = 0;
            for (int i = 0; i < 8; i++) v += red[i];
            ra.logits[row] = v;
            __threadfence();
            unsigned int c = atomicAdd(&ra.ctrl->counter[0], 1);
            last = (c == gridDim.x - 1);
        }
        __syncthreads();
    }
    if (!last) return;
    __threadfence();
    // top-8 of the logits (softmax is monotonic; renormalised weights over the
    // selected experts only need exp(l - lmax)), warp 0 only
    if (warp != 0) return;
    float vals[8];
    for (int k = 0; k < 8; k++) vals[k] = ((volatile float *)ra.logits)[lane * 8 + k];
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
    // slot lookups in mapped host memory: one PCIe read per lane, in parallel
    int my_slot = -1;
    if (lane < TOPK) {
        int e = sel[0];
#pragma unroll
        for (int k = 1; k < TOPK; k++) if (lane == k) e = sel[k];
        my_slot = ra.slot_of[e];
    }
    int slots[TOPK];
#pragma unroll
    for (int k = 0; k < TOPK; k++) slots[k] = __shfl_sync(0xffffffff, my_slot, k);
    if (lane == 0) {
        float wk[TOPK], tot = 0;
        for (int k = 0; k < TOPK; k++) { wk[k] = __expf(sell[k] - sell[0]); tot += wk[k]; }
        int ng = 0, nc = 0;
        Mailbox *mb = ra.mb;
        int cids[TOPK];
        float cw[TOPK];
        const int par = ra.ctrl->seq & 1;
        for (int k = 0; k < TOPK; k++) {
            int e = sel[k];
            float w = wk[k] / tot;
            d_trace[ra.layer][k] = (short)e;
            mb->sel[par][ra.layer][k] = (int16_t)e;
            atomicAdd(&ra.counts[e], 1u);
            int sl = slots[k];
            if (sl >= 0) {
                ra.route->base[ng] = sl < ra.n_static ? ra.static_base + (size_t)sl * ra.slot_bytes
                                                      : ra.dyn_base + (size_t)(sl - ra.n_static) * ra.dyn_stride;
                ra.route->w[ng] = w;
                ng++;
            }
            else { cids[nc] = e; cw[nc] = w; nc++; }
        }
        // CPU first: it is on the critical path
        for (int k = 0; k < nc; k++) { mb->cpu_ids[k] = cids[k]; mb->cpu_w[k] = cw[k]; }
        mb->n_cpu = nc;
        if (nc > 0) {
            __threadfence_system();
            mb->route_flag.v = (ra.ctrl->seq << 8) | (uint32_t)ra.layer;
        }
        ra.route->n_gpu = ng;
        ra.route->sh_w = sigmoidf_(((volatile float *)ra.logits)[N_EXP]);
        ra.ctrl->counter[0] = 0;
        d_tl[ra.layer][0] = gtimer();
    }
}

// ---------------------------------------------------------------------------
// GPU experts: gate/up for the GPU-resident routed experts (+ shared expert
// as expert index TOPK). One block = 32 rows of one expert; output h quantised.
struct MoeArgs {
    const Route *route;
    MatDev gate, up, down;    // plane pointers relative to a slot base (p = offsets)
    MatDev sh_gate, sh_up, sh_down; // shared expert (absolute)
    ActQ8 act;                // input (post-attention norm)
    ActQ8 hq[TOPK + 1];       // per expert intermediate (512)
    float *out;               // [2048] GPU MoE output
    int has_iq3;
};

__device__ __forceinline__ MatDev slot_mat(const MatDev &rel, const uint8_t *base) {
    MatDev m = rel;
    for (int i = 0; i < 4; i++) m.p[i] = base + (size_t)rel.p[i];
    return m;
}

__global__ void __launch_bounds__(256) k_moe_gate_up(MoeArgs a) {
    if (d_skip) return;
    __shared__ uint32_t grid[256];
    __shared__ uint2 signs[128];
    const int e = blockIdx.x / (FF / 32);
    const int rb = blockIdx.x % (FF / 32);
    const int ng = a.route->n_gpu;
    if (e != TOPK && e >= ng) return;
    if (a.has_iq3) load_tables(grid, signs);
    MatDev g, u;
    if (e == TOPK) { g = a.sh_gate; u = a.sh_up; }
    else {
        const uint8_t *base = a.route->base[e];
        g = slot_mat(a.gate, base);
        u = slot_mat(a.up, base);
    }
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    __shared__ float hs[32];
    // each warp: 4 rows
    for (int k = 0; k < 4; k++) {
        int r = rb * 32 + warp * 4 + k;
        float gv = row_dot_any<32>(g, r, a.act, lane, grid, signs);
        float uv = row_dot_any<32>(u, r, a.act, lane, grid, signs);
        if (lane == 0) hs[warp * 4 + k] = silu(gv) * uv;
    }
    __syncthreads();
    if (warp == 0) {
        float v = hs[lane];
        warp_quant_unit(v, a.hq[e].q + rb * 32, a.hq[e].ds + rb, lane);
    }
}

// down projection over all GPU experts + shared expert; last block waits for
// the CPU experts, adds everything into x and computes the next layer's
// input norm.
struct DownTail {
    Mailbox *mb;
    Ctrl *ctrl;
    float *x;
    const float *next_norm;
    float eps;
    float *xn;
    ActQ8 act_next;
    int layer;
    int *n_gpu_stat;   // accumulates GPU expert count (stats)
};

__global__ void __launch_bounds__(256) k_moe_down(MoeArgs a, DownTail t) {
    if (d_skip) return;
    __shared__ uint32_t grid[256];
    __shared__ uint2 signs[128];
    __shared__ bool last;
    if (a.has_iq3) load_tables(grid, signs);
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int half = lane >> 4, sub = lane & 15;
    const int row = blockIdx.x * 16 + warp * 2 + half; // 128 blocks x 16 rows
    const int ng = a.route->n_gpu;
    float acc = 0.f;
    for (int e = 0; e < ng; e++) {
        const uint8_t *base = a.route->base[e];
        MatDev d = slot_mat(a.down, base);
        acc += a.route->w[e] * row_dot_any<16>(d, row, a.hq[e], sub, grid, signs);
    }
    acc += a.route->sh_w * row_dot_any<16>(a.sh_down, row, a.hq[TOPK], sub, grid, signs);
    if (sub == 0) a.out[row] = acc;
    __threadfence();
    __syncthreads();
    if (threadIdx.x == 0) {
        unsigned int c = atomicAdd(&t.ctrl->counter[1], 1);
        last = (c == gridDim.x - 1);
    }
    __syncthreads();
    if (!last) return;
    __threadfence();
    __shared__ int ncpu;
    if (threadIdx.x == 0) {
        ncpu = *(volatile int *)&t.mb->n_cpu;
        d_tl[t.layer][1] = gtimer();
        if (ncpu > 0) {
            uint32_t want = (t.ctrl->seq << 8) | (uint32_t)t.layer;
            while (*(volatile uint32_t *)&t.mb->moe_flag.v != want) {}
            __threadfence_system();
        }
        t.ctrl->counter[1] = 0;
        d_tl[t.layer][2] = gtimer();
        d_tl[t.layer][3] = ncpu;
    }
    __syncthreads();
    __shared__ float sh[32];
    const int th = threadIdx.x;
    float v[8];
    float ss = 0;
    volatile float *cpu = t.mb->cpu_out;
    volatile float *gout = a.out;
#pragma unroll
    for (int k = 0; k < 8; k++) {
        int i = th + 256 * k;
        float val = t.x[i] + gout[i];
        if (ncpu > 0) val += cpu[i];
        t.x[i] = val;
        v[k] = val;
        ss += val * val;
    }
    ss = block_sum(ss, sh);
    float r = rsqrtf(ss / HID + t.eps);
#pragma unroll
    for (int k = 0; k < 8; k++) {
        int i = th + 256 * k;
        float y = v[k] * r * t.next_norm[i];
        t.xn[i] = y;
        warp_quant_unit(y, t.act_next.q + (i - lane), t.act_next.ds + (i >> 5), lane);
    }
}

// ---------------------------------------------------------------------------
// Gated DeltaNet (one block per value head, 128 threads).
struct DeltaArgs {
    const float *qkv;      // [8192] projection (pre-conv)
    const float *z;        // [4096]
    const float *ab;       // [64]: alpha[32], beta[32]
    const float *conv_w;   // [8192][4]
    float *conv_state;     // [2][3][8192] (ping-pong by token parity)
    float *state;          // [32][128][128]
    const float *ssm_a;    // [32]
    const float *dt_bias;  // [32]
    const float *ssm_norm; // [128]
    float eps;
    ActQ8 out;             // [4096] quantised gated-norm output
    const Ctrl *ctrl;
};

__global__ void __launch_bounds__(512) k_deltanet(DeltaArgs a) {
    if (d_skip) return;
    const int h = blockIdx.x;      // value head 0..31
    const int kh = h % 16;         // key head (ggml repeat semantics)
    const int t = threadIdx.x;     // 0..511
    const int warp = t >> 5, lane = t & 31;
    __shared__ float sq[128], sk[128], sv[128], so[128], red[16];
    const int par = a.ctrl->pos & 1;
    const float *cs_in = a.conv_state + par * 3 * 8192;
    float *cs_out = a.conv_state + (1 - par) * 3 * 8192;
    // causal conv + silu: threads 0..127 q, 128..255 k, 256..383 v
    float cv = 0.f;
    if (t < 384) {
        const int j = t >> 7, i = t & 127;
        const int c = j == 0 ? kh * 128 + i : j == 1 ? 2048 + kh * 128 + i : 4096 + h * 128 + i;
        float4 w = *(const float4 *)(a.conv_w + c * 4);
        float h0 = cs_in[c], h1 = cs_in[8192 + c], h2 = cs_in[16384 + c], xi = a.qkv[c];
        cv = silu(w.x * h0 + w.y * h1 + w.z * h2 + w.w * xi);
        if (j == 2 || h < 16) {
            cs_out[c] = h1;
            cs_out[8192 + c] = h2;
            cs_out[16384 + c] = xi;
        }
    }
    // l2 norms of q (warps 0-3) and k (warps 4-7)
    float ss = warp_sum(cv * cv);
    if (lane == 0) red[warp] = ss;
    __syncthreads();
    if (t < 128) {
        float qs = red[0] + red[1] + red[2] + red[3];
        sq[t] = cv / fmaxf(sqrtf(qs), a.eps) * rsqrtf(128.f);
    } else if (t < 256) {
        float ks = red[4] + red[5] + red[6] + red[7];
        sk[t - 128] = cv / fmaxf(sqrtf(ks), a.eps);
    } else if (t < 384) {
        sv[t - 256] = cv;
    }
    __syncthreads();
    const float alpha = a.ab[h], braw = a.ab[32 + h];
    const float sp = (alpha + a.dt_bias[h]) > 20.f ? (alpha + a.dt_bias[h]) : log1pf(__expf(alpha + a.dt_bias[h]));
    const float decay = __expf(sp * a.ssm_a[h]);
    const float beta = sigmoidf_(braw);
    // recurrence: warp w handles rows j = 8w .. 8w+7; lane holds i = 4*lane .. +3
    float *S = a.state + (size_t)h * 128 * 128;
    const float4 k4 = *(const float4 *)&sk[lane * 4];
    const float4 q4 = *(const float4 *)&sq[lane * 4];
    float4 s[8];
#pragma unroll
    for (int r = 0; r < 8; r++) s[r] = *(const float4 *)(S + (warp * 8 + r) * 128 + lane * 4);
    float dk[8];
#pragma unroll
    for (int r = 0; r < 8; r++) {
        s[r].x *= decay; s[r].y *= decay; s[r].z *= decay; s[r].w *= decay;
        dk[r] = s[r].x * k4.x + s[r].y * k4.y + s[r].z * k4.z + s[r].w * k4.w;
    }
#pragma unroll
    for (int o = 16; o > 0; o >>= 1)
#pragma unroll
        for (int r = 0; r < 8; r++) dk[r] += __shfl_xor_sync(0xffffffff, dk[r], o);
    float oq[8];
#pragma unroll
    for (int r = 0; r < 8; r++) {
        const float u = (sv[warp * 8 + r] - dk[r]) * beta;
        s[r].x += k4.x * u; s[r].y += k4.y * u; s[r].z += k4.z * u; s[r].w += k4.w * u;
        *(float4 *)(S + (warp * 8 + r) * 128 + lane * 4) = s[r];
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
    // gated RMSNorm over the head, times silu(z) (warps 0-3)
    if (t < 128) {
        float o = so[t];
        float s2 = warp_sum(o * o);
        if (lane == 0) red[8 + warp] = s2;
        asm volatile("bar.sync 1, 128;");
        float ms = (red[8] + red[9] + red[10] + red[11]) / 128.f;
        float y = o * rsqrtf(ms + a.eps) * a.ssm_norm[t] * silu(a.z[h * 128 + t]);
        warp_quant_unit(y, a.out.q + h * 128 + warp * 32, a.out.ds + h * 4 + warp, lane);
    }
}

// ---------------------------------------------------------------------------
// Full attention (gated, GQA 16 q heads / 2 kv heads, head dim 256, partial
// NEOX RoPE on the first 64 dims).
struct AttnArgs {
    float *q;            // [16][512] (q | gate per head) from wq
    const float *k;      // [512]
    const float *v;      // [512]
    const float *q_norm, *k_norm; // [256]
    __half *kc, *vc;     // [max_ctx][2][256]
    float eps;
    float theta;
    const Ctrl *ctrl;
    float *part;         // [16][NSPLIT][2 + 256] partial (m, l, acc)
    ActQ8 out;           // [4096] gated attention output (quantised)
    int max_ctx;
};
#define ATT_NSPLIT 16

__device__ __forceinline__ void rope_neox_64(float *x /*smem 256*/, int pos, float theta, int t) {
    // pairs (i, i+32) for i < 32
    if (t < 32) {
        float inv = powf(theta, -2.f * t / 64.f);
        float ang = pos * inv;
        float c, s;
        sincosf(ang, &s, &c);
        float a = x[t], b = x[t + 32];
        x[t] = a * c - b * s;
        x[t + 32] = a * s + b * c;
    }
}

// q/k norm + rope, write K/V to cache. grid = 16 + 2 blocks of 256 threads
__global__ void __launch_bounds__(256) k_attn_prep(AttnArgs a) {
    if (d_skip) return;
    __shared__ float buf[256], sh[32];
    const int b = blockIdx.x, t = threadIdx.x;
    const int pos = a.ctrl->pos;
    if (b < 16) {
        float v = a.q[b * 512 + t];
        float ss = block_sum(v * v, sh);
        buf[t] = v * rsqrtf(ss / 256.f + a.eps) * a.q_norm[t];
        __syncthreads();
        rope_neox_64(buf, pos, a.theta, t);
        __syncthreads();
        a.q[b * 512 + t] = buf[t];
    } else {
        int kv = b - 16;
        float v = a.k[kv * 256 + t];
        float ss = block_sum(v * v, sh);
        buf[t] = v * rsqrtf(ss / 256.f + a.eps) * a.k_norm[t];
        __syncthreads();
        rope_neox_64(buf, pos, a.theta, t);
        __syncthreads();
        size_t off = ((size_t)pos * 2 + kv) * 256 + t;
        a.kc[off] = __float2half(buf[t]);
        a.vc[off] = __float2half(a.v[kv * 256 + t]);
    }
}

// partial attention: grid (16 heads, ATT_NSPLIT), 256 threads (8 warps)
__global__ void __launch_bounds__(256) k_attn(AttnArgs a) {
    if (d_skip) return;
    const int h = blockIdx.x, sp = blockIdx.y;
    const int kv = h / 8;
    const int n = a.ctrl->pos + 1;
    const int per = (n + ATT_NSPLIT - 1) / ATT_NSPLIT;
    const int p0 = sp * per, p1 = min(n, p0 + per);
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    // lane holds dims lane*8 .. lane*8+7
    float q[8];
    {
        const float4 *qp = (const float4 *)(a.q + h * 512 + lane * 8);
        float4 x0 = qp[0], x1 = qp[1];
        const float sc = rsqrtf(256.f);
        q[0] = x0.x * sc; q[1] = x0.y * sc; q[2] = x0.z * sc; q[3] = x0.w * sc;
        q[4] = x1.x * sc; q[5] = x1.y * sc; q[6] = x1.z * sc; q[7] = x1.w * sc;
    }
    float m = -INFINITY, l = 0.f, acc[8] = {0, 0, 0, 0, 0, 0, 0, 0};
    for (int p = p0 + warp; p < p1; p += 8) {
        const uint4 kraw = *(const uint4 *)(a.kc + ((size_t)p * 2 + kv) * 256 + lane * 8);
        const __half2 *kh = (const __half2 *)&kraw;
        float s = 0;
#pragma unroll
        for (int i = 0; i < 4; i++) {
            float2 kf = __half22float2(kh[i]);
            s += q[2 * i] * kf.x + q[2 * i + 1] * kf.y;
        }
        s = warp_sum(s);
        float mn = fmaxf(m, s);
        float corr = __expf(m - mn), pw = __expf(s - mn);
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
    // combine 8 warps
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
        float c = __expf(wm[w] - M);
        L += wl[w] * c;
        A += wacc[w][t] * c;
    }
    float *pp = a.part + ((size_t)h * ATT_NSPLIT + sp) * 258;
    if (t == 0) { pp[0] = M; pp[1] = L; }
    pp[2 + t] = A;
}

// merge splits, apply sigmoid gate, quantise. grid 16 blocks x 256 threads
__global__ void __launch_bounds__(256) k_attn_merge(AttnArgs a) {
    if (d_skip) return;
    const int h = blockIdx.x, t = threadIdx.x;
    float M = -INFINITY;
    for (int s = 0; s < ATT_NSPLIT; s++) M = fmaxf(M, a.part[((size_t)h * ATT_NSPLIT + s) * 258]);
    float L = 0, A = 0;
    for (int s = 0; s < ATT_NSPLIT; s++) {
        const float *pp = a.part + ((size_t)h * ATT_NSPLIT + s) * 258;
        if (pp[0] == -INFINITY) continue;
        float c = __expf(pp[0] - M);
        L += pp[1] * c;
        A += pp[2 + t] * c;
    }
    float o = A / L;
    float g = a.q[h * 512 + 256 + t];
    float y = o * sigmoidf_(g);
    const int lane = t & 31, warp = t >> 5;
    warp_quant_unit(y, a.out.q + h * 256 + warp * 32, a.out.ds + h * 8 + warp, lane);
}

// ---------------------------------------------------------------------------
// LM head with fused argmax; the last block publishes the result.
struct HeadArgs {
    MatDev m;
    ActQ8 act;
    float *logits;        // device [vocab]
    float *host_logits;   // mapped host [vocab]
    Mailbox *mb;
    Ctrl *ctrl;
};

__device__ __forceinline__ unsigned long long pack_best(float v, int idx) {
    uint32_t b = __float_as_uint(v);
    b = (b & 0x80000000u) ? ~b : (b | 0x80000000u);
    return ((unsigned long long)b << 32) | (uint32_t)(0xffffffffu - (uint32_t)idx);
}

__global__ void __launch_bounds__(256) k_head(HeadArgs a) {
    if (d_skip) return;
    __shared__ unsigned long long best[8];
    __shared__ bool last;
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int want = a.ctrl->want_logits;
    unsigned long long mybest = 0;
    // each warp handles 4 rows
    for (int k = 0; k < 4; k++) {
        int row = (blockIdx.x * 8 + warp) * 4 + k;
        if (row < a.m.rows) {
            float v = row_dot<GT_Q6_K, 32>(a.m, row, a.act, lane, nullptr, nullptr);
            if (lane == 0) {
                a.logits[row] = v;
                if (want) a.host_logits[row] = v;
                unsigned long long pb = pack_best(v, row);
                mybest = pb > mybest ? pb : mybest;
            }
        }
    }
    if (lane == 0) best[warp] = mybest;
    __syncthreads();
    if (threadIdx.x == 0) {
        unsigned long long b = best[0];
        for (int i = 1; i < 8; i++) b = best[i] > b ? best[i] : b;
        atomicMax(&a.ctrl->best, b);
        __threadfence();
        unsigned int c = atomicAdd(&a.ctrl->counter[2], 1);
        last = (c == gridDim.x - 1);
    }
    __syncthreads();
    if (!last) return;
    if (threadIdx.x == 0) {
        __threadfence();
        unsigned long long b = atomicAdd(&a.ctrl->best, 0ull);
        int idx = (int)(0xffffffffu - (uint32_t)(b & 0xffffffffu));
        uint32_t ob = (uint32_t)(b >> 32);
        ob = (ob & 0x80000000u) ? (ob & 0x7fffffffu) : ~ob;
        d_tl[40][1] = d_prev_head = gtimer();
        a.mb->argmax = idx;
        a.mb->maxlogit = __uint_as_float(ob);
        a.ctrl->counter[2] = 0;
        __threadfence_system();
        a.mb->out_flag.v = a.ctrl->seq;
        __threadfence_system();
    }
}

// ---------------------------------------------------------------------------
// Expert upload: raw GGUF blocks (in device staging) -> plane layout in a slot.
// One thread per 256-weight super-block.
struct RepackMat {
    int type;
    const uint8_t *src;
    uint8_t *p[4];
    int nsb;            // super-blocks
};
struct RepackArgs {
    RepackMat m[3];     // gate, up, down
};
#define REPACK_MAX 16
struct RepackBatch {
    RepackArgs x[REPACK_MAX];
    int n;
    uint32_t batch_id;
    unsigned int *counter;          // device: finished blocks
    volatile uint32_t *done_host;   // mapped: last finished batch id
};

__device__ __forceinline__ uint16_t ld16(const uint8_t *p) { return (uint16_t)p[0] | ((uint16_t)p[1] << 8); }

__device__ void repack_one(const RepackArgs &a, int gid);
// grid: (48 blocks per expert) x n experts
__global__ void __launch_bounds__(256) k_repack_batch(RepackBatch b) {
    const int e = blockIdx.x / 48;
    repack_one(b.x[e], (blockIdx.x % 48) * 256 + threadIdx.x);
    __syncthreads();
    if (threadIdx.x == 0) {
        __threadfence();
        unsigned int c = atomicAdd(b.counter, 1);
        if (c == gridDim.x - 1) {
            *b.counter = 0;
            __threadfence_system();
            *b.done_host = b.batch_id;
            __threadfence_system();
        }
    }
}

__device__ void repack_one(const RepackArgs &a, int gid) {
    int mi = 0;
    while (mi < 3 && gid >= a.m[mi].nsb) { gid -= a.m[mi].nsb; mi++; }
    if (mi >= 3) return;
    const RepackMat &M = a.m[mi];
    const size_t s = gid;
    if (M.type == GT_IQ3_XXS) {
        const uint8_t *b = M.src + s * 98;
        ((uint16_t *)M.p[2])[s] = ld16(b);
        uint16_t *d0 = (uint16_t *)(M.p[0] + 64 * s);
        for (int i = 0; i < 32; i++) d0[i] = ld16(b + 2 + 2 * i);
        uint16_t *d1 = (uint16_t *)(M.p[1] + 32 * s);
        for (int i = 0; i < 16; i++) d1[i] = ld16(b + 66 + 2 * i);
    } else if (M.type == GT_IQ4_XS) {
        const uint8_t *b = M.src + s * 136; // 8-byte aligned
        ((uint16_t *)M.p[2])[s] = ld16(b);
        const uint16_t sh = ld16(b + 2);
        for (int ib = 0; ib < 8; ib++) {
            int ls = ((b[4 + ib / 2] >> 4 * (ib % 2)) & 0xf) | (((sh >> 2 * ib) & 3) << 4);
            M.p[1][8 * s + ib] = (uint8_t)(int8_t)(ls - 32);
        }
        const uint2 *q = (const uint2 *)(b + 8);
        uint2 *dq = (uint2 *)(M.p[0] + 128 * s);
        for (int i = 0; i < 16; i++) dq[i] = q[i];
    } else if (M.type == GT_Q6_K) {
        const uint8_t *b = M.src + s * 210;
        const uint8_t *ql = b, *qh = b + 128;
        const int8_t *sc = (const int8_t *)(b + 192);
        ((uint16_t *)M.p[3])[s] = ld16(b + 208);
        for (int i = 0; i < 16; i++) M.p[2][16 * s + i] = (uint8_t)sc[i];
        for (int u = 0; u < 8; u++) {
            uint8_t q[32];
            for (int k = 0; k < 32; k++) {
                int w = 32 * u + k, h = w / 128, l = w % 128, grp = l / 32, lp = l % 32;
                const uint8_t *qlh = ql + 64 * h, *qhh = qh + 32 * h;
                int lo = (grp == 0) ? (qlh[lp] & 0xF) : (grp == 1) ? (qlh[lp + 32] & 0xF) : (grp == 2) ? (qlh[lp] >> 4) : (qlh[lp + 32] >> 4);
                int hi = (qhh[lp] >> (2 * grp)) & 3;
                q[k] = (uint8_t)(lo | (hi << 4));
            }
            uint8_t *dl = M.p[0] + 16 * (8 * s + u), *dh = M.p[1] + 8 * (8 * s + u);
            for (int j = 0; j < 16; j++) dl[j] = (q[j] & 15) | ((q[16 + j] & 15) << 4);
            for (int j = 0; j < 8; j++) dh[j] = 0;
            for (int g = 0; g < 8; g++)
                for (int e = 0; e < 4; e++) {
                    int w = g < 4 ? 4 * g + e : 16 + 4 * (g - 4) + e;
                    dh[(g / 4) * 4 + e] |= ((q[w] >> 4) & 3) << (2 * (g % 4));
                }
        }
    } else if (M.type == GT_Q5_K) {
        const uint8_t *b = M.src + s * 176;
        const uint8_t *scales = b + 4, *qh = b + 16, *qs = b + 48;
        ((uint16_t *)M.p[3])[2 * s] = ld16(b);
        ((uint16_t *)M.p[3])[2 * s + 1] = ld16(b + 2);
        for (int u = 0; u < 8; u++) {
            uint8_t scv, mnv;
            if (u < 4) { scv = scales[u] & 63; mnv = scales[u + 4] & 63; }
            else { scv = (scales[u + 4] & 0xF) | ((scales[u - 4] >> 6) << 4); mnv = (scales[u + 4] >> 4) | ((scales[u] >> 6) << 4); }
            M.p[2][2 * (8 * s + u)] = scv;
            M.p[2][2 * (8 * s + u) + 1] = mnv;
            uint8_t q[32];
            for (int k = 0; k < 32; k++) {
                int w = 32 * u + k, j = w / 64, l = w % 64;
                const uint8_t *qlj = qs + 32 * j;
                int lo = l < 32 ? (qlj[l] & 0xF) : (qlj[l - 32] >> 4);
                int hb = l < 32 ? (qh[l] >> (2 * j)) & 1 : (qh[l - 32] >> (2 * j + 1)) & 1;
                q[k] = (uint8_t)(lo + (hb << 4));
            }
            uint8_t *dl = M.p[0] + 16 * (8 * s + u), *dh = M.p[1] + 4 * (8 * s + u);
            for (int j = 0; j < 16; j++) dl[j] = (q[j] & 15) | ((q[16 + j] & 15) << 4);
            for (int j = 0; j < 4; j++) dh[j] = 0;
            for (int g = 0; g < 8; g++)
                for (int e = 0; e < 4; e++) {
                    int w = g < 4 ? 4 * g + e : 16 + 4 * (g - 4) + e;
                    dh[e] |= ((q[w] >> 4) & 1) << g;
                }
        }
    }
}

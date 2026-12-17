// GEMV kernel variants on random data in the GPU plane formats.
#include "../src/quants.h"
#include "../src/kernels.cuh"
#include <cstdio>
#include <vector>
#include <random>

// variant: R rows per warp, lanes split units; loads for all rows issued together
template <int T, int R>
__global__ void __launch_bounds__(256) k_gemv_rows(MatDev m, ActQ8 act, float *out) {
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int row0 = (blockIdx.x * 8 + warp) * R;
    if (row0 >= m.rows) return;
    const int units = m.cols >> 5;
    float acc[R];
#pragma unroll
    for (int r = 0; r < R; r++) acc[r] = 0.f;
    for (int u = lane; u < units; u += 32) {
        int a[8]; float da, sa;
        load_act(act, u, a, da, sa);
#pragma unroll
        for (int r = 0; r < R; r++) acc[r] += dot_unit<T>(m, (size_t)(row0 + r) * units + u, a, da, sa, nullptr, nullptr);
    }
#pragma unroll
    for (int r = 0; r < R; r++) {
        float v = warp_sum(acc[r]);
        if (lane == 0) out[row0 + r] = v;
    }
}

// variant: W warps per row, smem reduction
template <int T, int W>
__global__ void __launch_bounds__(256) k_gemv_split(MatDev m, ActQ8 act, float *out) {
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int rows_per_block = 8 / W;
    const int row = blockIdx.x * rows_per_block + warp / W;
    const int sub = (warp % W) * 32 + lane;
    const int units = m.cols >> 5;
    float acc = 0.f;
    for (int u = sub; u < units; u += 32 * W) {
        int a[8]; float da, sa;
        load_act(act, u, a, da, sa);
        acc += dot_unit<T>(m, (size_t)row * units + u, a, da, sa, nullptr, nullptr);
    }
    acc = warp_sum(acc);
    __shared__ float red[8];
    if (lane == 0) red[warp] = acc;
    __syncthreads();
    if (threadIdx.x < rows_per_block) {
        float s = 0;
        for (int w = 0; w < W; w++) s += red[threadIdx.x * W + w];
        out[row] = s;
    }
}

int main() {
    std::mt19937 rng(1);
    for (auto shape : std::vector<std::pair<int, int>>{{8192, 2048}, {2048, 4096}, {12288, 2048}}) {
        int rows = shape.first, cols = shape.second;
        PlaneLayout pl = gpu_plane_layout(GT_Q8_0, rows, cols);
        std::vector<uint8_t> h(pl.bytes);
        for (auto &b : h) b = rng() & 0x3f; // small values; scales as fp16 bits ~ small positive
        uint8_t *d; cudaMalloc(&d, pl.bytes); cudaMemcpy(d, h.data(), pl.bytes, cudaMemcpyHostToDevice);
        MatDev m; m.type = GT_Q8_0; m.rows = rows; m.cols = cols;
        for (int i = 0; i < 4; i++) m.p[i] = d + pl.off[i];
        ActQ8 act; cudaMalloc(&act.q, cols); cudaMalloc(&act.ds, cols / 32 * 8);
        cudaMemset(act.q, 1, cols); cudaMemset(act.ds, 0, cols / 32 * 8);
        float *out; cudaMalloc(&out, rows * 4);
        cudaEvent_t e0, e1; cudaEventCreate(&e0); cudaEventCreate(&e1);
        auto timeit = [&](const char *name, auto launch) {
            launch(); cudaDeviceSynchronize();
            cudaEventRecord(e0);
            for (int i = 0; i < 200; i++) launch();
            cudaEventRecord(e1); cudaEventSynchronize(e1);
            float ms; cudaEventElapsedTime(&ms, e0, e1);
            double us = ms * 1e3 / 200;
            printf("  %-28s %7.1f us  %6.1f GB/s\n", name, us, pl.bytes / us / 1e3);
        };
        printf("Q8_0 %d x %d (%.1f MB)\n", rows, cols, pl.bytes / 1e6);
        GemvJob j{}; j.nseg = 1; j.seg[0] = {m, out, 0, rows / 8}; j.act = act;
        timeit("current k_gemv", [&] { k_gemv<<<rows / 8, 256>>>(j); });
        timeit("rows R=1", [&] { k_gemv_rows<GT_Q8_0, 1><<<rows / 8, 256>>>(m, act, out); });
        timeit("rows R=2", [&] { k_gemv_rows<GT_Q8_0, 2><<<rows / 16, 256>>>(m, act, out); });
        timeit("rows R=4", [&] { k_gemv_rows<GT_Q8_0, 4><<<rows / 32, 256>>>(m, act, out); });
        timeit("split W=2", [&] { k_gemv_split<GT_Q8_0, 2><<<rows / 4, 256>>>(m, act, out); });
        timeit("split W=4", [&] { k_gemv_split<GT_Q8_0, 4><<<rows / 2, 256>>>(m, act, out); });
        if (rows == 12288) {
            // in-projection as in the engine: qkv 8192 + z 4096 rows Q8_0 + alpha/beta 2 x 32 rows F32
            float *fw; cudaMalloc(&fw, 64 * 2048 * 4); cudaMemset(fw, 0, 64 * 2048 * 4);
            float *xf; cudaMalloc(&xf, 2048 * 4); cudaMemset(xf, 0, 2048 * 4);
            MatDev mq = m; mq.rows = 8192;
            MatDev mz = m; mz.rows = 4096; mz.p[0] = m.p[0] + (size_t)8192 * 2048; mz.p[1] = m.p[1] + (size_t)8192 * 64 * 2;
            MatDev fa; fa.type = GT_F32; fa.rows = 32; fa.cols = 2048; fa.p[0] = (const uint8_t *)fw;
            MatDev fb = fa; fb.p[0] = (const uint8_t *)(fw + 32 * 2048);
            GemvJob jj{}; jj.nseg = 4; jj.act = act; jj.xf = xf;
            jj.seg[0] = {mq, out, 0, 1024}; jj.seg[1] = {mz, out, 0, 512}; jj.seg[2] = {fa, out, 0, 4}; jj.seg[3] = {fb, out, 0, 4};
            timeit("engine in-proj (4 seg)", [&] { k_gemv<<<1544, 256>>>(jj); });
            GemvJob j2 = jj; j2.nseg = 2;
            timeit("in-proj Q8 only (2 seg)", [&] { k_gemv<<<1536, 256>>>(j2); });
            // single launch timing (no back-to-back overlap)
            cudaEventRecord(e0); k_gemv<<<1544, 256>>>(jj); cudaEventRecord(e1); cudaEventSynchronize(e1);
            float ms; cudaEventElapsedTime(&ms, e0, e1); printf("  single launch 4 seg: %.1f us\n", ms * 1e3);
        }
        cudaFree(d);
    }
}

// Unit tests: SIMD dot kernels vs scalar reference, and quantisation error.
#include "../src/quant.h"

static uint64_t rs = 88172645463325252ULL;
static float frand(void) {
    rs ^= rs << 13;
    rs ^= rs >> 7;
    rs ^= rs << 17;
    return (float)((rs >> 11) * (1.0 / 9007199254740992.0)) * 2.0f - 1.0f;
}
static float gauss(void) {
    float s = 0;
    for (int i = 0; i < 12; i++) s += frand();
    return s * 0.5f;
}

static double bench_kernel(int type, int n, int rows, int ny) {
    size_t rb = ik_row_size(type, n);
    uint8_t *w = ik_malloc(rb * rows);
    float *x = ik_malloc(n * 4);
    for (int i = 0; i < n; i++) x[i] = gauss();
    float *row = ik_malloc(n * 4);
    for (int r = 0; r < 16; r++) {
        for (int i = 0; i < n; i++) row[i] = gauss();
        ik_quantize_row(type, row, w + rb * r, n);
    }
    for (int r = 16; r < rows; r++) memcpy(w + rb * r, w + rb * (r % 16), rb);
    blk_q8k *q[4];
    const void *ys[4];
    for (int j = 0; j < 4; j++) {
        q[j] = ik_malloc(sizeof(blk_q8k) * (n / QK));
        ik_quantize_q8k(x, q[j], n);
        ys[j] = ik_type_is_quant(type) ? (const void *)q[j] : (const void *)x;
    }
    ik_vec_dot_fn dot = ik_get_vec_dot(type);
    float out[4];
    double best = 1e9;
    for (int rep = 0; rep < 5; rep++) {
        double t0 = ik_time();
        for (int r = 0; r < rows; r++) dot(n, w + rb * r, ys, ny, out);
        double t = ik_time() - t0;
        if (t < best) best = t;
    }
    double gmac = (double)rows * n * ny / best / 1e9;
    double gbs = (double)rows * rb / best / 1e9;
    printf("  %-4s ny=%d: %6.2f GMAC/s  %6.2f GB/s (weights)\n", ik_type_name(type), ny, gmac, gbs);
    free(w); free(x); free(row);
    for (int j = 0; j < 4; j++) free(q[j]);
    return gmac;
}

int main(int argc, char **argv) {
    int fails = 0;
    const int n = 2048;
    float *x = ik_malloc(n * 4), *w = ik_malloc(n * 4), *dq = ik_malloc(n * 4);
    int types[] = {IK_Q8, IK_Q4, IK_Q3, IK_Q2, IK_F16, IK_F32};
    for (int ti = 0; ti < 6; ti++) {
        int type = types[ti];
        double max_rel = 0, err_acc = 0, ref_acc = 0;
        for (int trial = 0; trial < 50; trial++) {
            for (int i = 0; i < n; i++) {
                w[i] = gauss() * 0.02f;
                x[i] = gauss();
            }
            if (trial % 7 == 0) w[trial] = 0.5f; // outlier
            uint8_t *wq = ik_malloc(ik_row_size(type, n));
            ik_quantize_row(type, w, wq, n);
            ik_dequantize_row(type, wq, dq, n);
            for (int i = 0; i < n; i++) {
                err_acc += (dq[i] - w[i]) * (dq[i] - w[i]);
                ref_acc += w[i] * w[i];
            }
            blk_q8k q[4][n / QK];
            const void *ys[4];
            float xs[4][n];
            for (int j = 0; j < 4; j++) {
                for (int i = 0; i < n; i++) xs[j][i] = x[i] * (j + 1) + (j ? gauss() * 0.1f : 0);
                ik_quantize_q8k(xs[j], q[j], n);
                ys[j] = ik_type_is_quant(type) ? (const void *)q[j] : (const void *)xs[j];
            }
            for (int ny = 1; ny <= 4; ny++) {
                float out[4];
                ik_get_vec_dot(type)(n, wq, ys, ny, out);
                for (int j = 0; j < ny; j++) {
                    double ref;
                    if (ik_type_is_quant(type)) ref = ik_ref_dot(type, wq, q[j], n);
                    else {
                        ref = 0;
                        for (int i = 0; i < n; i++) ref += (double)dq[i] * xs[j][i];
                    }
                    double scale = 0;
                    for (int i = 0; i < n; i++) scale += fabs(dq[i] * xs[j][i]);
                    double rel = fabs(out[j] - ref) / (scale + 1e-9);
                    if (rel > max_rel) max_rel = rel;
                }
            }
            free(wq);
        }
        double nmse = err_acc / ref_acc;
        int ok = max_rel < 1e-5;
        printf("%-4s kernel max rel err %.2e %s | quant NMSE %.5f (%.2f bits/w)\n", ik_type_name(type), max_rel,
               ok ? "OK" : "FAIL", nmse, ik_row_size(type, n) * 8.0 / n);
        if (!ok) fails++;
    }
    // q8k round trip
    {
        for (int i = 0; i < n; i++) x[i] = gauss();
        blk_q8k q[n / QK];
        ik_quantize_q8k(x, q, n);
        double e = 0, r = 0;
        for (int i = 0; i < n; i++) {
            float v = q[i / QK].qs[i % QK] * q[i / QK].d;
            e += (v - x[i]) * (v - x[i]);
            r += x[i] * x[i];
        }
        int bs_ok = 1;
        for (int b = 0; b < n / QK; b++)
            for (int g = 0; g < 4; g++) {
                int sm = 0;
                for (int i = 0; i < 64; i++) sm += q[b].qs[64 * g + i];
                if (sm != q[b].x[4 + g] || q[b].x[g] != 0) bs_ok = 0;
                if (fabsf(q[b].bf[g] - q[b].d * sm) > 1e-3f * fabsf(q[b].d * sm) + 1e-6f) bs_ok = 0;
            }
        printf("q8k  NMSE %.6f, bsums %s\n", e / r, bs_ok ? "OK" : "FAIL");
        if (!bs_ok) fails++;
    }
    // gemm vs vec_dot
    {
        int gt[] = {IK_Q4, IK_Q2, IK_Q3, IK_Q8, IK_F32};
        for (int ti = 0; ti < 5; ti++) {
            int type = gt[ti];
            const int nr = 7, nn = 512;
            size_t rb = ik_row_size(type, nn);
            uint8_t *wq = ik_malloc(rb * nr);
            float row[512], xs[6][512];
            for (int r = 0; r < nr; r++) {
                for (int i = 0; i < nn; i++) row[i] = gauss();
                ik_quantize_row(type, row, wq + rb * r, nn);
            }
            blk_q8k q[6][2];
            const void *ys[6];
            for (int j = 0; j < 6; j++) {
                for (int i = 0; i < nn; i++) xs[j][i] = gauss();
                ik_quantize_q8k(xs[j], q[j], nn);
                ys[j] = ik_type_is_quant(type) ? (const void *)q[j] : (const void *)xs[j];
            }
            double maxd = 0;
            for (int ny = 1; ny <= 6; ny++) {
                float out[7 * 6], ref[4];
                ik_get_gemm(type)(nn, wq, rb, nr, ys, ny, out, 6);
                for (int r = 0; r < nr; r++)
                    for (int j0 = 0; j0 < ny; j0 += 4) {
                        int nyy = IK_MIN(4, ny - j0);
                        ik_get_vec_dot(type)(nn, wq + rb * r, ys + j0, nyy, ref);
                        for (int j = 0; j < nyy; j++) maxd = fmax(maxd, fabs(ref[j] - out[r * 6 + j0 + j]) / (fabs(ref[j]) + 1));
                    }
            }
            // batch invariance: column j of a multi-column call must equal a
            // single-column call bit for bit (speculative decoding relies on it)
            int exact = 1;
            if (type == IK_Q4 || type == IK_Q3 || type == IK_Q2)
                for (int ny = 2; ny <= 6; ny++) {
                    float outm[7 * 6], out1[7];
                    ik_get_gemm(type)(nn, wq, rb, nr, ys, ny, outm, 6);
                    for (int j = 0; j < ny; j++) {
                        ik_get_gemm(type)(nn, wq, rb, nr, ys + j, 1, out1, 1);
                        for (int r = 0; r < nr; r++)
                            if (memcmp(&outm[r * 6 + j], &out1[r], 4)) exact = 0;
                    }
                }
            int ok = maxd < 1e-5 && exact;
            printf("gemm %-4s vs vec_dot: max diff %.2e, batch-invariant %s %s\n", ik_type_name(type), maxd,
                   exact ? "yes" : "NO", ok ? "OK" : "FAIL");
            if (!ok) fails++;
            free(wq);
        }
    }
    if (argc > 1 && !strcmp(argv[1], "bench")) {
        printf("gemm throughput (single thread, DRAM, 2048 cols / 512 cols):\n");
        int gt2[] = {IK_Q4, IK_Q2};
        for (int ti = 0; ti < 2; ti++)
            for (int cols = 2048; cols >= 512; cols /= 4)
                for (int ny = 1; ny <= 4; ny++) {
                    int type = gt2[ti];
                    size_t rb = ik_row_size(type, cols);
                    int rows = (int)((96 << 20) / rb);
                    uint8_t *w = ik_malloc(rb * rows);
                    float *row = ik_malloc(cols * 4);
                    for (int r = 0; r < 16; r++) {
                        for (int i = 0; i < cols; i++) row[i] = gauss();
                        ik_quantize_row(type, row, w + rb * r, cols);
                    }
                    for (int r = 16; r < rows; r++) memcpy(w + rb * r, w + rb * (r % 16), rb);
                    blk_q8k *qq = ik_malloc(sizeof(blk_q8k) * 8 * 4);
                    const void *ys[4];
                    for (int j = 0; j < 4; j++) {
                        for (int i = 0; i < cols; i++) row[i] = gauss();
                        ik_quantize_q8k(row, qq + 8 * j, cols);
                        ys[j] = qq + 8 * j;
                    }
                    float *out = ik_malloc(sizeof(float) * 4 * rows);
                    double best = 1e9;
                    for (int rep = 0; rep < 3; rep++) {
                        double t0 = ik_time();
                        for (int r = 0; r < rows; r += 16) ik_get_gemm(type)(cols, w + rb * r, rb, IK_MIN(16, rows - r), ys, ny, out + 4 * r, 4);
                        best = fmin(best, ik_time() - t0);
                    }
                    printf("  %-3s cols %4d ny=%d: %6.2f GMAC/s %6.2f GB/s\n", ik_type_name(type), cols, ny,
                           (double)rows * cols * ny / best / 1e9, (double)rows * rb / best / 1e9);
                    free(w); free(row); free(qq); free(out);
                }

        printf("kernel throughput (single thread, 2048-wide rows, weights from DRAM):\n");
        int bt[] = {IK_Q2, IK_Q3, IK_Q4, IK_Q8, IK_F32};
        for (int i = 0; i < 5; i++)
            for (int ny = 1; ny <= 4; ny *= 2) bench_kernel(bt[i], 2048, 65536, ny);
        printf("kernel throughput (single thread, L2-resident weights):\n");
        for (int i = 0; i < 5; i++) bench_kernel(bt[i], 2048, 64, 1);
    }
    printf(fails ? "FAILED\n" : "ALL OK\n");
    return fails != 0;
}

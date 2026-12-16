// GPU kernel test: Q4 mat-vec on the iGPU vs a float reference, plus timing.
//   test_gpu MODEL.ikm
#include "gpu.h"
#include "model.h"

int main(int argc, char **argv) {
    if (argc < 2) return 1;
    ik_model m;
    if (ik_model_load(&m, argv[1], 0)) return 1;
    uint64_t *off = malloc(sizeof(uint64_t) * m.n_tensors), *sz = malloc(sizeof(uint64_t) * m.n_tensors);
    int nsel = 0;
    for (int i = 0; i < m.n_tensors; i++) {
        const char *nm = m.tensors[i].name;
        if (!strcmp(nm, "lm_head") || !strcmp(nm, "blk.0.w_qkv") || !strcmp(nm, "blk.0.w_out")) {
            off[nsel] = m.tensors[i].offset;
            sz[nsel++] = m.tensors[i].nbytes;
        }
    }
    double t0 = ik_time();
    ik_gpu *g = ik_gpu_create(m.map, m.map_size, off, sz, nsel, 1);
    if (!g) {
        fprintf(stderr, "no gpu\n");
        return 1;
    }
    fprintf(stderr, "gpu init %.2fs\n", ik_time() - t0);
    extern double ik_gpu_submit_latency(ik_gpu *);
    fprintf(stderr, "empty submit+wait: %.3f ms\n", ik_gpu_submit_latency(g) * 1e3);
    const ik_layer *L0 = &m.layers[0];
    const ik_mat *mats[3] = {&L0->w_qkv, &L0->w_out, &m.lm_head};
    const char *names[3] = {"w_qkv", "w_out", "lm_head"};
    int fails = 0;
    for (int mi = 0; mi < 3; mi++) {
        const ik_mat *W = mats[mi];
        if (W->type != IK_Q4) continue;
        const int cols = (int)W->cols, rows = (int)W->rows;
        float *x = malloc(sizeof(float) * 4 * cols);
        uint64_t s = 99;
        for (int i = 0; i < 4 * cols; i++) {
            s = s * 6364136223846793005ULL + 1442695040888963407ULL;
            x[i] = ((int)(s >> 40) % 2001 - 1000) / 500.0f;
        }
        float *wrow = malloc(sizeof(float) * cols);
        for (int ny = 1; ny <= 4; ny++) {
            ik_gpu_begin(g, x, ny, cols);
            int h = ik_gpu_add_q4(g, W->data, rows, W->row_bytes);
            if (h < 0) {
                fprintf(stderr, "add failed\n");
                return 1;
            }
            ik_gpu_run(g);
            const float *y = ik_gpu_result(g, h);
            double maxerr = 0, maxref = 0;
            for (int r = 0; r < rows; r += (rows > 4096 ? 97 : 1)) {
                ik_dequantize_row(IK_Q4, ik_mat_row(W, r), wrow, cols);
                for (int j = 0; j < ny; j++) {
                    double ref = 0;
                    for (int i = 0; i < cols; i++) ref += (double)wrow[i] * x[(size_t)j * cols + i];
                    maxerr = fmax(maxerr, fabs(ref - y[(size_t)j * rows + r]));
                    maxref = fmax(maxref, fabs(ref));
                }
            }
            // timing
            int reps = rows > 100000 ? 5 : 40;
            double tt = ik_time();
            for (int k = 0; k < reps; k++) {
                ik_gpu_begin(g, x, ny, cols);
                ik_gpu_add_q4(g, W->data, rows, W->row_bytes);
                ik_gpu_run(g);
            }
            tt = (ik_time() - tt) / reps;
            int ok = maxerr <= 1e-4 * maxref + 1e-4;
            if (!ok) fails++;
            printf("%-8s %6dx%-5d ny=%d: max err %.2e (ref max %.1f) %s | %.2f ms = %.1f GB/s, %.1f GMAC/s\n", names[mi],
                   rows, cols, ny, maxerr, maxref, ok ? "OK" : "FAIL", tt * 1e3, (double)rows * W->row_bytes / tt / 1e9,
                   (double)rows * cols * ny / tt / 1e9);
        }
        free(x);
        free(wrow);
    }
    ik_gpu_destroy(g);
    printf(fails ? "GPU FAILED\n" : "GPU OK\n");
    return fails != 0;
}

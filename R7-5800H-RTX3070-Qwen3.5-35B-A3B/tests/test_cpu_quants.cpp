// Checks the AVX2 CPU kernels against the scalar dequantise-and-dot reference
// on real rows of the model file, and measures their throughput.
#include "../src/gguf.h"
#include "../src/quants.h"
#include <cstdio>
#include <cmath>
#include <vector>
#include <random>
#include <chrono>
#include <cstdlib>
int main(int argc, char **argv) {
    Gguf g;
    if (argc < 2 || !g.open(argv[1])) { printf("usage: test_cpu_quants model.gguf\n"); return 1; }
    const char *names[] = {"blk.0.ffn_gate_exps.weight", "blk.0.ffn_down_exps.weight", "blk.0.attn_qkv.weight", "output.weight"};
    int bad = 0;
    for (auto &t : g.tensors) {
        bool pick = false;
        for (auto n : names) if (t.name == n) pick = true;
        if (!(pick || (t.name.find("exps") != std::string::npos && t.type != GT_IQ3_XXS && t.name.find("blk.3") == std::string::npos && t.type != GT_IQ4_XS) || t.name == "blk.39.ffn_gate_exps.weight" || t.name=="blk.38.ffn_gate_exps.weight" )) continue;
        int n = (int)t.ne[0];
        size_t rb = ggml_row_bytes(t.type, n);
        std::mt19937 rng(1);
        std::normal_distribution<float> nd;
        std::vector<float> x(n);
        for (auto &v : x) v = nd(rng);
        std::vector<BlockQ8K> q(n / 256);
        quantize_q8k(x.data(), q.data(), n);
        double maxerr = 0, maxref = 0;
        for (int r = 0; r < 64; r++) {
            const uint8_t *row = t.data + rb * (r * 37);
            float a = vec_dot(t.type, row, q.data(), n), b = vec_dot_ref(t.type, row, q.data(), n);
            float p[2]; vec_dot2(t.type, row, row + rb, q.data(), n, p);
            float b2 = vec_dot_ref(t.type, row + rb, q.data(), n);
            maxerr = fmax(maxerr, fmax(fabs(a - b), fmax(fabs(p[0] - b), fabs(p[1] - b2))));
            maxref = fmax(maxref, fabs(b));
        }
        // throughput: stream 64 MB of rows
        size_t nrows = std::min<size_t>((getenv("SMALL") ? (256u << 10) : (64u << 20)) / rb, t.nbytes / rb);
        std::vector<uint8_t> copy(t.data, t.data + nrows * rb);
        const uint8_t *src = copy.data();
        int reps = getenv("SMALL") ? 300 : 3;
        auto t0 = std::chrono::steady_clock::now();
        float s = 0;
        for (int rep = 0; rep < reps; rep++)
            for (size_t r = 0; r + 1 < nrows; r += 2) { float p[2]; vec_dot2(t.type, src + rb * r, src + rb * (r + 1), q.data(), n, p); s += p[0] + p[1]; }
        double dt = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
        bool ok = maxerr <= 1e-4 * maxref + 1e-5;
        bad += !ok;
        printf("%-34s %-8s n=%5d maxerr %.2e (ref %.2e) %s  %.2f GB/s/thread %.1f GMAC/s (%g)\n", t.name.c_str(), ggml_type_name(t.type), n,
               maxerr, maxref, ok ? "OK" : "FAIL", (double)reps * nrows * rb / dt / 1e9, (double)reps * nrows * n / dt / 1e9, s * 0);
    }
    {   // IQ3_XXS -> Q4L transcoding must give identical dot products
        auto &t = g.get("blk.5.ffn_up_exps.weight");
        size_t rb = ggml_row_bytes(t.type, 2048);
        std::vector<uint8_t> tr(8 * 138 * 256);
        std::mt19937 rng(3); std::normal_distribution<float> nd;
        std::vector<float> x(2048); for (auto &v : x) v = nd(rng);
        std::vector<BlockQ8K> q(8); quantize_q8k(x.data(), q.data(), 2048);
        double maxd = 0;
        for (int r = 0; r < 256; r++) {
            iq3_to_q4l(t.data + rb * r, tr.data() + 8 * 138 * r, 2048);
            float a = vec_dot(t.type, t.data + rb * r, q.data(), 2048), b = vec_dot(GT_Q4L, tr.data() + 8 * 138 * r, q.data(), 2048);
            maxd = fmax(maxd, fabs(a - b));
        }
        float p2[2]; vec_dot2(GT_Q4L, tr.data(), tr.data() + 8 * 138, q.data(), 2048, p2);
        maxd = fmax(maxd, fabs(p2[1] - vec_dot(t.type, t.data + rb, q.data(), 2048)));
        printf("IQ3_XXS -> Q4L transcode: max |dot diff| %.3g %s\n", maxd, maxd < 1e-5 ? "OK" : "FAIL");
        bad += maxd >= 1e-5;
        // throughput of Q4L from RAM
        size_t nrows = (64u << 20) / (8 * 138);
        std::vector<uint8_t> big(nrows * 8 * 138);
        for (size_t r = 0; r < nrows; r++) iq3_to_q4l(t.data + rb * (r % 512), big.data() + 8 * 138 * r, 2048);
        auto t0 = std::chrono::steady_clock::now(); float s = 0;
        for (int rep = 0; rep < 3; rep++) for (size_t r = 0; r + 1 < nrows; r += 2) { float pp[2]; vec_dot2(GT_Q4L, big.data() + 8 * 138 * r, big.data() + 8 * 138 * (r + 1), q.data(), 2048, pp); s += pp[0]; }
        double dt = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
        printf("Q4L throughput %.2f GB/s/thread, %.1f GMAC/s (%g)\n", 3.0 * nrows * 8 * 138 / dt / 1e9, 3.0 * nrows * 2048 / dt / 1e9, s * 0);
    }
    {   // plane-layout kernels: repack real expert matrices and compare with the GGUF reference dot
        const char *pn[] = {"blk.0.ffn_gate_exps.weight", "blk.0.ffn_down_exps.weight", "blk.1.ffn_down_exps.weight",
                            "blk.39.ffn_down_exps.weight", "blk.38.ffn_down_exps.weight", "blk.39.ffn_gate_exps.weight", "blk.37.ffn_up_exps.weight"};
        for (auto name : pn) {
            auto *tp = g.find(name);
            if (!tp) continue;
            auto &t = *tp;
            int cols = (int)t.ne[0], rows = (int)t.ne[1];
            size_t rb = ggml_row_bytes(t.type, cols);
            PlaneLayout pl = gpu_plane_layout(t.type, rows, cols);
            std::vector<uint8_t> buf(pl.bytes);
            gpu_repack(t.type, t.data + 3 * rows * rb, rows, cols, buf.data()); // expert 3
            PlaneMat pm{t.type, rows, cols, {buf.data() + pl.off[0], buf.data() + pl.off[1], buf.data() + pl.off[2], buf.data() + pl.off[3]}};
            std::mt19937 rng(7); std::normal_distribution<float> nd;
            std::vector<float> x(cols); for (auto &v : x) v = nd(rng);
            std::vector<BlockQ8K> q(cols / 256); quantize_q8k(x.data(), q.data(), cols);
            double maxe = 0, maxr = 0;
            for (int r = 0; r < rows; r += 37) {
                float ref = vec_dot_ref(t.type, t.data + 3 * rows * rb + r * rb, q.data(), cols);
                float a = plane_dot(pm, r, q.data());
                float p2[2]; plane_dot2(pm, r & ~1, q.data(), p2);
                float ref2 = vec_dot_ref(t.type, t.data + 3 * rows * rb + (r & ~1) * rb, q.data(), cols);
                maxe = fmax(maxe, fmax(fabs(a - ref), fabs(p2[0] - ref2)));
                maxr = fmax(maxr, fabs(ref));
            }
            bool ok = maxe <= 1e-4 * maxr + 1e-5;
            bad += !ok;
            printf("plane %-28s %-8s maxerr %.2e (ref %.2e) %s\n", name, ggml_type_name(t.type), maxe, maxr, ok ? "OK" : "FAIL");
        }
    }
    return bad != 0;
}

// Standalone benchmark of the CPU expert pool: simulates the GPU side of the
// mailbox protocol with random routings over real expert weights.
#include "../src/gguf.h"
#include "../src/quants.h"
#include "../src/cpu_moe.h"
#include <atomic>
#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <vector>
#include <immintrin.h>
static double now_s() { return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count(); }
int main(int argc, char **argv) {
    if (argc < 2) { printf("usage: bench_cpu_moe model.gguf [threads] [experts_per_job] [nexp_per_layer]\n"); return 1; }
    int nt = argc > 2 ? atoi(argv[2]) : 8, k = argc > 3 ? atoi(argv[3]) : 5, ne = argc > 4 ? atoi(argv[4]) : 24;
    Gguf g;
    g.open(argv[1]);
    const int NL = 40;
    std::vector<CpuExpertLayer> layers(NL);
    double expert_bytes = 0;
    for (int l = 0; l < NL; l++) {
        char n[64];
        snprintf(n, 64, "blk.%d.ffn_gate_exps.weight", l); auto &tg = g.get(n);
        snprintf(n, 64, "blk.%d.ffn_up_exps.weight", l); auto &tu = g.get(n);
        snprintf(n, 64, "blk.%d.ffn_down_exps.weight", l); auto &td = g.get(n);
        auto &L = layers[l];
        L.gu_type = tg.type; L.down_type = td.type;
        PlaneLayout gl = gpu_plane_layout(tg.type, 512, 2048), dl = gpu_plane_layout(td.type, 2048, 512);
        for (int i = 0; i < 4; i++) { L.gate_off[i] = gl.off[i]; L.up_off[i] = gl.bytes + gl.off[i]; L.down_off[i] = 2 * gl.bytes + dl.off[i]; }
        L.base.assign(256, nullptr);
        size_t gm = ggml_row_bytes(tg.type, 2048) * 512, dm = ggml_row_bytes(td.type, 512) * 2048;
        size_t img = 2 * gl.bytes + dl.bytes;
        if (l == 0) expert_bytes = (double)(2 * gm + dm);
        for (int e = 0; e < ne; e++) {
            uint8_t *p = (uint8_t *)aligned_alloc(4096, (img + 4095) & ~(size_t)4095);
            gpu_repack(tg.type, tg.data + e * gm, 512, 2048, p);
            gpu_repack(tg.type, tu.data + e * gm, 512, 2048, p + gl.bytes);
            gpu_repack(td.type, td.data + e * dm, 2048, 512, p + 2 * gl.bytes);
            L.base[e] = p;
        }
    }
    Mailbox *mb = (Mailbox *)aligned_alloc(64, sizeof(Mailbox));
    memset((void *)mb, 0, sizeof(Mailbox));
    std::mt19937 rng(1);
    std::normal_distribution<float> nd;
    for (int i = 0; i < 2048; i++) mb->xn[i] = nd(rng);
    CpuMoe pool;
    pool.start(nt, mb, &layers, 2048, 512);
    pool.set_active(true);
    double tot = 0; int jobs = 0;
    std::vector<double> lat;
    for (int tok = 1; tok <= 60; tok++) {
        for (int l = 0; l < NL; l++) {
            mb->n_cpu = k;
            std::vector<int> ids(ne); for (int i = 0; i < ne; i++) ids[i] = i;
            std::shuffle(ids.begin(), ids.end(), rng);
            for (int i = 0; i < k; i++) { mb->cpu_ids[i] = ids[i]; mb->cpu_w[i] = 1.0f / k; }
            uint32_t f = ((uint32_t)tok << 8) | l;
            double t0 = now_s();
            std::atomic_thread_fence(std::memory_order_seq_cst);
            mb->route_flag.v = f;
            while (mb->moe_flag.v != f) _mm_pause();
            double dt = now_s() - t0;
            if (tok > 10) { tot += dt; jobs++; lat.push_back(dt); }
            if (getenv("VERB")) fprintf(stderr, "tok %d layer %d %.0f us\n", tok, l, dt * 1e6);
        }
    }
    std::sort(lat.begin(), lat.end());
    double bytes = k * expert_bytes;
    printf("threads %d, %d experts/job: mean %.0f us, p50 %.0f, p90 %.0f  -> %.1f GB/s, per token (40 layers) %.2f ms\n", nt, k, tot / jobs * 1e6,
           lat[lat.size() / 2] * 1e6, lat[lat.size() * 9 / 10] * 1e6, bytes / (tot / jobs) / 1e9, tot / jobs * 40 * 1e3);
    pool.stop();
}

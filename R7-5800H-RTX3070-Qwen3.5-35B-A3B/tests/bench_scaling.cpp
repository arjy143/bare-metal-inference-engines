// Multi-thread scaling of the CPU dot kernels (no synchronisation).
#include "../src/gguf.h"
#include "../src/quants.h"
#include <atomic>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <thread>
#include <vector>
#include <pthread.h>
static double now_s() { return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count(); }
int main(int argc, char **argv) {
    Gguf g; g.open(argv[1]);
    const char *tn = argc > 2 ? argv[2] : "blk.0.ffn_gate_exps.weight";
    auto &t = g.get(tn);
    int n = (int)t.ne[0];
    size_t rb = ggml_row_bytes(t.type, n);
    size_t per = (size_t)(argc > 3 ? atoi(argv[3]) : 32) << 20;
    size_t rows = per / rb;
    std::vector<BlockQ8K> q(n / 256);
    std::vector<float> x(n, 0.5f);
    for (int i = 0; i < n; i++) x[i] = (i % 7) - 3.f;
    quantize_q8k(x.data(), q.data(), n);
    for (int nt : {1, 2, 4, 6, 8, 12, 16}) {
        std::vector<std::thread> th;
        std::atomic<int> ready{0};
        std::atomic<bool> go{false};
        std::vector<double> bytes(nt);
        double t0 = 0;
        for (int i = 0; i < nt; i++) th.emplace_back([&, i] {
            cpu_set_t cs; CPU_ZERO(&cs); int c = 2 * i < 16 ? 2 * i : 2 * i - 15; CPU_SET(c, &cs);
            pthread_setaffinity_np(pthread_self(), sizeof cs, &cs);
            std::vector<uint8_t> buf(rows * rb);
            memcpy(buf.data(), t.data + (i * rows % (t.nbytes / rb - rows)) * rb, rows * rb);
            ready++;
            while (!go) {}
            double s = 0; double tend = now_s() + 1.5; size_t b = 0;
            while (now_s() < tend) {
                for (size_t r = 0; r + 1 < rows; r += 2) { float p[2]; vec_dot2(t.type, buf.data() + r * rb, buf.data() + (r + 1) * rb, q.data(), n, p); s += p[0]; }
                b += rows * rb;
            }
            bytes[i] = b + (s == 12345 ? 1 : 0);
        });
        while (ready < nt) {}
        t0 = now_s(); go = true;
        for (auto &x : th) x.join();
        double tot = 0; for (double b : bytes) tot += b;
        printf("%s %s threads %2d: %.1f GB/s\n", tn, ggml_type_name(t.type), nt, tot / 1.5 / 1e9);
    }
}

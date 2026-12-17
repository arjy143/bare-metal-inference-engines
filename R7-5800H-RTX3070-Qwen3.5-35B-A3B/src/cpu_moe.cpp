#include "cpu_moe.h"
#include "quants.h"
#include <atomic>
#include <condition_variable>
#include <cmath>
#include <cstring>
#include <mutex>
#include <thread>
#include <chrono>
#include <immintrin.h>
#include <pthread.h>
#include <cstdlib>
#include <cstdio>
#include <sched.h>

#define GU_ROWS_PER_ITEM 32
#define DOWN_ROWS_PER_ITEM 64

static inline double now_s() {
    return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count();
}

struct alignas(64) PadAtomic {
    std::atomic<int> v{0};
    char pad[60];
};

static thread_local bool tid_is_leader = false;

struct CpuMoeImpl {
    int nthreads = 0, hidden = 0, inter = 0;
    Mailbox *mb = nullptr;
    const std::vector<CpuExpertLayer> *layers = nullptr;
    std::vector<std::thread> threads;
    std::atomic<bool> quit{false};
    std::atomic<bool> active{false};
    std::mutex mu;
    std::condition_variable cv;

    // current job (written by the leader, thread 0)
    alignas(64) std::atomic<uint32_t> job_seq{0};
    int layer = 0, n = 0;
    int ids[MB_TOPK];
    float w[MB_TOPK];
    uint32_t flag_value = 0;
    uint32_t initial_flag = 0;
    bool prof_on = getenv("QE_CPU_PROF") != nullptr;

    double t_pub = 0, t_ph1 = 0, t_end = 0, acc_q = 0, acc_ph1 = 0, acc_ph2 = 0;
    long n_jobs = 0;
    int n_items1 = 0, n_items2 = 0;
    // work counters tagged with the job number: (job << 32) | next item index.
    // A worker that wakes up late for an already finished job fails its claims.
    alignas(64) std::atomic<uint64_t> next1{0};
    alignas(64) std::atomic<uint64_t> next2{0};
    PadAtomic done1, done2;

    static bool claim(std::atomic<uint64_t> &c, uint32_t job, int n, int &idx) {
        uint64_t v = c.load(std::memory_order_relaxed);
        for (;;) {
            if ((uint32_t)(v >> 32) != job) return false;
            idx = (int)(uint32_t)v;
            if (idx >= n) return false;
            if (c.compare_exchange_weak(v, v + 1, std::memory_order_acq_rel)) return true;
        }
    }
    alignas(64) BlockQ8K xq[MB_HIDDEN / QK_K];
    alignas(64) float h[MB_TOPK][512];
    std::atomic<double> busy{0};

    void run_job(uint32_t job, BlockQ8K *hq_local) {
        const CpuExpertLayer &L = (*layers)[layer];
        // phase 1: gate/up rows -> h = silu(g) * u
        const int items_per_exp = inter / GU_ROWS_PER_ITEM;
        int it;
        while (claim(next1, job, n_items1, it)) {
            int e = it / items_per_exp, r0 = (it % items_per_exp) * GU_ROWS_PER_ITEM;
            const uint8_t *b = L.base[ids[e]];
            const PlaneMat G{L.gu_type, inter, hidden, {b + L.gate_off[0], b + L.gate_off[1], b + L.gate_off[2], b + L.gate_off[3]}};
            const PlaneMat U{L.gu_type, inter, hidden, {b + L.up_off[0], b + L.up_off[1], b + L.up_off[2], b + L.up_off[3]}};
            for (int r = r0; r < r0 + GU_ROWS_PER_ITEM; r += 2) {
                float gv[2], uv[2];
                plane_dot2(G, r, xq, gv);
                plane_dot2(U, r, xq, uv);
                h[e][r] = gv[0] / (1.0f + expf(-gv[0])) * uv[0];
                h[e][r + 1] = gv[1] / (1.0f + expf(-gv[1])) * uv[1];
            }
            done1.v.fetch_add(1, std::memory_order_release);
        }
        while (done1.v.load(std::memory_order_acquire) < n_items1) {
            if (job_seq.load(std::memory_order_relaxed) != job) return;
            _mm_pause();
        }
        if (prof_on && tid_is_leader) t_ph1 = now_s();
        if ((uint32_t)(next2.load(std::memory_order_relaxed) >> 32) != job) return;
        // every thread quantises all h vectors (tiny) instead of another barrier
        for (int e = 0; e < n; e++) quantize_q8k(h[e], hq_local + e * (inter / QK_K), inter);
        // phase 2: down rows, summed over the CPU experts
        while (claim(next2, job, n_items2, it)) {
            int r0 = it * DOWN_ROWS_PER_ITEM;
            for (int r = r0; r < r0 + DOWN_ROWS_PER_ITEM; r += 2) {
                float s0 = 0, s1 = 0;
                for (int e = 0; e < n; e++) {
                    const uint8_t *b = L.base[ids[e]];
                    const PlaneMat D{L.down_type, hidden, inter, {b + L.down_off[0], b + L.down_off[1], b + L.down_off[2], b + L.down_off[3]}};
                    float p[2];
                    plane_dot2(D, r, hq_local + e * (inter / QK_K), p);
                    s0 += w[e] * p[0];
                    s1 += w[e] * p[1];
                }
                mb->cpu_out[r] = s0;
                mb->cpu_out[r + 1] = s1;
            }
            if (done2.v.fetch_add(1, std::memory_order_acq_rel) == n_items2 - 1) {
                std::atomic_thread_fence(std::memory_order_seq_cst);
                mb->moe_flag.v = flag_value;
                if (prof_on) t_end = now_s();
            }
        }
    }

    void worker(int tid) {
        // SMT siblings are adjacent logical CPUs (0-1, 2-3, ...): use one
        // hardware thread per physical core first, then the siblings.
        {
            int ncpu = (int)std::thread::hardware_concurrency();
            int c = 2 * tid < ncpu ? 2 * tid : 2 * tid - ncpu + 1;
            if (getenv("QE_PIN_LINEAR")) c = tid;
            cpu_set_t cs;
            CPU_ZERO(&cs);
            CPU_SET(c % ncpu, &cs);
            if (!getenv("QE_NO_PIN")) pthread_setaffinity_np(pthread_self(), sizeof(cs), &cs);
        }
        alignas(64) static thread_local BlockQ8K hq_local[MB_TOPK * 4];
        uint32_t last_job = 0, last_flag = initial_flag;
        while (!quit.load(std::memory_order_relaxed)) {
            if (!active.load(std::memory_order_relaxed)) {
                std::unique_lock<std::mutex> lk(mu);
                cv.wait(lk, [&] { return active.load() || quit.load(); });
                continue;
            }
            if (tid == 0) {
                uint32_t f = mb->route_flag.v;
                if (f == last_flag) { _mm_pause(); continue; }
                std::atomic_thread_fence(std::memory_order_acquire);
                last_flag = f;
                double t0 = now_s();
                tid_is_leader = true;
                if (prof_on && n_jobs > 0 && t_end > t_ph1) { acc_ph1 += t_ph1 - t_pub; acc_ph2 += t_end - t_ph1; }
                layer = (int)(f & 0xff);
                n = mb->n_cpu;
                for (int i = 0; i < n; i++) { ids[i] = mb->cpu_ids[i]; w[i] = mb->cpu_w[i]; }
                flag_value = f;
                quantize_q8k(mb->xn, xq, hidden);
                n_items1 = n * (inter / GU_ROWS_PER_ITEM);
                n_items2 = hidden / DOWN_ROWS_PER_ITEM;
                uint32_t js = job_seq.load(std::memory_order_relaxed) + 1;
                done1.v.store(0, std::memory_order_relaxed);
                done2.v.store(0, std::memory_order_relaxed);
                next1.store((uint64_t)js << 32, std::memory_order_relaxed);
                next2.store((uint64_t)js << 32, std::memory_order_relaxed);
                job_seq.store(js, std::memory_order_release);
                if (prof_on) { t_pub = now_s(); acc_q += t_pub - t0; n_jobs++; }
                last_job = js;
                run_job(js, hq_local);
                busy.store(busy.load() + (now_s() - t0));
            } else {
                uint32_t js = job_seq.load(std::memory_order_acquire);
                if (js == last_job) { _mm_pause(); continue; }
                last_job = js;
                run_job(js, hq_local);
            }
        }
    }
};

CpuMoe::CpuMoe() : d(new CpuMoeImpl) {}
CpuMoe::~CpuMoe() { stop(); delete d; }

void CpuMoe::start(int nthreads, Mailbox *mb, const std::vector<CpuExpertLayer> *layers, int hidden, int inter) {
    d->nthreads = nthreads;
    d->mb = mb;
    d->layers = layers;
    d->hidden = hidden;
    d->inter = inter;
    d->initial_flag = mb->route_flag.v;
    for (int i = 0; i < nthreads; i++) d->threads.emplace_back([this, i] { d->worker(i); });
}

void CpuMoe::stop() {
    if (d->threads.empty()) return;
    if (d->prof_on && d->n_jobs > 1)
        fprintf(stderr, "cpu moe: %ld jobs, avg setup %.1f us, phase1 (gate/up) %.1f us, phase2 (down) %.1f us\n", d->n_jobs,
                d->acc_q / d->n_jobs * 1e6, d->acc_ph1 / (d->n_jobs - 1) * 1e6, d->acc_ph2 / (d->n_jobs - 1) * 1e6);
    d->quit = true;
    {
        std::lock_guard<std::mutex> lk(d->mu);
        d->cv.notify_all();
    }
    for (auto &t : d->threads) t.join();
    d->threads.clear();
}

void CpuMoe::set_active(bool on) {
    if (d->active.load() == on) return;
    std::lock_guard<std::mutex> lk(d->mu);
    d->active = on;
    d->cv.notify_all();
}

double CpuMoe::busy_seconds() const { return d->busy.load(); }

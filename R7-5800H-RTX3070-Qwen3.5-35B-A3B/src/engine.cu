#include "engine.h"
#include "gguf.h"
#include "quants.h"
#include "cpu_moe.h"
#include "kernels.cuh"
#include "prefill.cuh"
#include <condition_variable>
#include <functional>
#include <mutex>
#include "iq_tables.h"
#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <thread>
#include <sys/mman.h>
#include <unistd.h>

#define CK(x)                                                                                                   \
    do {                                                                                                        \
        cudaError_t e_ = (x);                                                                                   \
        if (e_ != cudaSuccess) {                                                                                \
            fprintf(stderr, "CUDA error %s at %s:%d: %s\n", cudaGetErrorString(e_), __FILE__, __LINE__, #x);   \
            exit(1);                                                                                            \
        }                                                                                                       \
    } while (0)

static double now_s() {
    return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count();
}

struct LayerDev {
    bool full;
    const float *attn_norm, *post_norm;
    // linear attention
    MatDev w_qkv, w_z, w_alpha, w_beta, w_out;
    const float *conv_w, *ssm_a, *dt_bias, *ssm_norm;
    float *conv_state, *ssm_state;
    // full attention
    MatDev wq, wk, wv, wo;
    const float *q_norm, *k_norm;
    __half *kc, *vc;
    // moe
    const float *router, *shgate;
    MatDev sh_gate, sh_up, sh_down;
    uint32_t gu_type, down_type;
    PlaneLayout gu_layout, down_layout;
    size_t slot_bytes;
    int n_slots, n_static = 0, n_dyn = 0;
    uint8_t *slots;
    std::vector<int16_t> slot_of;          // initial (static) placement
    size_t raw_bytes = 0, raw_gu_bytes = 0; // GGUF bytes of one expert (gate+up+down), gate
    // dynamic cache bookkeeping (uploader thread only)
    std::vector<int> dyn_expert;           // expert in dynamic slot k (-1 = free)
    std::vector<uint32_t> dyn_last;        // last token seq that used it
    std::vector<uint8_t> dyn_busy;         // upload in progress
    MatDev rel_gate, rel_up, rel_down;
};

struct EngineImpl {
    EngineOptions opt;
    Gguf g;
    int n_layer = 40, n_vocab = 0, hidden = HID;
    float eps = 1e-6f, theta = 1e7f;
    std::vector<LayerDev> L;
    MatDev head;
    const float *out_norm = nullptr;
    // embeddings stay in host RAM
    uint8_t *embd = nullptr;
    uint32_t embd_type = 0;
    size_t embd_row_bytes = 0;
    size_t embd_copy_bytes = 0; // > 0: embd is a private copy (munmap on exit)
    // device buffers
    float *x, *xn, *qkv, *z, *ab, *kbuf, *vbuf, *rlogits, *moe_out, *d_logits, *att_part;
    ActQ8 act_x, act_wide, hq[TOPK + 1];
    Route *routes;
    Ctrl *ctrl;
    unsigned int *counts;
    // host mapped
    Mailbox *mb = nullptr, *mb_dev = nullptr;
    float *host_logits = nullptr, *host_logits_dev = nullptr;
    // CPU experts
    std::vector<CpuExpertLayer> cpu_layers;
    uint8_t *cpu_arena = nullptr;
    size_t cpu_arena_bytes = 0;
    CpuMoe cpu;
    int n_threads = 8;
    // dynamic expert cache
    int n_dyn = 0, n_stage = 0;
    size_t stage_slot_bytes = 0;
    uint8_t *up_stage_dev = nullptr, *up_stage_host = nullptr;
    cudaStream_t up_stream = nullptr;
    std::vector<cudaEvent_t> up_ev;
    int16_t *slot_map = nullptr, *slot_map_dev = nullptr;
    uint8_t *dyn_region = nullptr;
    size_t dyn_stride = 0, dyn_region_bytes = 0;
    uint8_t *dyn_slot(int l, int k) { return dyn_region + ((size_t)l * n_dyn + k) * dyn_stride; }
    std::thread uploader;
    std::atomic<bool> up_quit{false};
    std::atomic<long> n_uploads{0};

    struct UpJob { int l, e, k, stage; uint32_t wait_seq; uint32_t batch; bool flying; };
    unsigned int *up_counter = nullptr;
    uint32_t *up_done = nullptr, *up_done_dev = nullptr;

    void uploader_main() {
        std::vector<UpJob> jobs;
        std::vector<uint8_t> stage_busy(n_stage, 0);
        std::vector<std::vector<uint8_t>> loading(n_layer, std::vector<uint8_t>(N_EXP, 0));
        std::vector<std::pair<int, int>> queue;
        // admission: an expert is uploaded only after it missed twice within
        // the last `win` tokens (one-off experts would just pollute the cache)
        std::vector<std::vector<uint32_t>> last_miss(n_layer, std::vector<uint32_t>(N_EXP, 0));
        const uint32_t win = (uint32_t)opt.cache_admit_window;
        uint32_t last_tok = mb->out_flag.v;
        volatile int16_t *sm = slot_map;
        while (!up_quit.load(std::memory_order_relaxed)) {
            if (up_pause_req.load()) {
                // finish in-flight DMAs, drop the queue, empty the cache
                cudaStreamSynchronize(up_stream);
                for (auto &j : jobs) {
                    if (j.stage >= 0) stage_busy[j.stage] = 0;
                    loading[j.l][j.e] = 0;
                    L[j.l].dyn_busy[j.k] = 0;
                }
                jobs.clear();
                queue.clear();
                for (int l = 0; l < n_layer; l++) {
                    LayerDev &ly = L[l];
                    for (int k = 0; k < ly.n_dyn; k++) {
                        if (ly.dyn_expert[k] >= 0) sm[l * N_EXP + ly.dyn_expert[k]] = -1;
                        ly.dyn_expert[k] = -1;
                        ly.dyn_busy[k] = 0;
                    }
                }
                up_paused = 1;
                while (up_pause_req.load() && !up_quit.load()) usleep(100);
                up_paused = 0;
                last_tok = mb->out_flag.v;
                continue;
            }
            bool work = false;
            uint32_t done = mb->out_flag.v;
            if (done != last_tok) {
                // routing of the token that just completed (double-buffered by parity)
                std::vector<std::pair<int, int>> fresh;
                for (int l = 0; l < n_layer; l++) {
                    LayerDev &ly = L[l];
                    for (int k = 0; k < TOPK; k++) {
                        int e = mb->sel[done & 1][l][k];
                        if (e < 0 || e >= N_EXP) continue;
                        int s = sm[l * N_EXP + e];
                        if (s >= ly.n_static) ly.dyn_last[s - ly.n_static] = done;
                        else if (s < 0 && !loading[l][e]) {
                            uint32_t pm = last_miss[l][e];
                            last_miss[l][e] = done;
                            if (win == 0 || (pm != 0 && done - pm <= win)) fresh.push_back({l, e});
                        }
                    }
                }
                for (auto &q : queue) if (fresh.size() < 256) fresh.push_back(q);
                queue.swap(fresh);
                last_tok = done;
                work = true;
            }
            // finished uploads -> publish the slots
            for (size_t i = 0; i < jobs.size();) {
                UpJob &j = jobs[i];
                if (j.flying && cudaEventQuery(up_ev[j.stage]) == cudaSuccess) {
                    LayerDev &ly = L[j.l];
                    ly.dyn_expert[j.k] = j.e;
                    ly.dyn_busy[j.k] = 0;
                    ly.dyn_last[j.k] = last_tok;
                    std::atomic_thread_fence(std::memory_order_seq_cst);
                    sm[j.l * N_EXP + j.e] = (int16_t)(ly.n_static + j.k);
                    loading[j.l][j.e] = 0;
                    stage_busy[j.stage] = 0;
                    n_uploads++;
                    jobs[i] = jobs.back();
                    jobs.pop_back();
                    work = true;
                } else i++;
            }
            // start uploads whose slot is safe to overwrite: memcpy into pinned
            // staging + one DMA straight into the slot (no kernel: under WSL a
            // kernel queued behind a DMA blocks the decode stream)
            for (auto &j : jobs) {
                if (j.flying) continue;
                if ((int32_t)(mb->out_flag.v - j.wait_seq) < 0) continue;
                int st = -1;
                for (int k = 0; k < n_stage; k++) if (!stage_busy[k]) { st = k; break; }
                if (st < 0) break;
                LayerDev &ly = L[j.l];
                j.stage = st;
                stage_busy[st] = 1;
                uint8_t *hs = up_stage_host + (size_t)st * stage_slot_bytes;
                memcpy(hs, cpu_layers[j.l].base[j.e], ly.slot_bytes);
                uint8_t *slot = dyn_slot(j.l, j.k);
                CK(cudaMemcpyAsync(slot, hs, ly.slot_bytes, cudaMemcpyHostToDevice, up_stream));
                CK(cudaEventRecord(up_ev[st], up_stream));
                cudaStreamQuery(up_stream); // flush (WSL)
                j.flying = true;
                work = true;
            }
            // new jobs from the queue
            while (!queue.empty() && (int)jobs.size() < 160) {
                auto [l, e] = queue.front();
                queue.erase(queue.begin());
                if (sm[l * N_EXP + e] >= 0 || loading[l][e]) continue;
                LayerDev &ly = L[l];
                int victim = -1;
                for (int k = 0; k < ly.n_dyn; k++)
                    if (!ly.dyn_busy[k] && ly.dyn_expert[k] < 0) { victim = k; break; }
                if (victim < 0) {
                    uint32_t best = 0xffffffffu;
                    for (int k = 0; k < ly.n_dyn; k++)
                        if (!ly.dyn_busy[k] && ly.dyn_last[k] != last_tok && ly.dyn_last[k] < best) { best = ly.dyn_last[k]; victim = k; }
                }
                if (victim < 0) continue;
                UpJob j{l, e, victim, -1, 0, 0, false};
                if (ly.dyn_expert[victim] >= 0) {
                    sm[l * N_EXP + ly.dyn_expert[victim]] = -1;
                    std::atomic_thread_fence(std::memory_order_seq_cst);
                    // a token in flight may still use the old mapping: wait for it
                    j.wait_seq = mb->out_flag.v + 1;
                    ly.dyn_expert[victim] = -1;
                } else {
                    j.wait_seq = mb->out_flag.v;
                }
                ly.dyn_busy[victim] = 1;
                loading[l][e] = 1;
                jobs.push_back(j);
                work = true;
            }
            if (!work) usleep(50);
        }
        cudaStreamSynchronize(up_stream);
    }


    // ---- simple fork/join pool for prefill CPU work --------------------------
    struct Pool {
        std::vector<std::thread> th;
        std::mutex mu;
        std::condition_variable cv, cv_done;
        std::function<void(int)> fn;
        std::atomic<int> next{0};
        int n = 0, gen = 0, active = 0;
        bool quit = false;
        void start(int nt) {
            for (int i = 0; i < nt; i++)
                th.emplace_back([this] {
                    int seen = 0;
                    for (;;) {
                        std::function<void(int)> f;
                        int total;
                        {
                            std::unique_lock<std::mutex> lk(mu);
                            cv.wait(lk, [&] { return quit || gen != seen; });
                            if (quit) return;
                            seen = gen;
                            f = fn;
                            total = n;
                        }
                        for (;;) {
                            int i = next.fetch_add(1);
                            if (i >= total) break;
                            f(i);
                        }
                        std::lock_guard<std::mutex> lk(mu);
                        if (--active == 0) cv_done.notify_all();
                    }
                });
        }
        void run(int count, std::function<void(int)> f) {
            if (count <= 0) return;
            std::unique_lock<std::mutex> lk(mu);
            fn = std::move(f);
            n = count;
            next = 0;
            active = (int)th.size();
            gen++;
            cv.notify_all();
            cv_done.wait(lk, [&] { return active == 0; });
        }
        void stop() {
            {
                std::lock_guard<std::mutex> lk(mu);
                quit = true;
                cv.notify_all();
            }
            for (auto &t : th) t.join();
            th.clear();
        }
    } pool;

    // ---- uploader pause (prefill borrows the dynamic slot region) -------------
    std::atomic<int> up_pause_req{0}, up_paused{0};

    // ---- batched prefill ----------------------------------------------------
    int PC = 512; // tokens per chunk
    bool pf_ready = false;
    float *px, *pxn, *pqkv, *pz, *pab, *pkv, *plog, *pg, *pu, *pwt, *pshw, *pcpu, *ppw;
    int8_t *paq, *poq, *phq;
    float2 *paqs, *poqs, *phqs;
    int16_t *pids;
    int *ptok, *pcpu_tok;
    GJob *pjobs;
    GTile *ptiles;
    uint8_t *pstage;
    int pstage_cap = 0;
    // pinned host side
    float *h_emb = nullptr, *h_xn, *h_wt, *h_shw, *h_cpu, *h_pw;
    int16_t *h_ids;
    int *h_tok, *h_cpu_tok;
    GJob *h_jobs;
    GTile *h_tiles;
    uint8_t *h_stage = nullptr;
    int h_stage_cap = 0;
    cudaEvent_t pf_ev, pf_t0, pf_t1;
    std::vector<cudaEvent_t> pf_bev;

    bool prefill_setup() {
        if (pf_ready) return true;
        if (n_dyn <= 0) return false;
        // carve buffers out of the dynamic slot region
        uint8_t *p = dyn_region;
        auto take = [&](size_t n) { uint8_t *r = p; p += (n + 255) & ~(size_t)255; return r; };
        const int C = PC, P = C * (TOPK + 1);
        px = (float *)take((size_t)C * HID * 4);
        pxn = (float *)take((size_t)C * HID * 4);
        pqkv = (float *)take((size_t)C * 8192 * 4);
        pz = (float *)take((size_t)C * 4096 * 4);
        pab = (float *)take((size_t)C * 64 * 4);
        pkv = (float *)take((size_t)C * 1024 * 4);
        plog = (float *)take((size_t)C * 264 * 4);
        pg = (float *)take((size_t)P * FF * 4);
        pu = (float *)take((size_t)P * FF * 4);
        pwt = (float *)take((size_t)C * TOPK * 4);
        pshw = (float *)take((size_t)C * 4);
        pcpu = (float *)take((size_t)C * HID * 4);
        ppw = (float *)take((size_t)P * 4);
        paq = (int8_t *)take((size_t)C * HID);
        paqs = (float2 *)take((size_t)C * (HID / 32) * 8);
        poq = (int8_t *)take((size_t)C * 4096);
        poqs = (float2 *)take((size_t)C * 128 * 8);
        phq = (int8_t *)take((size_t)P * FF);
        phqs = (float2 *)take((size_t)P * (FF / 32) * 8);
        pids = (int16_t *)take((size_t)C * TOPK * 2);
        ptok = (int *)take((size_t)P * 4);
        pcpu_tok = (int *)take((size_t)C * 4);
        pjobs = (GJob *)take(sizeof(GJob) * (N_EXP + 2));
        ptiles = (GTile *)take(sizeof(GTile) * (P / MM_TT + N_EXP + 8));
        size_t used = p - dyn_region;
        if (used + 64 * dyn_stride > dyn_region_bytes) return false;
        pstage = p;
        pstage_cap = (int)std::min<size_t>(N_EXP, (dyn_region_bytes - used) / dyn_stride);
        h_stage_cap = std::min(pstage_cap, 160);
        CK(cudaHostAlloc((void **)&h_emb, (size_t)C * HID * 4, cudaHostAllocDefault));
        CK(cudaHostAlloc((void **)&h_xn, (size_t)C * HID * 4, cudaHostAllocDefault));
        CK(cudaHostAlloc((void **)&h_cpu, (size_t)C * HID * 4, cudaHostAllocDefault));
        CK(cudaHostAlloc((void **)&h_wt, (size_t)C * TOPK * 4, cudaHostAllocDefault));
        CK(cudaHostAlloc((void **)&h_shw, (size_t)C * 4, cudaHostAllocDefault));
        CK(cudaHostAlloc((void **)&h_pw, (size_t)P * 4, cudaHostAllocDefault));
        CK(cudaHostAlloc((void **)&h_ids, (size_t)C * TOPK * 2, cudaHostAllocDefault));
        CK(cudaHostAlloc((void **)&h_tok, (size_t)P * 4, cudaHostAllocDefault));
        CK(cudaHostAlloc((void **)&h_cpu_tok, (size_t)C * 4, cudaHostAllocDefault));
        CK(cudaHostAlloc((void **)&h_jobs, sizeof(GJob) * (N_EXP + 2), cudaHostAllocDefault));
        CK(cudaHostAlloc((void **)&h_tiles, sizeof(GTile) * (P / MM_TT + N_EXP + 8), cudaHostAllocDefault));
        if (cudaHostAlloc((void **)&h_stage, (size_t)h_stage_cap * dyn_stride, cudaHostAllocDefault) != cudaSuccess) {
            h_stage_cap = 32;
            CK(cudaHostAlloc((void **)&h_stage, (size_t)h_stage_cap * dyn_stride, cudaHostAllocDefault));
        }
        CK(cudaEventCreateWithFlags(&pf_ev, cudaEventDisableTiming));
        CK(cudaEventCreate(&pf_t0));
        CK(cudaEventCreate(&pf_t1));
        pf_bev.resize(64);
        for (auto &e : pf_bev) CK(cudaEventCreateWithFlags(&e, cudaEventDisableTiming));
        CK(cudaFuncSetAttribute(k_mm, cudaFuncAttributeMaxDynamicSharedMemorySize, 96 * 1024));
        pool.start(n_threads);
        pf_ready = true;
        return true;
    }

    static size_t mm_smem(int cols) { return (size_t)MM_TT * cols + (size_t)MM_TT * (cols / 32) * 8; }

    void mm(const MatDev &m, const int8_t *aq, const float2 *ads, int ntok, float *y, int ldy, int mode) {
        MMArgs a{m, aq, ads, nullptr, y, ldy, ntok, mode, nullptr, nullptr};
        dim3 gr((m.rows + MM_RPB - 1) / MM_RPB, (ntok + MM_TT - 1) / MM_TT);
        k_mm<<<gr, 256, mm_smem(m.cols), stream>>>(a);
        pf_mark("mm");
    }
    bool pf_kt = getenv("QE_PF_KT") != nullptr;
    cudaEvent_t pf_e[64];
    const char *pf_n[64];
    int pf_k = 0;
    void pf_mark(const char *name) {
        if (!pf_kt) return;
        if (pf_k == 0) for (int i = 0; i < 64; i++) cudaEventCreate(&pf_e[i]);
        if (pf_k < 64) { pf_n[pf_k] = name; CK(cudaEventRecord(pf_e[pf_k++], stream)); }
    }
    void pf_report() {
        if (!pf_kt || pf_k < 2) return;
        CK(cudaStreamSynchronize(stream));
        for (int i = 1; i < pf_k; i++) { float ms; cudaEventElapsedTime(&ms, pf_e[i - 1], pf_e[i]); fprintf(stderr, "  %-14s %7.2f ms\n", pf_n[i], ms); }
        pf_k = 0;
    }

    // run the (CPU-side) experts of one token: out = sum_e w_e * expert_e(x)
    void cpu_token_experts(int l, const float *xrow, const int *ids, const float *ws, int n, float *out) {
        const CpuExpertLayer &L = cpu_layers[l];
        alignas(64) BlockQ8K xq[HID / QK_K], hq[FF / QK_K];
        alignas(64) float h[FF];
        quantize_q8k(xrow, xq, HID);
        for (int i = 0; i < HID; i++) out[i] = 0;
        for (int k = 0; k < n; k++) {
            const uint8_t *b = L.base[ids[k]];
            const PlaneMat G{L.gu_type, FF, HID, {b + L.gate_off[0], b + L.gate_off[1], b + L.gate_off[2], b + L.gate_off[3]}};
            const PlaneMat U{L.gu_type, FF, HID, {b + L.up_off[0], b + L.up_off[1], b + L.up_off[2], b + L.up_off[3]}};
            const PlaneMat D{L.down_type, HID, FF, {b + L.down_off[0], b + L.down_off[1], b + L.down_off[2], b + L.down_off[3]}};
            for (int r = 0; r < FF; r += 2) {
                float gv[2], uv[2];
                plane_dot2(G, r, xq, gv);
                plane_dot2(U, r, xq, uv);
                h[r] = gv[0] / (1.0f + expf(-gv[0])) * uv[0];
                h[r + 1] = gv[1] / (1.0f + expf(-gv[1])) * uv[1];
            }
            quantize_q8k(h, hq, FF);
            for (int r = 0; r < HID; r += 2) {
                float p[2];
                plane_dot2(D, r, hq, p);
                out[r] += ws[k] * p[0];
                out[r + 1] += ws[k] * p[1];
            }
        }
    }

    double pf_t_dense = 0, pf_t_moe = 0;
    // cost model for the prefill expert split (wall time, adapted online)
    double pf_t_up = 0.30e-3, pf_t_pair = 0.06e-3;

    void prefill_chunk(const int *tokens, int C) {
        const int pos0 = pos;
        // embeddings
        for (int t = 0; t < C; t++) dequant_row(embd_type, embd + (size_t)tokens[t] * embd_row_bytes, h_emb + (size_t)t * HID, HID);
        CK(cudaMemcpyAsync(px, h_emb, (size_t)C * HID * 4, cudaMemcpyHostToDevice, stream));
        for (int l = 0; l < n_layer; l++) {
            LayerDev &ly = L[l];
            double td0 = now_s();
            pf_k = 0;
            pf_mark("start");
            k_norm_q8<<<C, 256, 0, stream>>>(px, ly.attn_norm, eps, pxn, paq, paqs);
            pf_mark("norm");
            if (!ly.full) {
                mm(ly.w_qkv, paq, paqs, C, pqkv, 8192, 0);
                mm(ly.w_z, paq, paqs, C, pz, 4096, 0);
                k_mm_f32<<<dim3(32, (C + 15) / 16), 256, 0, stream>>>((const float *)ly.w_alpha.p[0], HID, pxn, C, pab, 64);
                k_mm_f32<<<dim3(32, (C + 15) / 16), 256, 0, stream>>>((const float *)ly.w_beta.p[0], HID, pxn, C, pab + 32, 64);
                pf_mark("f32 ab");
                DeltaSeqArgs da{pqkv, pz, pab, ly.conv_w, ly.conv_state, ly.ssm_state, ly.ssm_a, ly.dt_bias, ly.ssm_norm, eps, poq, poqs, C, pos0};
                k_deltanet_seq<<<32, 512, 0, stream>>>(da);
                pf_mark("deltanet_seq");
                mm(ly.w_out, poq, poqs, C, px, HID, 1);
            } else {
                mm(ly.wq, paq, paqs, C, pqkv, 8192, 0);
                mm(ly.wk, paq, paqs, C, pkv, 1024, 0);
                mm(ly.wv, paq, paqs, C, pkv + 512, 1024, 0);
                AttnSeqArgs aa{pqkv, pkv, pkv + 512, 1024, ly.q_norm, ly.k_norm, ly.kc, ly.vc, eps, theta, C, pos0, poq, poqs};
                k_attn_prep_seq<<<dim3(C, 18), 256, 0, stream>>>(aa);
                pf_mark("attn_prep");
                k_attn_seq<<<dim3(16, C), 256, 0, stream>>>(aa);
                pf_mark("attn_seq");
                mm(ly.wo, poq, poqs, C, px, HID, 1);
            }
            if (l == 2 || l == 3) pf_report();
            if (getenv("QE_PF_VERBOSE")) {
                CK(cudaStreamSynchronize(stream));
                fprintf(stderr, "layer %d dense %.1f ms | ", l, (now_s() - td0) * 1e3);
            }
            // ---- MoE ----
            k_norm_q8<<<C, 256, 0, stream>>>(px, ly.post_norm, eps, pxn, paq, paqs);
            k_mm_f32<<<dim3(N_EXP, (C + 15) / 16), 256, 0, stream>>>(ly.router, HID, pxn, C, plog, 264);
            k_mm_f32<<<dim3(1, (C + 15) / 16), 256, 0, stream>>>(ly.shgate, HID, pxn, C, plog + N_EXP, 264);
            k_topk_seq<<<(C + 7) / 8, 256, 0, stream>>>(plog, C, pids, pwt, pshw);
            CK(cudaMemcpyAsync(h_ids, pids, (size_t)C * TOPK * 2, cudaMemcpyDeviceToHost, stream));
            CK(cudaMemcpyAsync(h_wt, pwt, (size_t)C * TOPK * 4, cudaMemcpyDeviceToHost, stream));
            CK(cudaMemcpyAsync(h_shw, pshw, (size_t)C * 4, cudaMemcpyDeviceToHost, stream));
            CK(cudaMemcpyAsync(h_xn, pxn, (size_t)C * HID * 4, cudaMemcpyDeviceToHost, stream));
            CK(cudaStreamSynchronize(stream));
            double tm0 = now_s();
            // group (token, weight) pairs by expert
            std::vector<int> cnt(N_EXP, 0);
            for (int i = 0; i < C * TOPK; i++) cnt[h_ids[i]]++;
            for (int i = 0; i < C * TOPK; i++) counts_host_add(l, h_ids[i]);
            const volatile int16_t *sm = slot_map + (size_t)l * N_EXP;
            // decide: resident (static slot) / upload / CPU
            std::vector<int> nonres;
            for (int e = 0; e < N_EXP; e++)
                if (cnt[e] > 0 && !(sm[e] >= 0 && sm[e] < ly.n_static)) nonres.push_back(e);
            std::sort(nonres.begin(), nonres.end(), [&](int a, int b) { return cnt[a] > cnt[b]; });
            const double t_up = pf_t_up, t_pair = pf_t_pair;
            double cpu_t = 0;
            for (int e : nonres) cpu_t += cnt[e] * t_pair;
            int n_up = 0;
            double dma_t = 0;
            for (int e : nonres) {
                if (n_up >= pstage_cap) break;
                if (dma_t + t_up >= cpu_t) break;
                dma_t += t_up;
                cpu_t -= cnt[e] * t_pair;
                n_up++;
            }
            std::vector<uint8_t> where(N_EXP, 0); // 1 resident, 2 upload, 3 cpu
            for (int e = 0; e < N_EXP; e++) if (cnt[e] > 0) where[e] = (sm[e] >= 0 && sm[e] < ly.n_static) ? 1 : 3;
            std::vector<int> up_list(nonres.begin(), nonres.begin() + n_up);
            std::vector<int> up_idx(N_EXP, -1);
            for (int i = 0; i < n_up; i++) { where[up_list[i]] = 2; up_idx[up_list[i]] = i; }
            // build GPU jobs: resident first (can start immediately), shared, then uploaded
            int nj = 0, np = 0, ntl = 0, nj_first = 0, ntl_first = 0;
            std::vector<int> pair0(N_EXP, -1);
            auto add_job = [&](const uint8_t *base, int e) {
                GJob &j = h_jobs[nj];
                j.g = slot_mat_host(ly.rel_gate, base);
                j.u = slot_mat_host(ly.rel_up, base);
                j.d = slot_mat_host(ly.rel_down, base);
                j.pair0 = np;
                j.n = cnt[e];
                pair0[e] = np;
                np += cnt[e];
                for (int t0 = 0; t0 < j.n; t0 += MM_TT) h_tiles[ntl++] = {nj, t0};
                nj++;
            };
            for (int e = 0; e < N_EXP; e++)
                if (where[e] == 1) add_job(ly.slots + (size_t)sm[e] * ly.slot_bytes, e);
            {   // shared expert: all tokens
                GJob &j = h_jobs[nj];
                j.g = ly.sh_gate;
                j.u = ly.sh_up;
                j.d = ly.sh_down;
                j.pair0 = np;
                j.n = C;
                for (int t = 0; t < C; t++) { h_tok[np + t] = t; h_pw[np + t] = h_shw[t]; }
                np += C;
                for (int t0 = 0; t0 < C; t0 += MM_TT) h_tiles[ntl++] = {nj, t0};
                nj++;
            }
            nj_first = nj;
            ntl_first = ntl;
            for (int i = 0; i < n_up; i++) add_job(pstage + (size_t)i * dyn_stride, up_list[i]);
            // fill pairs
            std::vector<int> fill(N_EXP, 0);
            std::vector<std::vector<int>> cpu_ids(C);
            std::vector<std::vector<float>> cpu_w(C);
            for (int t = 0; t < C; t++)
                for (int k = 0; k < TOPK; k++) {
                    int e = h_ids[t * TOPK + k];
                    float w = h_wt[t * TOPK + k];
                    if (where[e] == 3) { cpu_ids[t].push_back(e); cpu_w[t].push_back(w); continue; }
                    int pidx = pair0[e] + fill[e]++;
                    h_tok[pidx] = t;
                    h_pw[pidx] = w;
                }
            CK(cudaMemcpyAsync(pjobs, h_jobs, sizeof(GJob) * nj, cudaMemcpyHostToDevice, stream));
            CK(cudaMemcpyAsync(ptiles, h_tiles, sizeof(GTile) * ntl, cudaMemcpyHostToDevice, stream));
            CK(cudaMemcpyAsync(ptok, h_tok, (size_t)np * 4, cudaMemcpyHostToDevice, stream));
            CK(cudaMemcpyAsync(ppw, h_pw, (size_t)np * 4, cudaMemcpyHostToDevice, stream));
            GroupArgs ga{pjobs, ptiles, paq, paqs, ptok, ppw, pg, pu, phq, phqs, px};
            auto run_jobs = [&](int tl0, int tl1, int p_lo, int p_hi) {
                if (tl1 <= tl0) return;
                GroupArgs g2 = ga;
                g2.tiles = ptiles + tl0;
                k_moe_gu_grouped<<<dim3(2 * FF / MM_RPB, tl1 - tl0), 256, mm_smem(HID), stream>>>(g2);
                k_swiglu_q8<<<p_hi - p_lo, 128, 0, stream>>>(pg + (size_t)p_lo * FF, pu + (size_t)p_lo * FF, p_hi - p_lo,
                                                            phq + (size_t)p_lo * FF, phqs + (size_t)p_lo * (FF / 32));
                k_moe_down_grouped<<<dim3(HID / MM_RPB, tl1 - tl0), 256, mm_smem(FF), stream>>>(g2);
            };
            const int np_first = n_up ? pair0[up_list[0]] : np;
            run_jobs(0, ntl_first, 0, np_first);
            cudaStreamQuery(stream);
            // uploads: arena -> pinned staging (parallel) -> DMA, in batches
            double tu0 = now_s();
            if (n_up) CK(cudaEventRecord(pf_t0, up_stream));
            {
                // pipelined: memcpy batch i+1 (pool) while batch i is DMA'd; the
                // pinned staging ring is h_stage_cap experts, reused per batch
                const int B = 16;
                std::vector<cudaEvent_t> &bev = pf_bev;
                int nb = (n_up + B - 1) / B, ring = std::max(1, h_stage_cap / B);
                for (int b = 0; b < nb; b++) {
                    int b0 = b * B, b1 = std::min(n_up, b0 + B);
                    int slot = b % ring;
                    if (b >= ring) CK(cudaEventSynchronize(bev[slot]));
                    uint8_t *hs = h_stage + (size_t)slot * B * dyn_stride;
                    pool.run(b1 - b0, [&](int i) {
                        memcpy(hs + (size_t)i * dyn_stride, cpu_layers[l].base[up_list[b0 + i]], ly.slot_bytes);
                    });
                    CK(cudaMemcpyAsync(pstage + (size_t)b0 * dyn_stride, hs, (size_t)(b1 - b0) * dyn_stride,
                                       cudaMemcpyHostToDevice, up_stream));
                    CK(cudaEventRecord(bev[slot], up_stream));
                    cudaStreamQuery(up_stream);
                }
            }
            if (n_up) {
                CK(cudaEventRecord(pf_t1, up_stream));
                CK(cudaEventRecord(pf_ev, up_stream));
                CK(cudaStreamWaitEvent(stream, pf_ev, 0));
                run_jobs(ntl_first, ntl, np_first, np);
                cudaStreamQuery(stream);
            }
            double tu1 = now_s();
            // CPU experts (the low-count tail) while the GPU works
            int ncpu = 0;
            std::vector<int> cpu_rows;
            for (int t = 0; t < C; t++) if (!cpu_ids[t].empty()) cpu_rows.push_back(t);
            ncpu = (int)cpu_rows.size();
            pool.run(ncpu, [&](int i) {
                int t = cpu_rows[i];
                cpu_token_experts(l, h_xn + (size_t)t * HID, cpu_ids[t].data(), cpu_w[t].data(), (int)cpu_ids[t].size(),
                                  h_cpu + (size_t)i * HID);
            });
            double tc1 = now_s();
            int n_cpu_pairs = 0;
            for (auto &v : cpu_ids) n_cpu_pairs += (int)v.size();
            if (n_cpu_pairs > 32) pf_t_pair = 0.7 * pf_t_pair + 0.3 * (tc1 - tu1) / n_cpu_pairs;
            if (ncpu) {
                for (int i = 0; i < ncpu; i++) h_cpu_tok[i] = cpu_rows[i];
                CK(cudaMemcpyAsync(pcpu, h_cpu, (size_t)ncpu * HID * 4, cudaMemcpyHostToDevice, stream));
                CK(cudaMemcpyAsync(pcpu_tok, h_cpu_tok, (size_t)ncpu * 4, cudaMemcpyHostToDevice, stream));
                k_add_rows<<<ncpu, 256, 0, stream>>>(px, pcpu, pcpu_tok, ncpu);
            }
            (void)tu0;
            if (n_up > 8) {
                // DMA time per expert (the staging memcpy runs on the pool before it)
                CK(cudaEventSynchronize(pf_t1));
                float ms = 0;
                cudaEventElapsedTime(&ms, pf_t0, pf_t1);
                double per = (ms * 1e-3 + (tu1 - tu0)) / n_up;
                pf_t_up = 0.7 * pf_t_up + 0.3 * per;
            }
            CK(cudaStreamSynchronize(stream));
            pf_t_moe += now_s() - tm0;
            if (getenv("QE_PF_VERBOSE"))
                fprintf(stderr, "layer %d: [t_up %.0f us t_pair %.0f us] resident %d jobs, upload %d, cpu %d pairs (%d tokens), moe %.1f ms\n", l, pf_t_up * 1e6, pf_t_pair * 1e6, nj_first - 1, n_up,
                        (int)([&] { int c = 0; for (auto &v : cpu_ids) c += (int)v.size(); return c; })(), ncpu, (now_s() - tm0) * 1e3);
        }
        pos += C;
    }

    std::vector<uint32_t> host_counts;
    void counts_host_add(int l, int e) {
        if (host_counts.empty()) host_counts.assign((size_t)n_layer * N_EXP, 0);
        host_counts[(size_t)l * N_EXP + e]++;
    }
    static MatDev slot_mat_host(const MatDev &rel, const uint8_t *base) {
        MatDev m = rel;
        for (int i = 0; i < 4; i++) m.p[i] = base + (size_t)rel.p[i];
        return m;
    }

    // process a prompt: big chunks batched, returns argmax of the last token
    int prefill(const int *tokens, int n, float *logits) {
        if (n >= 16 && !getenv("QE_NO_BATCH")) disarm();
        if (n < 16 || !prefill_setup() || getenv("QE_NO_BATCH")) {
            int r = -1;
            for (int i = 0; i < n; i++) r = step(tokens[i], i == n - 1 ? logits : nullptr);
            return r;
        }
        if (pos + n > opt.max_ctx) { fprintf(stderr, "context full (%d)\n", opt.max_ctx); exit(1); }
        cpu.set_active(false);
        // pause the uploader and invalidate the dynamic cache (its memory is borrowed)
        if (uploader.joinable()) {
            up_pause_req = 1;
            while (!up_paused.load()) usleep(50);
        } else {
            for (int l = 0; l < n_layer; l++) {
                LayerDev &ly = L[l];
                for (int k = 0; k < ly.n_dyn; k++) {
                    if (ly.dyn_expert[k] >= 0) slot_map[l * N_EXP + ly.dyn_expert[k]] = -1;
                    ly.dyn_expert[k] = -1;
                }
            }
        }
        CK(cudaStreamSynchronize(stream));
        CK(cudaStreamSynchronize(up_stream));
        // all but the last token in batches; the last one through the decode graph (logits)
        int done = 0;
        while (n - 1 - done > 0) {
            int c = std::min(PC, n - 1 - done);
            if (c < 8) {
                for (int i = 0; i < c; i++) step_raw(tokens[done + i], nullptr);
            } else prefill_chunk(tokens + done, c);
            done += c;
        }
        up_pause_req = 0;
        return step(tokens[n - 1], logits);
    }

    // graph
    cudaStream_t stream;
    cudaGraphExec_t graph_exec = nullptr;
    uint32_t seq = 0;
    int pos = 0;
    EngineStats st;
    bool prof = getenv("QE_PROF") != nullptr;
    FILE *trace_f = getenv("QE_TRACE") ? fopen(getenv("QE_TRACE"), "wb") : nullptr;
    double prof_acc[8] = {0};
    double host_acc[4] = {0};
    long prof_n = 0;
    unsigned long long prev_head = 0;
    double gap_acc = 0;
    long gap_n = 0;
    void print_prof() {
        if (!prof || !prof_n) return;
        fprintf(stderr, "per token (us): attn+router %.0f | gpu experts %.0f | wait cpu %.0f | head %.0f | gpu total %.0f | host step %.0f | cpu experts/token %.1f\n",
                prof_acc[0] / prof_n, prof_acc[1] / prof_n, prof_acc[2] / prof_n, prof_acc[3] / prof_n, prof_acc[5] / prof_n, prof_acc[6] / prof_n, prof_acc[4] / prof_n);
        fprintf(stderr, "host (us/token): embedding %.1f | graph launch %.1f | flush %.1f\n", prof_acc[7] / prof_n, host_acc[0] / prof_n, host_acc[1] / prof_n);
        if (gap_n) fprintf(stderr, "GPU idle between tokens (head end -> next begin): %.1f us\n", gap_acc / gap_n);
    }
    size_t dev_bytes = 0;
    std::vector<void *> dev_allocs;

    void *dalloc(size_t n) {
        void *p;
        CK(cudaMalloc(&p, n));
        CK(cudaMemset(p, 0, n));
        dev_allocs.push_back(p);
        dev_bytes += n;
        return p;
    }

    // staging (pinned) for uploads
    uint8_t *stage = nullptr;
    size_t stage_bytes = 0;
    uint8_t *get_stage(size_t n) {
        if (n > stage_bytes) {
            if (stage) cudaFreeHost(stage);
            stage_bytes = std::max(n, (size_t)64 << 20);
            CK(cudaHostAlloc((void **)&stage, stage_bytes, cudaHostAllocDefault));
        }
        return stage;
    }

    const float *upload_f32(const std::string &name, int64_t expect = -1) {
        const GgufTensor &t = g.get(name);
        int64_t n = t.ne[0] * t.ne[1] * t.ne[2];
        if (t.type != GT_F32) { fprintf(stderr, "fatal: %s expected F32\n", name.c_str()); exit(1); }
        if (expect >= 0 && n != expect) { fprintf(stderr, "fatal: %s has %ld elements, expected %ld\n", name.c_str(), (long)n, (long)expect); exit(1); }
        float *d = (float *)dalloc(n * 4);
        CK(cudaMemcpy(d, t.data, n * 4, cudaMemcpyHostToDevice));
        g.drop_range(t.offset, t.nbytes);
        return d;
    }

    static MatDev mat_from(uint32_t type, int64_t rows, int64_t cols, const uint8_t *base, const PlaneLayout &pl) {
        MatDev m;
        m.type = (int)type;
        m.rows = (int)rows;
        m.cols = (int)cols;
        for (int i = 0; i < 4; i++) m.p[i] = base + pl.off[i];
        return m;
    }

    MatDev upload_mat(const std::string &name, int64_t rows, int64_t cols) {
        const GgufTensor &t = g.get(name);
        if (t.ne[0] != cols || t.ne[1] * t.ne[2] != rows) {
            fprintf(stderr, "fatal: %s shape [%ld,%ld] expected [%ld,%ld]\n", name.c_str(), (long)t.ne[0], (long)t.ne[1], (long)cols, (long)rows);
            exit(1);
        }
        PlaneLayout pl = gpu_plane_layout(t.type, rows, cols);
        uint8_t *d = (uint8_t *)dalloc(pl.bytes);
        // repack in chunks of rows to bound the staging size
        const int64_t rpc = std::max<int64_t>(1, ((int64_t)48 << 20) / (int64_t)ggml_row_bytes(t.type, cols)) / 256 * 256;
        if (rows <= rpc) {
            uint8_t *s = get_stage(pl.bytes);
            gpu_repack(t.type, t.data, rows, cols, s);
            CK(cudaMemcpy(d, s, pl.bytes, cudaMemcpyHostToDevice));
        } else {
            // planes are separate arrays indexed by row-major unit; repack chunks and scatter
            for (int64_t r0 = 0; r0 < rows; r0 += rpc) {
                int64_t nr = std::min(rpc, rows - r0);
                PlaneLayout cl = gpu_plane_layout(t.type, nr, cols);
                uint8_t *s = get_stage(cl.bytes);
                gpu_repack(t.type, t.data + r0 * ggml_row_bytes(t.type, cols), nr, cols, s);
                for (int p = 0; p < 4; p++) {
                    size_t full_sz = (p < 3 ? pl.off[p + 1] : pl.bytes) - pl.off[p];
                    if (full_sz == 0) continue;
                    // plane bytes are proportional to rows: exact plane size of 256 rows
                    PlaneLayout one = gpu_plane_layout(t.type, 256, cols);
                    size_t per_row_x256 = (p < 3 ? one.off[p + 1] : one.bytes) - one.off[p];
                    size_t exact256 = 0;
                    {
                        // recompute without alignment
                        size_t n = (size_t)256 * cols;
                        switch (t.type) {
                        case GT_Q8_0: exact256 = p == 0 ? n : p == 1 ? n / 16 : 0; break;
                        case GT_Q6_K: exact256 = p == 0 ? n / 2 : p == 1 ? n / 4 : p == 2 ? n / 16 : n / 128; break;
                        case GT_Q5_K: exact256 = p == 0 ? n / 2 : p == 1 ? n / 8 : p == 2 ? n / 16 : n / 64; break;
                        case GT_IQ3_XXS: exact256 = p == 0 ? n / 4 : p == 1 ? n / 8 : p == 2 ? n / 128 : 0; break;
                        case GT_IQ4_XS: exact256 = p == 0 ? n / 2 : p == 1 ? n / 32 : p == 2 ? n / 128 : 0; break;
                        default: exact256 = per_row_x256;
                        }
                    }
                    if (exact256 == 0) continue;
                    size_t chunk = exact256 / 256 * nr, off = exact256 / 256 * r0;
                    CK(cudaMemcpy(d + pl.off[p] + off, s + cl.off[p], chunk, cudaMemcpyHostToDevice));
                }
            }
        }
        g.drop_range(t.offset, t.nbytes);
        return mat_from(t.type, rows, cols, d, pl);
    }

    // ------------------------------------------------------------------
    bool load_profile(std::vector<double> &score) {
        std::string path = opt.profile_path;
        if (path.empty()) return false;
        FILE *f = fopen(path.c_str(), "rb");
        if (!f) return false;
        char magic[8];
        int nl = 0, ne = 0;
        bool ok = fread(magic, 1, 8, f) == 8 && memcmp(magic, "QEXPROF1", 8) == 0 && fread(&nl, 4, 1, f) == 1 &&
                  fread(&ne, 4, 1, f) == 1 && nl == n_layer && ne == N_EXP;
        std::vector<uint32_t> c(nl * ne);
        ok = ok && fread(c.data(), 4, c.size(), f) == c.size();
        fclose(f);
        if (!ok) return false;
        score.assign(c.begin(), c.end());
        return true;
    }

    bool load(const EngineOptions &o) {
        opt = o;
        double t0 = now_s();
        if (!g.open(o.model_path.c_str())) { fprintf(stderr, "cannot open %s\n", o.model_path.c_str()); return false; }
        auto archit = g.kv.find("general.architecture");
        if (archit == g.kv.end() || archit->second.s != "qwen35moe") {
            fprintf(stderr, "unsupported architecture (need qwen35moe)\n");
            return false;
        }
        n_layer = (int)g.get_int("qwen35moe.block_count");
        eps = (float)g.get_float("qwen35moe.attention.layer_norm_rms_epsilon", 1e-6);
        theta = (float)g.get_float("qwen35moe.rope.freq_base", 1e7);
        if (g.get_int("qwen35moe.embedding_length") != HID || g.get_int("qwen35moe.expert_count") != N_EXP ||
            g.get_int("qwen35moe.expert_used_count") != TOPK || g.get_int("qwen35moe.expert_feed_forward_length") != FF ||
            g.get_int("qwen35moe.attention.key_length") != 256 || g.get_int("qwen35moe.attention.head_count") != 16 ||
            g.get_int("qwen35moe.attention.head_count_kv") != 2 || g.get_int("qwen35moe.ssm.inner_size") != 4096 ||
            g.get_int("qwen35moe.ssm.state_size") != 128 || g.get_int("qwen35moe.ssm.group_count") != 16 ||
            g.get_int("qwen35moe.ssm.time_step_rank") != 32 || g.get_int("qwen35moe.rope.dimension_count") != 64) {
            fprintf(stderr, "model hyper-parameters differ from Qwen3.5-35B-A3B; this engine is specialised for it\n");
            return false;
        }
        int fai = (int)g.get_int("qwen35moe.full_attention_interval", 4);
        const GgufTensor &te = g.get("token_embd.weight");
        n_vocab = (int)te.ne[1];

        n_threads = o.cpu_threads > 0 ? o.cpu_threads : 12;

        CK(cudaSetDevice(0));
        CK(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking));
        // tables
        {
            uint2 sg[128];
            for (int i = 0; i < 128; i++) {
                uint8_t s = ksigns_iq2xs[i];
                uint32_t lo = 0, hi = 0;
                for (int j = 0; j < 4; j++) {
                    if ((s >> j) & 1) lo |= 0xffu << (8 * j);
                    if ((s >> (j + 4)) & 1) hi |= 0xffu << (8 * j);
                }
                sg[i] = make_uint2(lo, hi);
            }
            CK(cudaMemcpyToSymbol(d_iq3_grid, iq3xxs_grid, sizeof(iq3xxs_grid)));
            CK(cudaMemcpyToSymbol(d_iq3_signs, sg, sizeof(sg)));
            CK(cudaMemcpyToSymbol(c_kvalues_iq4nl, kvalues_iq4nl, 16));
        }
        // mapped host memory
        CK(cudaHostAlloc((void **)&mb, sizeof(Mailbox), cudaHostAllocMapped));
        memset((void *)mb, 0, sizeof(Mailbox));
        CK(cudaHostGetDevicePointer((void **)&mb_dev, mb, 0));
        CK(cudaHostAlloc((void **)&host_logits, (size_t)n_vocab * 4, cudaHostAllocMapped));
        CK(cudaHostGetDevicePointer((void **)&host_logits_dev, host_logits, 0));

        // ---- dense weights -------------------------------------------------
        if (o.verbose) fprintf(stderr, "loading dense weights to GPU...\n");
        L.resize(n_layer);
        char nm[128];
        auto T = [&](int l, const char *s) { snprintf(nm, sizeof nm, "blk.%d.%s", l, s); return std::string(nm); };
        for (int l = 0; l < n_layer; l++) {
            LayerDev &ly = L[l];
            ly.full = ((l + 1) % fai) == 0;
            ly.attn_norm = upload_f32(T(l, "attn_norm.weight"), HID);
            ly.post_norm = upload_f32(T(l, "post_attention_norm.weight"), HID);
            if (!ly.full) {
                ly.w_qkv = upload_mat(T(l, "attn_qkv.weight"), 8192, HID);
                ly.w_z = upload_mat(T(l, "attn_gate.weight"), 4096, HID);
                ly.w_alpha = upload_mat(T(l, "ssm_alpha.weight"), 32, HID);
                ly.w_beta = upload_mat(T(l, "ssm_beta.weight"), 32, HID);
                ly.w_out = upload_mat(T(l, "ssm_out.weight"), HID, 4096);
                ly.conv_w = upload_f32(T(l, "ssm_conv1d.weight"), 4 * 8192);
                ly.ssm_a = upload_f32(T(l, "ssm_a"), 32);
                ly.dt_bias = upload_f32(T(l, "ssm_dt.bias"), 32);
                ly.ssm_norm = upload_f32(T(l, "ssm_norm.weight"), 128);
                ly.conv_state = (float *)dalloc(2 * 3 * 8192 * 4);
                ly.ssm_state = (float *)dalloc(32 * 128 * 128 * 4);
            } else {
                ly.wq = upload_mat(T(l, "attn_q.weight"), 8192, HID);
                ly.wk = upload_mat(T(l, "attn_k.weight"), 512, HID);
                ly.wv = upload_mat(T(l, "attn_v.weight"), 512, HID);
                ly.wo = upload_mat(T(l, "attn_output.weight"), HID, 4096);
                ly.q_norm = upload_f32(T(l, "attn_q_norm.weight"), 256);
                ly.k_norm = upload_f32(T(l, "attn_k_norm.weight"), 256);
                ly.kc = (__half *)dalloc((size_t)o.max_ctx * 2 * 256 * 2);
                ly.vc = (__half *)dalloc((size_t)o.max_ctx * 2 * 256 * 2);
            }
            ly.router = upload_f32(T(l, "ffn_gate_inp.weight"), HID * N_EXP);
            ly.shgate = upload_f32(T(l, "ffn_gate_inp_shexp.weight"), HID);
            ly.sh_gate = upload_mat(T(l, "ffn_gate_shexp.weight"), FF, HID);
            ly.sh_up = upload_mat(T(l, "ffn_up_shexp.weight"), FF, HID);
            ly.sh_down = upload_mat(T(l, "ffn_down_shexp.weight"), HID, FF);
            const GgufTensor &tg = g.get(T(l, "ffn_gate_exps.weight"));
            const GgufTensor &tu = g.get(T(l, "ffn_up_exps.weight"));
            const GgufTensor &td = g.get(T(l, "ffn_down_exps.weight"));
            if (tg.type != tu.type) { fprintf(stderr, "fatal: gate/up expert types differ\n"); exit(1); }
            ly.gu_type = tg.type;
            ly.down_type = td.type;
            ly.gu_layout = gpu_plane_layout(tg.type, FF, HID);
            ly.down_layout = gpu_plane_layout(td.type, HID, FF);
            ly.slot_bytes = 2 * ly.gu_layout.bytes + ly.down_layout.bytes;
            ly.rel_gate = mat_from(tg.type, FF, HID, (const uint8_t *)0, ly.gu_layout);
            ly.rel_up = mat_from(tg.type, FF, HID, (const uint8_t *)ly.gu_layout.bytes, ly.gu_layout);
            ly.rel_down = mat_from(td.type, HID, FF, (const uint8_t *)(2 * ly.gu_layout.bytes), ly.down_layout);
        }
        out_norm = upload_f32("output_norm.weight", HID);
        head = upload_mat("output.weight", n_vocab, HID);

        // activations
        x = (float *)dalloc(HID * 4);
        xn = (float *)dalloc(HID * 4);
        qkv = (float *)dalloc(8192 * 4);
        z = (float *)dalloc(4096 * 4);
        ab = (float *)dalloc(64 * 4);
        kbuf = (float *)dalloc(512 * 4);
        vbuf = (float *)dalloc(512 * 4);
        rlogits = (float *)dalloc(264 * 4);
        moe_out = (float *)dalloc(HID * 4);
        d_logits = (float *)dalloc((size_t)n_vocab * 4);
        att_part = (float *)dalloc(16 * ATT_NSPLIT * 258 * 4);
        act_x.q = (int8_t *)dalloc(HID);
        act_x.ds = (float2 *)dalloc(HID / 32 * 8);
        act_wide.q = (int8_t *)dalloc(4096);
        act_wide.ds = (float2 *)dalloc(4096 / 32 * 8);
        for (int e = 0; e <= TOPK; e++) {
            hq[e].q = (int8_t *)dalloc(FF);
            hq[e].ds = (float2 *)dalloc(FF / 32 * 8);
        }
        routes = (Route *)dalloc(sizeof(Route) * n_layer);
        ctrl = (Ctrl *)dalloc(sizeof(Ctrl));
        counts = (unsigned int *)dalloc((size_t)n_layer * N_EXP * 4);

        // ---- expert placement ----------------------------------------------
        // VRAM for experts is split into static slots (chosen from the usage
        // profile, never evicted) and per-layer dynamic slots managed as an LRU
        // cache that is filled over PCIe with experts that just ran on the CPU.
        // Every non-static expert stays in RAM (CPU compute + upload source), so
        // free RAM bounds how many experts can be non-static.
        size_t free_b, total_b;
        CK(cudaMemGetInfo(&free_b, &total_b));
        size_t reserve = (size_t)o.vram_reserve_mb << 20;
        size_t max_raw = 0;
        for (auto &ly : L) {
            size_t raw = 2 * FF * ggml_row_bytes(ly.gu_type, HID) + HID * ggml_row_bytes(ly.down_type, FF);
            ly.raw_bytes = raw;
            ly.raw_gu_bytes = FF * ggml_row_bytes(ly.gu_type, HID);
            max_raw = std::max(max_raw, raw);
        }
        n_stage = o.dyn_slots > 0 ? 24 : 0;
        size_t stage_dev_bytes = 0;
        size_t budget = free_b > reserve + stage_dev_bytes ? free_b - reserve - stage_dev_bytes : 0;
        std::vector<double> score;
        bool have_prof = load_profile(score);
        if (!have_prof) {
            score.assign((size_t)n_layer * N_EXP, 0);
            for (int l = 0; l < n_layer; l++)
                for (int e = 0; e < N_EXP; e++) score[l * N_EXP + e] = 1.0 + (N_EXP - e) * 1e-6;
        }
        size_t avail = 0;
        {
            FILE *mf = fopen("/proc/meminfo", "r");
            char line[256];
            while (mf && fgets(line, sizeof line, mf)) {
                unsigned long long kb;
                if (sscanf(line, "MemAvailable: %llu kB", &kb) == 1) avail = (size_t)kb * 1024;
            }
            if (mf) fclose(mf);
        }
        const size_t headroom = (size_t)o.ram_headroom_mb << 20;
        const size_t embd_bytes = 0; // token embeddings are read from the mapped file (page cache)
        std::vector<int> order((size_t)n_layer * N_EXP);
        for (size_t i = 0; i < order.size(); i++) order[i] = (int)i;
        std::stable_sort(order.begin(), order.end(), [&](int a, int b) {
            return score[a] / L[a / N_EXP].slot_bytes > score[b] / L[b / N_EXP].slot_bytes;
        });
        if (!have_prof) {
            std::vector<int> rr;
            for (int e = 0; e < N_EXP; e++)
                for (int l = 0; l < n_layer; l++) rr.push_back(l * N_EXP + e);
            order = rr;
        }
        int dyn = std::max(0, o.dyn_slots);
        size_t cpu_bytes = 0;
        int n_static_tot = 0;
        for (;;) {
            size_t dyn_bytes = 0;
            for (auto &ly : L) dyn_bytes += (size_t)dyn * ly.slot_bytes;
            size_t sbudget = budget > dyn_bytes ? budget - dyn_bytes : 0;
            for (auto &ly : L) { ly.slot_of.assign(N_EXP, -1); ly.n_slots = 0; }
            size_t used = 0;
            n_static_tot = 0;
            for (int id : order) {
                LayerDev &ly = L[id / N_EXP];
                if (o.max_gpu_experts >= 0 && n_static_tot >= o.max_gpu_experts) break;
                if (used + ly.slot_bytes > sbudget) continue;
                used += ly.slot_bytes;
                ly.slot_of[id % N_EXP] = (int16_t)ly.n_slots++;
                n_static_tot++;
            }
            cpu_bytes = embd_bytes;
            for (auto &ly : L) cpu_bytes += (size_t)(N_EXP - ly.n_slots) * ((ly.slot_bytes + 4095) & ~(size_t)4095);
            if (dyn == 0 || cpu_bytes + headroom <= avail) break;
            dyn--; // not enough RAM to keep the extra non-static experts
        }
        if (cpu_bytes + headroom > avail && o.verbose)
            fprintf(stderr, "warning: experts need %.1f GB of RAM but only %.1f GB is available; expect swapping\n", cpu_bytes / 1e9,
                    avail / 1e9);
        for (auto &ly : L) { ly.n_static = ly.n_slots; ly.n_dyn = dyn; ly.n_slots += dyn; }
        n_dyn = dyn;
        // all dynamic slots in one region with a uniform stride (prefill borrows it)
        dyn_stride = 0;
        for (auto &ly : L) dyn_stride = std::max(dyn_stride, (ly.slot_bytes + 255) & ~(size_t)255);
        dyn_region_bytes = (size_t)n_dyn * n_layer * dyn_stride;
        dyn_region = n_dyn ? (uint8_t *)dalloc(dyn_region_bytes) : nullptr;
        double prof_cover = 0, prof_tot = 0;
        if (have_prof)
            for (int l = 0; l < n_layer; l++)
                for (int e = 0; e < N_EXP; e++) {
                    prof_tot += score[l * N_EXP + e];
                    if (L[l].slot_of[e] >= 0) prof_cover += score[l * N_EXP + e];
                }
        if (o.verbose) {
            fprintf(stderr, "dense weights + state on GPU: %.2f GB; experts: %d static on GPU", dev_bytes / 1e9, n_static_tot);
            if (have_prof) fprintf(stderr, " (profile hit rate %.1f%%)", 100.0 * prof_cover / prof_tot);
            else fprintf(stderr, " (no usage profile)");
            fprintf(stderr, " + %d dynamic cache slots per layer\n", dyn);
        }

        // ---- experts: GPU slots and CPU arena --------------------------------
        cpu_arena_bytes = (cpu_bytes + (2u << 20)) & ~(size_t)((2u << 20) - 1);
        cpu_arena = (uint8_t *)mmap(nullptr, cpu_arena_bytes, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
        if (cpu_arena == MAP_FAILED) { fprintf(stderr, "fatal: cannot allocate %.2f GB of RAM\n", cpu_arena_bytes / 1e9); exit(1); }
        madvise(cpu_arena, cpu_arena_bytes, MADV_HUGEPAGE);
        if (o.verbose) fprintf(stderr, "experts in RAM: %.2f GB; loading experts...\n", cpu_bytes / 1e9);
        size_t arena_off = 0;
        cpu_layers.resize(n_layer);
        CK(cudaHostAlloc((void **)&slot_map, (size_t)n_layer * N_EXP * 2, cudaHostAllocMapped));
        CK(cudaHostGetDevicePointer((void **)&slot_map_dev, slot_map, 0));
        for (int l = 0; l < n_layer; l++) {
            LayerDev &ly = L[l];
            const GgufTensor &tg = g.get(T(l, "ffn_gate_exps.weight"));
            const GgufTensor &tu = g.get(T(l, "ffn_up_exps.weight"));
            const GgufTensor &td = g.get(T(l, "ffn_down_exps.weight"));
            size_t gu_rb = ggml_row_bytes(ly.gu_type, HID), d_rb = ggml_row_bytes(ly.down_type, FF);
            size_t gu_mb = gu_rb * FF, d_mb = d_rb * HID;
            CpuExpertLayer &cl = cpu_layers[l];
            cl.gu_type = ly.gu_type;
            cl.down_type = ly.down_type;
            for (int i = 0; i < 4; i++) {
                cl.gate_off[i] = ly.gu_layout.off[i];
                cl.up_off[i] = ly.gu_layout.bytes + ly.gu_layout.off[i];
                cl.down_off[i] = 2 * ly.gu_layout.bytes + ly.down_layout.off[i];
            }
            cl.base.assign(N_EXP, nullptr);
            ly.slots = ly.n_static ? (uint8_t *)dalloc(ly.slot_bytes * ly.n_static) : nullptr;
            uint8_t *st = get_stage(ly.slot_bytes);
            for (int e = 0; e < N_EXP; e++) {
                const uint8_t *gsrc = tg.data + e * gu_mb, *usrc = tu.data + e * gu_mb, *dsrc = td.data + e * d_mb;
                // the slot image: identical bytes for the GPU slot and the CPU copy
                uint8_t *img = ly.slot_of[e] >= 0 ? st : cpu_arena + arena_off;
                gpu_repack(ly.gu_type, gsrc, FF, HID, img);
                gpu_repack(ly.gu_type, usrc, FF, HID, img + ly.gu_layout.bytes);
                gpu_repack(ly.down_type, dsrc, HID, FF, img + 2 * ly.gu_layout.bytes);
                if (ly.slot_of[e] >= 0) {
                    CK(cudaMemcpy(ly.slots + (size_t)ly.slot_of[e] * ly.slot_bytes, st, ly.slot_bytes, cudaMemcpyHostToDevice));
                } else {
                    cl.base[e] = img;
                    arena_off += (ly.slot_bytes + 4095) & ~(size_t)4095;
                }
            }
            for (int e = 0; e < N_EXP; e++) slot_map[l * N_EXP + e] = ly.slot_of[e];
            ly.dyn_expert.assign(ly.n_dyn, -1);
            ly.dyn_last.assign(ly.n_dyn, 0);
            ly.dyn_busy.assign(ly.n_dyn, 0);
            g.drop_range(tg.offset, tg.nbytes);
            g.drop_range(tu.offset, tu.nbytes);
            g.drop_range(td.offset, td.nbytes);
            if (o.verbose && (l % 8 == 7 || l == n_layer - 1)) fprintf(stderr, "  layer %d/%d (%.0f s)\n", l + 1, n_layer, now_s() - t0);
        }
        embd_type = te.type;
        embd_row_bytes = ggml_row_bytes(te.type, HID);
        embd = (uint8_t *)te.data;
        {
            // Token embeddings: a row read from the mapped file costs a page
            // fault (often a disk read: the page cache is under pressure) on the
            // critical path between tokens. Keep a private copy when RAM allows.
            size_t avail = 0;
            FILE *mf = fopen("/proc/meminfo", "r");
            char line[256];
            while (mf && fgets(line, sizeof line, mf)) {
                unsigned long long kb;
                if (sscanf(line, "MemAvailable: %llu kB", &kb) == 1) avail = (size_t)kb * 1024;
            }
            if (mf) fclose(mf);
            if (!getenv("QE_EMB_MMAP") && avail > te.nbytes + ((size_t)1200 << 20)) {
                void *p = mmap(nullptr, te.nbytes, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
                if (p != MAP_FAILED) {
                    memcpy(p, te.data, te.nbytes);
                    g.drop_range(te.offset, te.nbytes);
                    embd = (uint8_t *)p;
                    embd_copy_bytes = te.nbytes;
                    if (o.verbose) fprintf(stderr, "token embeddings in RAM: %.2f GB\n", te.nbytes / 1e9);
                }
            }
        }
        if (stage) { cudaFreeHost(stage); stage = nullptr; stage_bytes = 0; }
        if (n_dyn > 0) {
            stage_slot_bytes = 0;
            for (auto &ly : L) stage_slot_bytes = std::max(stage_slot_bytes, (ly.slot_bytes + 4095) & ~(size_t)4095);
            CK(cudaHostAlloc((void **)&up_stage_host, stage_slot_bytes * n_stage, cudaHostAllocDefault));
            CK(cudaStreamCreateWithFlags(&up_stream, cudaStreamNonBlocking));
            up_ev.resize(n_stage);
            for (auto &e : up_ev) CK(cudaEventCreateWithFlags(&e, cudaEventDisableTiming));
        }

        CK(cudaMemGetInfo(&free_b, &total_b));
        if (o.verbose) fprintf(stderr, "GPU memory in use by engine: %.2f GB (free %.2f GB)\n", dev_bytes / 1e9, free_b / 1e9);

        build_graph();
        cpu.start(n_threads, mb, &cpu_layers, HID, FF);
        if (n_dyn > 0 && !getenv("QE_NO_CACHE")) uploader = std::thread([this] { uploader_main(); });
        if (o.verbose) fprintf(stderr, "ready in %.1f s (%d CPU expert threads)\n", now_s() - t0, n_threads);
        return true;
    }

    // ------------------------------------------------------------------
    // per-kernel timing mode (QE_KPROF=1): kernels are launched directly with
    // events in between instead of through the graph
    bool kprof = getenv("QE_KPROF") != nullptr;
    std::vector<cudaEvent_t> kev;
    std::vector<std::string> kname;
    std::vector<double> ktime;
    std::vector<std::string> knames_seen;
    int kidx = 0;
    bool stamp = getenv("QE_STAMP") != nullptr;
    std::vector<double> stamp_acc;
    void mark(const char *name) {
        if (stamp && capturing) {
            if ((int)kname.size() <= kidx) kname.push_back(name);
            k_stamp<<<1, 1, 0, stream>>>(kidx);
            kidx++;
            return;
        }
        if (!kprof || capturing) return;
        if ((int)kev.size() <= kidx) {
            cudaEvent_t e;
            CK(cudaEventCreate(&e));
            kev.push_back(e);
            kname.push_back(name);
        }
        CK(cudaEventRecord(kev[kidx], stream));
        kidx++;
    }
    bool capturing = false;
    void kprof_collect() {
        CK(cudaStreamSynchronize(stream));
        if (ktime.size() < kev.size()) ktime.resize(kev.size(), 0);
        for (int i = 1; i < kidx; i++) {
            float ms;
            CK(cudaEventElapsedTime(&ms, kev[i - 1], kev[i]));
            ktime[i] += ms * 1e3;
        }
    }
    void kprof_print() {
        if (stamp && !stamp_acc.empty()) ktime = stamp_acc;
        if ((!kprof && !stamp) || ktime.empty()) return;
        std::vector<std::pair<std::string, double>> agg;
        for (size_t i = 1; i < ktime.size(); i++) {
            bool f = false;
            for (auto &a : agg) if (a.first == kname[i]) { a.second += ktime[i]; f = true; }
            if (!f) agg.push_back({kname[i], ktime[i]});
        }
        double tot = 0;
        for (auto &a : agg) tot += a.second;
        for (auto &a : agg) fprintf(stderr, "  %-22s %8.1f us/token (%4.1f%%)\n", a.first.c_str(), a.second / st.tokens, 100 * a.second / tot);
    }
    void build_graph() {
        if (kprof) return;
        capturing = true;
        CK(cudaStreamBeginCapture(stream, cudaStreamCaptureModeGlobal));
        enqueue();
        cudaGraph_t gr;
        CK(cudaStreamEndCapture(stream, &gr));
        CK(cudaGraphInstantiate(&graph_exec, gr, 0));
        CK(cudaGraphDestroy(gr));
        capturing = false;
    }
    void enqueue() {
        kidx = 0;
        mark("start");
        k_begin<<<1, 1024, 0, stream>>>(mb_dev, ctrl, x, L[0].attn_norm, eps, xn, act_x);
        mark("begin");
        for (int l = 0; l < n_layer; l++) {
            LayerDev &ly = L[l];
            if (!ly.full) {
                GemvJob j{};
                j.nseg = 4;
                // fp32 rows first (one block per row), then the big Q8_0 matrices
                j.seg[0] = {ly.w_alpha, ab, 0, 32};
                j.seg[1] = {ly.w_beta, ab + 32, 0, 32};
                j.seg[2] = {ly.w_qkv, qkv, 0, (ly.w_qkv.rows + GEMV_WARPS - 1) / GEMV_WARPS};
                j.seg[3] = {ly.w_z, z, 0, (ly.w_z.rows + GEMV_WARPS - 1) / GEMV_WARPS};
                j.act = act_x;
                j.xf = xn;
                j.has_iq3 = 0;
                int nb = 0;
                for (int s = 0; s < j.nseg; s++) nb += j.seg[s].nblocks;
                k_gemv<<<nb, 256, 0, stream>>>(j);
                mark("gemv_in_lin");
                DeltaArgs da{qkv, z, ab, ly.conv_w, ly.conv_state, ly.ssm_state, ly.ssm_a, ly.dt_bias, ly.ssm_norm, eps, act_wide, ctrl};
                k_deltanet<<<32, 512, 0, stream>>>(da);
                mark("deltanet");
                GemvJob jo{};
                jo.nseg = 1;
                jo.seg[0] = {ly.w_out, x, 1, HID / GEMV_WARPS};
                jo.act = act_wide;
                k_gemv<<<HID / GEMV_WARPS, 256, 0, stream>>>(jo);
                mark("gemv_out");
            } else {
                GemvJob j{};
                j.nseg = 3;
                j.seg[0] = {ly.wq, qkv, 0, 8192 / GEMV_WARPS};
                j.seg[1] = {ly.wk, kbuf, 0, 512 / GEMV_WARPS};
                j.seg[2] = {ly.wv, vbuf, 0, 512 / GEMV_WARPS};
                j.act = act_x;
                j.xf = xn;
                int nb = (8192 + 512 + 512) / GEMV_WARPS;
                k_gemv<<<nb, 256, 0, stream>>>(j);
                mark("gemv_in_att");
                AttnArgs aa{qkv, kbuf, vbuf, ly.q_norm, ly.k_norm, ly.kc, ly.vc, eps, theta, ctrl, att_part, act_wide, opt.max_ctx};
                k_attn_prep<<<18, 256, 0, stream>>>(aa);
                mark("attn_prep");
                k_attn<<<dim3(16, ATT_NSPLIT), 256, 0, stream>>>(aa);
                mark("attn");
                k_attn_merge<<<16, 256, 0, stream>>>(aa);
                mark("attn_merge");
                GemvJob jo{};
                jo.nseg = 1;
                jo.seg[0] = {ly.wo, x, 1, HID / GEMV_WARPS};
                jo.act = act_wide;
                k_gemv<<<HID / GEMV_WARPS, 256, 0, stream>>>(jo);
                mark("gemv_out");
            }
            RouterArgs ra{ly.router, ly.shgate, x, ly.post_norm, eps, xn, act_x, rlogits, slot_map_dev + (size_t)l * N_EXP, routes + l, mb_dev, ctrl, l, counts + (size_t)l * N_EXP,
                          ly.slots, ly.slot_bytes, n_dyn ? dyn_slot(l, 0) : nullptr, dyn_stride, ly.n_static};
            k_router<<<N_EXP + 1, 256, 0, stream>>>(ra);
            mark("router");
            MoeArgs ma;
            ma.route = routes + l;

            ma.gate = ly.rel_gate;
            ma.up = ly.rel_up;
            ma.down = ly.rel_down;
            ma.sh_gate = ly.sh_gate;
            ma.sh_up = ly.sh_up;
            ma.sh_down = ly.sh_down;
            ma.act = act_x;
            for (int e = 0; e <= TOPK; e++) ma.hq[e] = hq[e];
            ma.out = moe_out;
            ma.has_iq3 = ly.gu_type == GT_IQ3_XXS;
            k_moe_gate_up<<<(TOPK + 1) * (FF / 32), 256, 0, stream>>>(ma);
            mark("moe_gate_up");
            ma.has_iq3 = 0;
            DownTail dt{mb_dev, ctrl, x, l + 1 < n_layer ? L[l + 1].attn_norm : out_norm, eps, xn, act_x, l, nullptr};
            k_moe_down<<<HID / 16, 256, 0, stream>>>(ma, dt);
            mark("moe_down+wait");
        }
        HeadArgs ha{head, act_x, d_logits, host_logits_dev, mb_dev, ctrl};
        k_head<<<(n_vocab + 31) / 32, 256, 0, stream>>>(ha);
        mark("head");
    }

    // ------------------------------------------------------------------
    // A pre-launched graph waits on tok_flag; before any other GPU work it is
    // released with the skip flag (all its kernels return immediately).
    bool armed = false;
    bool no_arm = getenv("QE_NO_ARM") != nullptr;
    void disarm() {
        if (!armed) return;
        mb->skip = 1;
        uint32_t s = ++seq;
        std::atomic_thread_fence(std::memory_order_seq_cst);
        mb->tok_flag.v = s;
        CK(cudaStreamSynchronize(stream));
        mb->skip = 0;
        armed = false;
    }
    int step_raw(int token, float *logits) { return step(token, logits); }
    int step(int token, float *logits) {
        if (pos >= opt.max_ctx) { fprintf(stderr, "context full (%d)\n", opt.max_ctx); exit(1); }
        if (token < 0 || token >= n_vocab) token = 0;
        cpu.set_active(true);
        double th0 = prof ? now_s() : 0;
        dequant_row(embd_type, embd + (size_t)token * embd_row_bytes, mb->emb, HID);
        double th1 = prof ? now_s() : 0;
        mb->tok_pos = pos;
        mb->want_logits = logits != nullptr;
        mb->skip = 0;
        uint32_t s = ++seq;
        std::atomic_thread_fence(std::memory_order_seq_cst);
        if (kprof) {
            mb->tok_flag.v = s;
            enqueue();
        } else {
            // The graph for this token was normally launched during the previous
            // step and is already waiting on tok_flag; launch the one for the
            // next token now, while this one runs (hides the launch latency).
            if (!armed) CK(cudaGraphLaunch(graph_exec, stream));
            mb->tok_flag.v = s;
            if (!no_arm) {
                CK(cudaGraphLaunch(graph_exec, stream));
                armed = true;
            }
        }
        double th2 = prof ? now_s() : 0;
        cudaStreamQuery(stream); // flush the submission (WSL batches otherwise)
        if (prof) { double th3 = now_s(); prof_acc[7] += (th1 - th0) * 1e6; host_acc[0] += (th2 - th1) * 1e6; host_acc[1] += (th3 - th2) * 1e6; }
        double t0 = now_s();
        long spins = 0;
        while (mb->out_flag.v != s) {
            __builtin_ia32_pause(); // this thread may share a core with a CPU expert worker
            if ((++spins & 0xffff) == 0) {
                cudaError_t e = cudaStreamQuery(stream);
                if (e != cudaSuccess && e != cudaErrorNotReady) { fprintf(stderr, "CUDA error: %s\n", cudaGetErrorString(e)); exit(1); }
                if (now_s() - t0 > 20) { fprintf(stderr, "fatal: GPU step timed out\n"); exit(1); }
            }
        }
        std::atomic_thread_fence(std::memory_order_acquire);
        int am = mb->argmax;
        if (logits) memcpy(logits, host_logits, (size_t)n_vocab * 4);
        if (kprof) kprof_collect();
        if (trace_f) {
            short tr[64][8];
            CK(cudaMemcpyFromSymbol(tr, d_trace, sizeof tr));
            fwrite(tr, 2, (size_t)n_layer * 8, trace_f);
        }
        if (stamp) {
            unsigned long long sv[1024];
            CK(cudaMemcpyFromSymbol(sv, d_stamps, sizeof sv));
            if (stamp_acc.size() < kname.size()) stamp_acc.resize(kname.size(), 0);
            for (size_t i = 1; i < kname.size(); i++) stamp_acc[i] += (sv[i] - sv[i - 1]) * 1e-3;
        }
        pos++;
        st.tokens++;
        if (prof) {
            unsigned long long tl[41][4];
            CK(cudaMemcpyFromSymbol(tl, d_tl, sizeof tl));
            double tb = tl[40][0];
            unsigned long long prev = tl[40][0];
            for (int l = 0; l < n_layer; l++) {
                prof_acc[0] += (tl[l][0] - prev) * 1e-3;          // layer start -> router published (attn + norms + router)
                prof_acc[1] += (tl[l][1] - tl[l][0]) * 1e-3;      // GPU experts (gate/up/down)
                prof_acc[2] += (tl[l][2] - tl[l][1]) * 1e-3;      // waiting for CPU
                prof_acc[4] += tl[l][3];
                prev = tl[l][2];
            }
            prof_acc[3] += (tl[40][1] - prev) * 1e-3;             // head
            prof_acc[5] += (tl[40][1] - tb) * 1e-3;
            prof_acc[6] += (now_s() - t0) * 1e6;
            if (prev_head && tl[40][0] > prev_head && tl[40][0] - prev_head < 50000000ull) { gap_acc += (tl[40][0] - prev_head) * 1e-3; gap_n++; }
            prev_head = tl[40][1];
            prof_n++;
        }
        return am;
    }

    std::vector<uint32_t> get_counts() {
        disarm();
        std::vector<uint32_t> c((size_t)n_layer * N_EXP);
        CK(cudaMemcpy(c.data(), counts, c.size() * 4, cudaMemcpyDeviceToHost));
        return c;
    }

    void reset() {
        disarm();
        for (auto &ly : L) {
            if (!ly.full) {
                CK(cudaMemset(ly.conv_state, 0, 2 * 3 * 8192 * 4));
                CK(cudaMemset(ly.ssm_state, 0, 32 * 128 * 128 * 4));
            }
        }
        pos = 0;
    }

    ~EngineImpl() {
        if (graph_exec) disarm();
        if (prof || getenv("QE_GAP")) {
            unsigned long long gs = 0, gn = 0;
            cudaMemcpyFromSymbol(&gs, d_gap_sum, 8);
            cudaMemcpyFromSymbol(&gn, d_gap_n, 8);
            if (gn) fprintf(stderr, "GPU idle between tokens (device-measured): %.1f us\n", gs * 1e-3 / gn);
        }
        print_prof();
        kprof_print();
        if (uploader.joinable()) {
            up_quit = true;
            uploader.join();
        }
        if (pf_ready) pool.stop();
        if ((prof || stamp) && n_dyn > 0) fprintf(stderr, "expert cache: %ld uploads (%.1f per token)\n", n_uploads.load(), (double)n_uploads.load() / std::max(1L, st.tokens));
        cpu.stop();
        if (graph_exec) {
            cudaStreamSynchronize(stream);
            cudaGraphExecDestroy(graph_exec);
        }
        for (void *p : dev_allocs) cudaFree(p);
        if (mb) cudaFreeHost(mb);
        if (host_logits) cudaFreeHost(host_logits);
        if (cpu_arena) munmap(cpu_arena, cpu_arena_bytes);
        if (embd_copy_bytes) munmap(embd, embd_copy_bytes);
        g.close();
    }
};

Engine::Engine() : d(new EngineImpl) {}
Engine::~Engine() { delete d; }
bool Engine::load(const EngineOptions &o) { return d->load(o); }
void Engine::reset() { d->reset(); }
void Engine::idle() {
    d->disarm();
    d->cpu.set_active(false);
}
int Engine::step(int token, float *logits) { return d->step(token, logits); }
int Engine::prefill(const int *tokens, int n, float *logits) { return d->prefill(tokens, n, logits); }
int Engine::pos() const { return d->pos; }
int Engine::vocab() const { return d->n_vocab; }
int Engine::max_ctx() const { return d->opt.max_ctx; }
const EngineStats &Engine::stats() const { return d->st; }
std::vector<uint32_t> Engine::expert_counts() { return d->get_counts(); }
bool Engine::save_profile(const std::string &path) {
    auto c = d->get_counts();
    FILE *f = fopen(path.c_str(), "wb");
    if (!f) return false;
    int nl = d->n_layer, ne = N_EXP;
    fwrite("QEXPROF1", 1, 8, f);
    fwrite(&nl, 4, 1, f);
    fwrite(&ne, 4, 1, f);
    fwrite(c.data(), 4, c.size(), f);
    fclose(f);
    return true;
}
const void *Engine::gguf() const { return &d->g; }
size_t Engine::snapshot_bytes() const { return 0; }
void Engine::snapshot_save(std::vector<uint8_t> &) const {}
void Engine::snapshot_load(const std::vector<uint8_t> &) {}

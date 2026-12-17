// The C engine API used by server.c, implemented on top of Engine.
#include "engine.h"
extern "C" {
#include "server.h"
}
#include <vector>
#include <chrono>

struct ik_engine {
    Engine *eng;
    std::vector<int> hist; // prompt + generated tokens (the last may be pending = not yet processed)
    bool pending = false;
    std::vector<float> logits;
};

static double now_s() { return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count(); }

ik_engine *ik_engine_wrap(Engine *eng) {
    ik_engine *e = new ik_engine;
    e->eng = eng;
    e->logits.resize(eng->vocab());
    return e;
}

extern "C" {

void ik_engine_reset(ik_engine *e) {
    e->eng->reset();
    e->hist.clear();
    e->pending = false;
}

int ik_engine_pos(const ik_engine *e) { return e->eng->pos(); }
int ik_engine_ntok(const ik_engine *e) { return (int)e->hist.size(); }
int ik_engine_last_token(const ik_engine *e) { return e->hist.empty() ? -1 : e->hist.back(); }
int ik_engine_history(const ik_engine *e, int *out, int max) {
    int n = std::min(max, (int)e->hist.size());
    for (int i = 0; i < n; i++) out[i] = e->hist[i];
    return n;
}
void ik_engine_idle(ik_engine *e) { e->eng->idle(); }

void ik_engine_feed(ik_engine *e, const int *toks, int n, int) {
    std::vector<int> v;
    if (e->pending) v.push_back(e->hist.back());
    v.insert(v.end(), toks, toks + n);
    e->hist.insert(e->hist.end(), toks, toks + n);
    e->pending = false;
    if (!v.empty()) e->eng->prefill(v.data(), (int)v.size(), nullptr);
}

int ik_engine_generate(ik_engine *e, const int *prompt, int n_prompt, const ik_gen_params *p, ik_token_cb cb, void *user,
                       ik_gen_stats *st) {
    ik_gen_stats s = {};
    std::vector<int> v;
    if (e->pending) v.push_back(e->hist.back());
    v.insert(v.end(), prompt, prompt + n_prompt);
    e->hist.insert(e->hist.end(), prompt, prompt + n_prompt);
    e->pending = false;
    ik_sampler smp = p->sampler;
    const bool greedy = smp.temp <= 0;
    float *lg = greedy ? nullptr : e->logits.data();
    double t0 = now_s();
    int am = v.empty() ? -1 : e->eng->prefill(v.data(), (int)v.size(), lg);
    s.n_prompt = (int)v.size();
    s.t_prefill = now_s() - t0;
    if (p->on_prefill) p->on_prefill(p->hook_user);
    double t1 = now_s();
    static ik_dist dist;
    while (s.n_gen < p->max_new && am >= 0) {
        int t = am;
        if (!greedy) {
            ik_build_dist(&smp, lg, e->eng->vocab(), &dist);
            t = ik_dist_sample(&smp, &dist);
        }
        e->hist.push_back(t);
        e->pending = true;
        bool stop = false;
        for (int k = 0; k < p->n_stop; k++) if (t == p->stop_ids[k]) stop = true;
        if (stop) break;
        s.n_gen++;
        if (cb(t, user)) break;
        if (s.n_gen >= p->max_new || e->eng->pos() + 1 >= e->eng->max_ctx()) break;
        am = e->eng->step(t, lg);
        e->pending = false;
    }
    s.t_decode = now_s() - t1;
    s.n_steps = s.n_gen;
    if (st) *st = s;
    return s.n_gen;
}

} // extern "C"

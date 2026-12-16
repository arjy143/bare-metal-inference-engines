#include "engine.h"

struct ik_engine {
    ik_state *st;
    int *toks;
    int ntok, cap;
    float *hid;       // hidden states for positions [mtp_pos, st->pos)
    int hid_cap;
    int mtp_pos;      // MTP cache valid for positions < mtp_pos; -1 = stale
    float *mtp_h;     // last MTP output hidden
    ik_dist *dp;
    ik_dist *dq[IK_MAX_VERIFY];
    // adaptive speculation: running estimate of the per-draft acceptance rate
    // (clock-independent; step timings drift with the laptop's power limit)
    double t_plain, t_spec, tok_per_spec, acc_ema;
    int win_acc, win_drafts;
    int pause; // plain decode steps left before drafting again
};

ik_engine *ik_engine_create(ik_state *st) {
    ik_engine *e = ik_calloc(sizeof(*e));
    e->st = st;
    e->cap = 1024;
    e->toks = ik_malloc(sizeof(int) * e->cap);
    const int H = st->model->cfg.hidden;
    e->hid_cap = IK_MAX_BATCH + IK_MAX_VERIFY + 2;
    e->hid = ik_malloc((size_t)e->hid_cap * H * 4);
    e->mtp_h = ik_malloc((size_t)H * 4);
    e->dp = ik_malloc(sizeof(ik_dist));
    for (int i = 0; i < IK_MAX_VERIFY; i++) e->dq[i] = ik_malloc(sizeof(ik_dist));
    ik_engine_reset(e);
    return e;
}

void ik_engine_free(ik_engine *e) {
    if (!e) return;
    free(e->toks);
    free(e->hid);
    free(e->mtp_h);
    free(e->dp);
    for (int i = 0; i < IK_MAX_VERIFY; i++) free(e->dq[i]);
    free(e);
}

void ik_engine_reset(ik_engine *e) {
    ik_state_reset(e->st);
    e->ntok = 0;
    e->mtp_pos = 0;
    e->t_plain = e->t_spec = 0;
    e->tok_per_spec = 1.8;
    e->acc_ema = 0.7;
    e->win_acc = e->win_drafts = 0;
    e->pause = 0;
}

static void push_tok(ik_engine *e, int t) {
    if (e->ntok == e->cap) {
        e->cap *= 2;
        int *n = ik_malloc(sizeof(int) * e->cap);
        memcpy(n, e->toks, sizeof(int) * e->ntok);
        free(e->toks);
        e->toks = n;
    }
    e->toks[e->ntok++] = t;
}

// Store hidden rows for positions [pos0, pos0+n).
static void store_hidden(ik_engine *e, const float *h, int pos0, int n) {
    if (e->mtp_pos < 0) return;
    const int H = e->st->model->cfg.hidden;
    int off = pos0 - e->mtp_pos;
    IK_CHECK(off >= 0 && off + n <= e->hid_cap, "hidden buffer overflow (off %d n %d)", off, n);
    memcpy(e->hid + (size_t)off * H, h, (size_t)n * H * 4);
}

// Run MTP over pairs (h_p, tok[p+1]) for p in [mtp_pos, upto). Returns draft
// logits from the last pair (or NULL if nothing was run).
static const float *mtp_catchup(ik_engine *e, int upto, int draft_vocab) {
    ik_state *st = e->st;
    const int H = st->model->cfg.hidden;
    if (e->mtp_pos < 0 || upto <= e->mtp_pos) return NULL;
    const float *logits = NULL;
    int done = 0, total = upto - e->mtp_pos;
    while (done < total) {
        int n = IK_MIN(IK_MAX_BATCH, total - done);
        int p0 = e->mtp_pos + done;
        int last = (done + n == total);
        logits = ik_mtp_forward(st, e->hid + (size_t)done * H, e->toks + p0 + 1, n, p0, last ? draft_vocab : 0,
                                e->mtp_h);
        done += n;
    }
    // shift remaining hidden rows
    int remain = st->pos - upto;
    if (remain > 0) memmove(e->hid, e->hid + (size_t)total * H, (size_t)remain * H * 4);
    e->mtp_pos = upto;
    return logits;
}

static int is_stop(const ik_gen_params *p, int t) {
    for (int i = 0; i < p->n_stop; i++)
        if (p->stop_ids[i] == t) return 1;
    return 0;
}

int ik_engine_generate(ik_engine *e, const int *prompt, int n_prompt, const ik_gen_params *p, ik_token_cb cb,
                       void *user, ik_gen_stats *stats) {
    ik_state *st = e->st;
    const ik_model *m = st->model;
    const ik_config *c = &m->cfg;
    const int H = c->hidden, V = c->vocab;
    ik_sampler *smp = (ik_sampler *)&p->sampler;
    ik_gen_stats S = {0};
    S.n_prompt = n_prompt;
    int spec = (p->spec_k > 0 && m->has_mtp) ? IK_MIN(p->spec_k, IK_MAX_VERIFY - 1) : 0;
    if (!spec) e->mtp_pos = -1; // MTP cache will be stale
    if (spec && e->mtp_pos < 0) spec = 0;
    int dv = p->draft_vocab > 0 ? IK_MIN(p->draft_vocab, V) : V;

    for (int i = 0; i < n_prompt; i++) push_tok(e, prompt[i]);
    IK_CHECK(e->ntok > st->pos, "nothing to process");
    IK_CHECK(e->ntok + p->max_new + spec + 1 <= st->max_ctx, "context too long (%d + %d > %d)", e->ntok, p->max_new,
             st->max_ctx);

    // ---- prefill ----
    double t0 = ik_time();
    float *hbuf = ik_malloc((size_t)IK_MAX_BATCH * H * 4);
    (void)H;
    const float *logits = NULL;
    while (st->pos < e->ntok) {
        int n = IK_MIN(IK_MAX_BATCH, e->ntok - st->pos);
        int pos0 = st->pos;
        int last = (pos0 + n == e->ntok);
        logits = ik_forward(st, e->toks + pos0, n, last ? 0 : IK_FWD_NO_LOGITS, spec ? hbuf : NULL);
        if (spec) {
            store_hidden(e, hbuf, pos0, n);
            mtp_catchup(e, IK_MIN(st->pos, e->ntok - 1), 0);
        }
    }
    if (p->on_prefill) p->on_prefill(p->hook_user);
    ik_build_dist(smp, logits, V, e->dp);
    int y = ik_dist_sample(smp, e->dp);
    S.t_prefill = ik_time() - t0;

    // ---- decode ----
    double t1 = ik_time();
    int stop = 0;
    int dtoks[IK_MAX_VERIFY + 1];
    for (;;) {
        push_tok(e, y);
        S.n_gen++;
        if (is_stop(p, y) || (cb && cb(y, user)) || S.n_gen >= p->max_new) break;
        const int P = st->pos; // toks[P] == y is pending
        int K = spec;
        if (K > 0 && P + K + 1 > st->max_ctx) K = 0;
        if (K > 0 && p->adaptive && e->pause > 0) K = 0;
        double ts = ik_time();
        if (K == 0) {
            if (spec) {
                // keep hidden states so the MTP cache can be caught up in one
                // batch when drafting resumes
                logits = ik_forward(st, e->toks + P, 1, 0, hbuf);
                store_hidden(e, hbuf, P, 1);
                if (st->pos - e->mtp_pos >= IK_MAX_BATCH) mtp_catchup(e, P, 0);
            } else {
                logits = ik_forward(st, e->toks + P, 1, 0, NULL);
            }
            S.n_steps++;
            ik_build_dist(smp, logits, V, e->dp);
            y = ik_dist_sample(smp, e->dp);
            double dt = ik_time() - ts;
            e->t_plain = e->t_plain > 0 ? 0.8 * e->t_plain + 0.2 * dt : dt;
            if (e->pause > 0) e->pause--;
            continue;
        }
        // draft
        const float *dl = mtp_catchup(e, P, dv);
        IK_CHECK(dl, "MTP catch-up produced no logits");
        dtoks[0] = y;
        for (int k = 1; k <= K; k++) {
            ik_build_dist(smp, dl, dv, e->dq[k - 1]);
            dtoks[k] = ik_dist_sample(smp, e->dq[k - 1]);
            if (p->draft_hook) {
                int o = p->draft_hook(p->hook_user, P + k);
                if (o >= 0) dtoks[k] = o;
            }
            if (k < K) {
                float hcur[8192];
                IK_CHECK(H <= 8192, "hidden too large");
                memcpy(hcur, e->mtp_h, H * 4);
                dl = ik_mtp_forward(st, hcur, &dtoks[k], 1, P + k - 1, dv, e->mtp_h);
            }
        }
        // verify
        logits = ik_forward(st, dtoks, K + 1, IK_FWD_VERIFY | IK_FWD_ALL_LOGITS, hbuf);
        S.n_steps++;
        S.n_drafted += K;
        int a = 0;
        int next = -1;
        for (int i = 0; i < K; i++) {
            const float *row = logits + (size_t)i * V;
            int d = dtoks[i + 1];
            int ok;
            if (smp->temp <= 0) {
                int t = ik_argmax(row, V);
                ok = (t == d);
                if (!ok) next = t;
            } else {
                ik_build_dist(smp, row, V, e->dp);
                float pp = ik_dist_prob(e->dp, d), qq = ik_dist_prob(e->dq[i], d);
                ok = qq > 0 && ik_rand01(smp) < (pp / qq);
                if (!ok) next = ik_sample_residual(smp, e->dp, e->dq[i]);
            }
            if (!ok) break;
            a++;
        }
        if (next < 0) {
            const float *row = logits + (size_t)K * V;
            ik_build_dist(smp, row, V, e->dp);
            next = ik_dist_sample(smp, e->dp);
        }
        S.n_accepted += a;
        // Emit accepted drafts exactly as plain decoding would have: each one is
        // pushed, counted and checked for stop conditions. On a stop at draft i,
        // only x_P, d_1..d_{i-1} are committed and d_i stays pending.
        int keep = a + 1;
        for (int i = 1; i <= a; i++) {
            push_tok(e, dtoks[i]);
            S.n_gen++;
            if (is_stop(p, dtoks[i]) || (cb && cb(dtoks[i], user)) || S.n_gen >= p->max_new) {
                keep = i;
                stop = 1;
                break;
            }
        }
        ik_commit(st, keep);
        store_hidden(e, hbuf, P, keep);
        {
            double dt = ik_time() - ts;
            e->t_spec = e->t_spec > 0 ? 0.8 * e->t_spec + 0.2 * dt : dt;
            e->tok_per_spec = 0.85 * e->tok_per_spec + 0.15 * (a + 1);
            // A K-token verify pass costs ~1.5x a plain step on this class of CPU
            // (measured), so drafting pays off above ~50% per-draft acceptance.
            // Below that, decode plainly for a while and then probe again.
            // windowed acceptance over the last >= 16 drafts (short rejection
            // streaks are normal and must not switch drafting off)
            e->win_acc += a;
            e->win_drafts += K;
            if (e->win_drafts >= 16) {
                if (p->adaptive && e->win_acc < 0.5 * e->win_drafts) e->pause = 24;
                e->win_acc = e->win_drafts = 0;
            }
        }
        if (stop) break;
        y = next;
    }
    S.t_decode = ik_time() - t1;
    free(hbuf);
    if (stats) *stats = S;
    return S.n_gen;
}

int ik_engine_history(const ik_engine *e, int *out, int max) {
    int n = IK_MIN(max, e->ntok);
    memcpy(out, e->toks, sizeof(int) * n);
    return n;
}

int ik_engine_last_token(const ik_engine *e) { return e->ntok > 0 ? e->toks[e->ntok - 1] : -1; }

int ik_engine_pos(const ik_engine *e) { return e->st->pos; }
int ik_engine_ntok(const ik_engine *e) { return e->ntok; }

void ik_engine_feed(ik_engine *e, const int *toks, int n, int spec) {
    ik_state *st = e->st;
    const int H = st->model->cfg.hidden;
    if (!spec || !st->model->has_mtp) e->mtp_pos = -1;
    for (int i = 0; i < n; i++) push_tok(e, toks[i]);
    IK_CHECK(e->ntok <= st->max_ctx, "context too long");
    float *hbuf = ik_malloc((size_t)IK_MAX_BATCH * H * 4);
    while (st->pos < e->ntok) {
        int m = IK_MIN(IK_MAX_BATCH, e->ntok - st->pos);
        int pos0 = st->pos;
        ik_forward(st, e->toks + pos0, m, IK_FWD_NO_LOGITS, e->mtp_pos >= 0 ? hbuf : NULL);
        if (e->mtp_pos >= 0) {
            store_hidden(e, hbuf, pos0, m);
            mtp_catchup(e, st->pos - 1, 0);
        }
    }
    free(hbuf);
}

struct ik_snapshot {
    int pos;
    int *toks;
    int mtp_pos;
    int nhid;
    float *hid;
    float **ssm, **conv;
    int nl;
    size_t bytes;
};

ik_snapshot *ik_engine_snapshot(const ik_engine *e) {
    const ik_state *st = e->st;
    const ik_config *c = &st->model->cfg;
    IK_CHECK(e->ntok == st->pos && st->verify_n == 0, "snapshot with a pending token");
    ik_snapshot *s = ik_calloc(sizeof(*s));
    s->pos = st->pos;
    s->toks = ik_malloc(sizeof(int) * (s->pos + 1));
    memcpy(s->toks, e->toks, sizeof(int) * s->pos);
    s->mtp_pos = e->mtp_pos;
    const int H = c->hidden;
    s->nhid = e->mtp_pos >= 0 ? st->pos - e->mtp_pos : 0;
    if (s->nhid > 0) {
        s->hid = ik_malloc((size_t)s->nhid * H * 4);
        memcpy(s->hid, e->hid, (size_t)s->nhid * H * 4);
    }
    s->nl = c->n_layers;
    s->ssm = ik_calloc(sizeof(float *) * s->nl);
    s->conv = ik_calloc(sizeof(float *) * s->nl);
    const size_t ssm_b = (size_t)c->lin_nv * c->lin_dk * c->lin_dv * 4;
    const size_t conv_b = (size_t)(c->conv_k - 1) * ik_conv_dim(c) * 4;
    s->bytes = sizeof(int) * s->pos + (size_t)s->nhid * H * 4;
    for (int l = 0; l < s->nl; l++) {
        if (c->layer_full[l]) continue;
        s->ssm[l] = ik_malloc(ssm_b);
        memcpy(s->ssm[l], st->ssm[l], ssm_b);
        s->conv[l] = ik_malloc(conv_b);
        memcpy(s->conv[l], st->conv[l], conv_b);
        s->bytes += ssm_b + conv_b;
    }
    return s;
}

int ik_snapshot_usable(const ik_engine *e, const ik_snapshot *s, const int *toks, int n) {
    // the attention (KV) caches hold entries for the engine's committed history,
    // so a snapshot is consistent with them only if its tokens are a prefix of
    // that history; and it must be a prefix of the new prompt
    if (s->pos > e->st->pos || s->pos > n) return 0;
    return memcmp(s->toks, e->toks, sizeof(int) * s->pos) == 0 && memcmp(s->toks, toks, sizeof(int) * s->pos) == 0;
}

void ik_engine_restore(ik_engine *e, const ik_snapshot *s) {
    ik_state *st = e->st;
    const ik_config *c = &st->model->cfg;
    const size_t ssm_b = (size_t)c->lin_nv * c->lin_dk * c->lin_dv * 4;
    const size_t conv_b = (size_t)(c->conv_k - 1) * ik_conv_dim(c) * 4;
    for (int l = 0; l < s->nl; l++) {
        if (c->layer_full[l]) continue;
        memcpy(st->ssm[l], s->ssm[l], ssm_b);
        memcpy(st->conv[l], s->conv[l], conv_b);
    }
    st->pos = s->pos;
    st->verify_n = 0;
    e->ntok = s->pos;
    // The MTP cache entries below the current mtp_pos are valid for the current
    // history, which shares the snapshot's prefix; the snapshot needs entries
    // below its own mtp_pos.
    if (s->mtp_pos >= 0 && e->mtp_pos >= s->mtp_pos) {
        e->mtp_pos = s->mtp_pos;
        if (s->nhid > 0) memcpy(e->hid, s->hid, (size_t)s->nhid * c->hidden * 4);
    } else {
        e->mtp_pos = -1; // cannot rebuild: drafting stays off until the next reset
    }
}

int ik_snapshot_pos(const ik_snapshot *s) { return s->pos; }
size_t ik_snapshot_bytes(const ik_snapshot *s) { return s->bytes; }

void ik_snapshot_free(ik_snapshot *s) {
    if (!s) return;
    for (int l = 0; l < s->nl; l++) {
        free(s->ssm[l]);
        free(s->conv[l]);
    }
    free(s->ssm);
    free(s->conv);
    free(s->hid);
    free(s->toks);
    free(s);
}

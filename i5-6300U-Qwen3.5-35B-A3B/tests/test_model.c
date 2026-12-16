// End-to-end engine test harness: runs a token sequence through the engine in
// several execution modes and prints logits as JSON for comparison with
// tests/ref_forward.py.
//   test_model MODEL.ikm tok0,tok1,... MODE
// MODE: batch   - one prefill call, logits for every position
//       decode  - one token per call
//       verify  - mixes verify passes with partial commits (rollback path)
#include "../src/engine.h"

static void print_row(const float *v, int n) {
    putchar('[');
    for (int i = 0; i < n; i++) printf("%s%.7g", i ? "," : "", v[i]);
    putchar(']');
}

typedef struct {
    const int *ref;
    int nref;
    int calls;
} oracle_t;

// correct continuation most of the time, a wrong token every 5th call
static int oracle_hook(void *u, int pos) {
    oracle_t *o = u;
    o->calls++;
    if (pos >= o->nref) return -1;
    if (o->calls % 5 == 0) return (o->ref[pos] + 1) % 100;
    return o->ref[pos];
}

int main(int argc, char **argv) {
    if (argc < 4) {
        fprintf(stderr, "usage: test_model MODEL tokens MODE\n");
        return 1;
    }
    ik_model m;
    if (ik_model_load(&m, argv[1], 0)) return 1;
    int toks[64], n = 0;
    for (char *p = argv[2]; *p && n < 64;) {
        toks[n++] = (int)strtol(p, &p, 10);
        if (*p == ',') p++;
    }
    const char *mode = argv[3];
    if (!strcmp(mode, "gen")) {
        // speculative decoding must reproduce plain greedy decoding exactly
        ik_pool *pool = ik_pool_create(3);
        int ref[256], nref = 0, fails = 0;
        oracle_t orc = {0};
        for (int cfg = 0; cfg < 10; cfg++) {
            int spec = cfg == 0 ? 0 : (cfg - 1) % 3 + 1;
            int adaptive = cfg >= 4 && cfg < 7;
            ik_state *st = ik_state_create(&m, pool, 512);
            ik_engine *e = ik_engine_create(st);
            ik_gen_params gp = {0};
            gp.max_new = 40;
            gp.spec_k = spec;
            gp.draft_vocab = cfg == 2 ? 50 : 0;
            gp.adaptive = adaptive;
            ik_sampler_init(&gp.sampler, 0.0f, 0, 1.0f, 1);
            if (cfg >= 7) { // oracle drafts: mostly correct -> exercises acceptance paths
                orc.ref = ref;
                orc.nref = nref;
                orc.calls = 0;
                gp.draft_hook = oracle_hook;
                gp.hook_user = &orc;
            }
            int out[512], nout = 0;
            ik_gen_stats S;
            // two turns: the second continues the conversation state
            for (int turn = 0; turn < 2; turn++) {
                int prompt[3] = {toks[turn % n], toks[(turn + 1) % n], toks[(turn + 2) % n]};
                ik_engine_generate(e, turn ? prompt : toks, turn ? 3 : n, &gp, NULL, NULL, &S);
                // collect generated tokens from the engine history via a re-run is not exposed; use stats only
                (void)S;
            }
            // read back the full token history
            nout = ik_engine_history(e, out, 512);
            if (cfg == 0) {
                memcpy(ref, out, sizeof(int) * nout);
                nref = nout;
            } else {
                int same = nout == nref && !memcmp(ref, out, sizeof(int) * nout);
                if (!same) fails++;
                fprintf(stderr, "%sspec=%d adaptive=%d draft_vocab=%d: %d tokens, accepted %d/%d drafts -> %s\n", cfg >= 7 ? "[oracle] " : "", spec,
                        adaptive, gp.draft_vocab, nout, S.n_accepted, S.n_drafted, same ? "IDENTICAL" : "MISMATCH");
            }
            ik_engine_free(e);
            ik_state_free(st);
        }
        printf(fails ? "GEN FAILED\n" : "GEN OK\n");
        return fails != 0;
    }
    ik_pool *pool = ik_pool_create(3);
    ik_state *st = ik_state_create(&m, pool, 256);
    const int V = m.cfg.vocab, H = m.cfg.hidden;
    float *logits = malloc(sizeof(float) * V * n);
    float *hidden = malloc(sizeof(float) * H * n);
    if (!strcmp(mode, "batch")) {
        IK_CHECK(n <= IK_MAX_VERIFY, "batch mode supports <= %d tokens", IK_MAX_VERIFY);
        const float *lg = ik_forward(st, toks, n, IK_FWD_ALL_LOGITS, hidden);
        memcpy(logits, lg, sizeof(float) * V * n);
    } else if (!strcmp(mode, "decode")) {
        for (int i = 0; i < n; i++) {
            const float *lg = ik_forward(st, toks + i, 1, 0, hidden + (size_t)i * H);
            memcpy(logits + (size_t)i * V, lg, sizeof(float) * V);
        }
    } else if (!strcmp(mode, "verify")) {
        // pattern: verify 3, keep 1; verify 3, keep 3; verify 2 keep 2; then decode rest
        int i = 0;
        int plan[][2] = {{3, 1}, {3, 3}, {2, 2}, {3, 2}};
        for (int k = 0; k < 4 && i < n; k++) {
            int nv = IK_MIN(plan[k][0], n - i), keep = IK_MIN(plan[k][1], nv);
            const float *lg = ik_forward(st, toks + i, nv, IK_FWD_VERIFY | IK_FWD_ALL_LOGITS, hidden + (size_t)i * H);
            memcpy(logits + (size_t)i * V, lg, sizeof(float) * V * keep);
            ik_commit(st, keep);
            i += keep;
        }
        for (; i < n; i++) {
            const float *lg = ik_forward(st, toks + i, 1, 0, hidden + (size_t)i * H);
            memcpy(logits + (size_t)i * V, lg, sizeof(float) * V);
        }
    } else {
        IK_DIE("unknown mode %s", mode);
    }
    printf("{\"logits\":[");
    for (int i = 0; i < n; i++) {
        if (i) putchar(',');
        print_row(logits + (size_t)i * V, V);
    }
    printf("],\"mtp\":[");
    if (m.has_mtp) {
        // pairs (h_p, tok[p+1]) at position p, run one at a time
        for (int p = 0; p + 1 < n; p++) {
            const float *lg = ik_mtp_forward(st, hidden + (size_t)p * H, toks + p + 1, 1, p, V, NULL);
            if (p) putchar(',');
            print_row(lg, V);
        }
    }
    printf("]}\n");
    return 0;
}

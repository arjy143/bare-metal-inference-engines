// ik — command line front-end for the IK inference engine.
#include "engine.h"
#include "server.h"
#include <unistd.h>

typedef struct {
    const char *model;
    const char *prompt;
    const char *system;
    const char *tok_path;
    int n_predict;
    int threads;
    int ctx;
    float temp;
    int top_k;
    float top_p;
    float min_p;
    uint64_t seed;
    int spec_k;
    int draft_vocab;
    int raw;
    int think;
    int mlock;
    int bench_tokens;
    int bench_prompt;
    int verbose;
    int no_adaptive;
    int vocab_limit;
    int experts;
    float expert_p;
    const char *host;
    int port;
    int slots;
    const char *name;
    int ctx_set, n_set;
} args_t;

static void usage(void) {
    fprintf(stderr,
            "usage: ik <command> -m model.ikm [options]\n"
            "commands:\n"
            "  run       generate from a prompt (-p)\n"
            "  chat      interactive chat\n"
            "  bench     measure decode speed (random tokens)\n"
            "  info      print model information\n"
            "  tokenize  print token ids for -p\n"
            "  serve     OpenAI-compatible HTTP server (/v1/chat/completions, tools)\n"
            "  ppl       perplexity of the text file given with -p (first -n tokens)\n"
            "options:\n"
            "  -m PATH          model file (.ikm)\n"
            "  -p TEXT          prompt\n"
            "  -s TEXT          system prompt\n"
            "  -n N             max new tokens (default 512)\n"
            "  -t N             threads (default: all logical CPUs)\n"
            "  -c N             context size (default 8192)\n"
            "  --temp F         temperature (default 0.6; 0 = greedy)\n"
            "  --top-k N        (default 20)\n"
            "  --top-p F        (default 0.95)\n"
            "  --min-p F        (default 0)\n"
            "  --seed N\n"
            "  --spec K         MTP speculative tokens per step (default 1, 0 = off)\n"
            "  --no-adaptive    always draft (default: drafting pauses while it is slower)\n"
            "  --vocab-limit N  (lossy, faster) only ids < N plus special tokens can be generated\n"
            "  --experts N      (lossy, faster) use the top N of the model's 8 routed experts\n"
            "  --expert-p P     (lossy, faster) per token, keep experts covering routing mass P (min 4)\n"
            "  --draft-vocab N  vocabulary prefix used for drafting (default 65536)\n"
            "  --raw            no chat template\n"
            "  --no-think       disable thinking (empty <think> block)\n"
            "  --mlock          lock model in RAM\n"

            "  --tok PATH       external tokenizer (.tok) instead of the embedded one\n"
            "  -v               verbose timing\n"
            "serve options:\n"
            "  --host H / --port P   listen address (default 127.0.0.1:8080)\n"
            "  -c N             context size (default 32768 for serve)\n"
            "  -n N             default max completion tokens (default 4096)\n"
            "  --think          enable thinking by default (requests can override with\n"
            "                   chat_template_kwargs.enable_thinking)\n"
            "  --slots N        conversation slots kept warm (1-2, default 2)\n"
            "  --name S         model id reported to clients (default qwen3.5-35b-a3b)\n");
    exit(1);
}

static void parse(int argc, char **argv, args_t *a) {
    memset(a, 0, sizeof(*a));
    a->n_predict = 512;
    a->threads = (int)sysconf(_SC_NPROCESSORS_ONLN);
    a->ctx = 8192;
    a->temp = 0.6f;
    a->top_k = 20;
    a->top_p = 0.95f;
    a->seed = (uint64_t)time(NULL);
    a->spec_k = 1;
    a->draft_vocab = 65536;
    a->think = 1;
    a->bench_tokens = 64;
    a->bench_prompt = 32;
    for (int i = 2; i < argc; i++) {
        const char *s = argv[i];
#define NEXT() (i + 1 < argc ? argv[++i] : (usage(), ""))
        if (!strcmp(s, "-m")) a->model = NEXT();
        else if (!strcmp(s, "-p")) a->prompt = NEXT();
        else if (!strcmp(s, "-s")) a->system = NEXT();
        else if (!strcmp(s, "-n")) a->n_predict = atoi(NEXT()), a->n_set = 1;
        else if (!strcmp(s, "-t")) a->threads = atoi(NEXT());
        else if (!strcmp(s, "-c")) a->ctx = atoi(NEXT()), a->ctx_set = 1;
        else if (!strcmp(s, "--host")) a->host = NEXT();
        else if (!strcmp(s, "--port")) a->port = atoi(NEXT());
        else if (!strcmp(s, "--slots")) a->slots = atoi(NEXT());
        else if (!strcmp(s, "--name")) a->name = NEXT();
        else if (!strcmp(s, "--think")) a->think = 2;
        else if (!strcmp(s, "--temp")) a->temp = (float)atof(NEXT());
        else if (!strcmp(s, "--top-k")) a->top_k = atoi(NEXT());
        else if (!strcmp(s, "--top-p")) a->top_p = (float)atof(NEXT());
        else if (!strcmp(s, "--min-p")) a->min_p = (float)atof(NEXT());
        else if (!strcmp(s, "--seed")) a->seed = strtoull(NEXT(), NULL, 10);
        else if (!strcmp(s, "--spec")) a->spec_k = atoi(NEXT());
        else if (!strcmp(s, "--draft-vocab")) a->draft_vocab = atoi(NEXT());
        else if (!strcmp(s, "--raw")) a->raw = 1;
        else if (!strcmp(s, "--no-think")) a->think = 0;
        else if (!strcmp(s, "--mlock")) a->mlock = 1;
        else if (!strcmp(s, "--tok")) a->tok_path = NEXT();
        else if (!strcmp(s, "--bench-tokens")) a->bench_tokens = atoi(NEXT());
        else if (!strcmp(s, "--bench-prompt")) a->bench_prompt = atoi(NEXT());
        else if (!strcmp(s, "-v")) a->verbose = 1;
        else if (!strcmp(s, "--no-adaptive")) a->no_adaptive = 1;
        else if (!strcmp(s, "--vocab-limit")) a->vocab_limit = atoi(NEXT());
        else if (!strcmp(s, "--experts")) a->experts = atoi(NEXT());
        else if (!strcmp(s, "--expert-p")) a->expert_p = (float)atof(NEXT());
        else {
            fprintf(stderr, "unknown option %s\n", s);
            usage();
        }
#undef NEXT
    }
}

typedef struct {
    const ik_tokenizer *tok;
    int last;
} print_ctx;

static int print_token(int t, void *u) {
    print_ctx *pc = u;
    pc->last = t;
    if (ik_tok_is_special(pc->tok, t)) return 0;
    int len;
    const char *s = ik_tok_piece(pc->tok, t, &len);
    fwrite(s, 1, len, stdout);
    fflush(stdout);
    return 0;
}

static void print_stats(const ik_gen_stats *S, const ik_state *st, int verbose) {
    fprintf(stderr, "\n[prefill %d tok in %.2fs: %.1f tok/s | decode %d tok in %.2fs: %.2f tok/s", S->n_prompt,
            S->t_prefill, S->n_prompt / (S->t_prefill > 0 ? S->t_prefill : 1), S->n_gen, S->t_decode,
            S->n_gen > 1 ? (S->n_gen - 1) / S->t_decode : 0.0);
    if (S->n_drafted)
        fprintf(stderr, " | spec: %d passes, accept %.1f%%, %.2f tok/pass", S->n_steps,
                100.0 * S->n_accepted / S->n_drafted, (double)(S->n_steps + S->n_accepted) / (S->n_steps ? S->n_steps : 1));
    fprintf(stderr, "]\n");
    if (verbose)
        fprintf(stderr, "[time: mixer %.2fs (attn core %.2fs), moe %.2fs, head %.2fs]\n", st->t_mixer, st->t_attn_core,
                st->t_moe, st->t_head);
}

static ik_tokenizer *load_tok(const args_t *a, const ik_model *m) {
    ik_tokenizer *t = NULL;
    if (a->tok_path) t = ik_tok_load_file(a->tok_path);
    else if (m->tok_blob) t = ik_tok_load_blob(m->tok_blob, m->tok_blob_size);
    if (!t) IK_DIE("no tokenizer (embed one with ik-convert --tokenizer, or pass --tok)");
    return t;
}

static void setup_params(const args_t *a, const ik_tokenizer *tok, ik_gen_params *gp) {
    memset(gp, 0, sizeof(*gp));
    gp->max_new = a->n_predict;
    gp->spec_k = a->spec_k;
    gp->draft_vocab = a->draft_vocab;
    gp->adaptive = !a->no_adaptive;
    ik_sampler_init(&gp->sampler, a->temp, a->top_k, a->top_p, a->seed);
    gp->sampler.min_p = a->min_p;
    int ids[] = {ik_tok_eos(tok), ik_tok_find(tok, "<|im_end|>"), ik_tok_find(tok, "<|endoftext|>")};
    for (int i = 0; i < 3; i++)
        if (ids[i] >= 0) gp->stop_ids[gp->n_stop++] = ids[i];
}

static char *build_turn(const args_t *a, const char *user, int first, int close_prev) {
    size_t n = strlen(user) + (a->system ? strlen(a->system) : 0) + 256;
    char *buf = malloc(n);
    buf[0] = 0;
    if (close_prev) strcat(buf, "<|im_end|>"); // previous reply was cut off by -n
    if (first && a->system) {
        strcat(buf, "<|im_start|>system\n");
        strcat(buf, a->system);
        strcat(buf, "<|im_end|>\n");
    }
    if (!first) strcat(buf, "\n");
    strcat(buf, "<|im_start|>user\n");
    strcat(buf, user);
    strcat(buf, "<|im_end|>\n<|im_start|>assistant\n");
    strcat(buf, a->think ? "<think>\n" : "<think>\n\n</think>\n\n");
    return buf;
}

static void apply_speed_opts(const args_t *a, ik_state *st, const ik_tokenizer *tok, int vocab) {
    st->experts_used = a->experts;
    st->expert_p = a->expert_p;
    if (a->vocab_limit > 0) {
        st->vocab_limit = a->vocab_limit;
        int lo = tok ? ik_tok_vocab(tok) : IK_MIN(vocab, 248044);
        if (tok) {
            const char *sp[] = {"<|endoftext|>", "<|im_start|>", "<|im_end|>", "<think>", "</think>", "<tool_call>"};
            for (int i = 0; i < 6; i++) {
                int id = ik_tok_find(tok, sp[i]);
                if (id >= 0 && id < lo) lo = id;
            }
        }
        st->vocab_tail0 = lo;
        st->vocab_tail1 = tok ? ik_tok_vocab(tok) : IK_MIN(vocab, 248070);
    }
}

static int cmd_bench(const args_t *a, ik_model *m, ik_pool *pool) {
    const ik_config *c = &m->cfg;
    ik_state *st = ik_state_create(m, pool, IK_MAX(a->ctx, a->bench_prompt + a->bench_tokens * 8 + 64));
    apply_speed_opts(a, st, NULL, c->vocab);
    uint64_t rs = 12345;
    int *toks = malloc(sizeof(int) * (a->bench_prompt + 8));
    for (int i = 0; i < a->bench_prompt; i++) {
        rs = rs * 6364136223846793005ULL + 1442695040888963407ULL;
        toks[i] = (int)((rs >> 33) % 30000);
    }
    double t0 = ik_time();
    for (int p = 0; p < a->bench_prompt; p += IK_MAX_BATCH) {
        int n = IK_MIN(IK_MAX_BATCH, a->bench_prompt - p);
        ik_forward(st, toks + p, n, 0, NULL);
    }
    double tp = ik_time() - t0;
    fprintf(stderr, "prefill: %d tokens in %.2fs (%.1f tok/s)\n", a->bench_prompt, tp, a->bench_prompt / tp);
    // warm-up + single-token decode
    int tok = toks[a->bench_prompt - 1];
    st->t_mixer = st->t_moe = st->t_head = st->t_attn_core = 0;
    const float *lg = ik_forward(st, &tok, 1, 0, NULL);
    tok = ik_argmax(lg, c->vocab) % 30000;
    st->t_mixer = st->t_moe = st->t_head = st->t_attn_core = 0;
    memset(st->prof, 0, sizeof st->prof);
    {
        extern _Atomic uint64_t ik_pool_spin_cycles, ik_pool_work_cycles, ik_pool_run_cycles, ik_pool_runs;
        ik_pool_spin_cycles = ik_pool_work_cycles = ik_pool_run_cycles = ik_pool_runs = 0;
        extern _Atomic uint64_t ik_pool_fn_idle[32], ik_pool_fn_time[32];
        for (int i = 0; i < 32; i++) ik_pool_fn_idle[i] = ik_pool_fn_time[i] = 0;
    }
    t0 = ik_time();
    double *tt = malloc(sizeof(double) * a->bench_tokens);
    for (int i = 0; i < a->bench_tokens; i++) {
        double s0 = ik_time();
        lg = ik_forward(st, &tok, 1, 0, NULL);
        tok = ik_argmax(lg, c->vocab) % 30000;
        tt[i] = ik_time() - s0;
    }
    double td = ik_time() - t0;
    double per = td / a->bench_tokens;
    // robust statistics: the desktop competes for CPU and memory bandwidth
    double best8 = 1e9;
    for (int i = 0; i + 8 <= a->bench_tokens; i++) {
        double s8 = 0;
        for (int j = 0; j < 8; j++) s8 += tt[i + j];
        if (s8 / 8 < best8) best8 = s8 / 8;
    }
    for (int i = 1; i < a->bench_tokens; i++)
        for (int j = i; j > 0 && tt[j] < tt[j - 1]; j--) {
            double x = tt[j]; tt[j] = tt[j - 1]; tt[j - 1] = x;
        }
    double med = tt[a->bench_tokens / 2];
    fprintf(stderr, "decode (no spec): %d tokens in %.2fs -> %.2f tok/s (mean %.1f ms, median %.1f ms, best-8 %.1f ms = %.2f tok/s)\n",
            a->bench_tokens, td, 1.0 / per, per * 1e3, med * 1e3, best8 * 1e3, 1.0 / best8);
    free(tt);
    for (int i = 0; i < PF_COUNT; i++)
        fprintf(stderr, "    %-12s %7.2f ms/token\n", ik_prof_names[i], st->prof[i] / a->bench_tokens * 1e3);
    {
        extern _Atomic uint64_t ik_pool_spin_cycles, ik_pool_work_cycles, ik_pool_run_cycles, ik_pool_runs;
        double sp = (double)ik_pool_spin_cycles, wk = (double)ik_pool_work_cycles;
        double tsc_hz = 2.4e9; // i5-6300U TSC
        if (sp + wk > 0)
            fprintf(stderr, "  worker threads: %.1f%% of time spin-waiting; %.0f dispatches/token, main thread in dispatches %.1f ms/token\n",
                    100 * sp / (sp + wk), (double)ik_pool_runs / a->bench_tokens, ik_pool_run_cycles / tsc_hz / a->bench_tokens * 1e3);
    }
    {
        extern void *ik_pool_fn_ptr[32];
        extern _Atomic uint64_t ik_pool_fn_idle[32], ik_pool_fn_time[32];
        for (int i = 0; i < 32 && ik_pool_fn_ptr[i]; i++)
            fprintf(stderr, "    task %p: %.2f ms/token wall, workers idle at tail %.2f ms/token (sum over workers)\n",
                    ik_pool_fn_ptr[i], ik_pool_fn_time[i] / 2.4e9 / a->bench_tokens * 1e3,
                    ik_pool_fn_idle[i] / 2.4e9 / a->bench_tokens * 1e3);
    }
    fprintf(stderr, "  per token: mixer %.1f ms (attn core %.2f), moe %.1f ms, head %.1f ms\n",
            st->t_mixer / a->bench_tokens * 1e3, st->t_attn_core / a->bench_tokens * 1e3,
            st->t_moe / a->bench_tokens * 1e3, st->t_head / a->bench_tokens * 1e3);
    if (a->spec_k > 0 && m->has_mtp) {
        int K = IK_MIN(a->spec_k, IK_MAX_VERIFY - 1);
        int iters = IK_MAX(8, a->bench_tokens / 4);
        float *hb = malloc(sizeof(float) * IK_MAX_VERIFY * c->hidden);
        int vt[IK_MAX_VERIFY];
        double tv = 0, tm = 0;
        double prof_save[PF_COUNT];
        memset(st->prof, 0, sizeof st->prof);
        for (int it = 0; it < iters; it++) {
            for (int k = 0; k <= K; k++) vt[k] = (tok + 7 * k + it) % 30000;
            double s0 = ik_time();
            // drafting cost: one catch-up pair batch (assume 2 accepted) + K-1 chained steps
            int P = st->pos;
            const float *dl = ik_mtp_forward(st, hb, vt, 2, P - 2 > 0 ? P - 2 : 0, a->draft_vocab, hb);
            for (int k = 1; k < K; k++) dl = ik_mtp_forward(st, hb, vt + k, 1, P + k - 1, a->draft_vocab, hb);
            (void)dl;
            double s1 = ik_time();
            memcpy(prof_save, st->prof, sizeof prof_save);
            ik_forward(st, vt, K + 1, IK_FWD_VERIFY | IK_FWD_ALL_LOGITS, hb);
            ik_commit(st, (it & 1) ? K + 1 : 1);
            tv += ik_time() - s1;
            for (int q = 0; q < PF_COUNT; q++) st->prof[q] = prof_save[q] + (st->prof[q] - prof_save[q]);
            tm += s1 - s0;
        }
        double pass = (tv + tm) / iters;
        if (a->verbose)
            for (int i = 0; i < PF_COUNT; i++)
                fprintf(stderr, "    %-12s %7.2f ms/step (incl. drafting)\n", ik_prof_names[i], st->prof[i] / iters * 1e3);
        fprintf(stderr, "spec K=%d: verify pass %.1f ms, drafting %.1f ms -> %.1f ms per step\n", K, tv / iters * 1e3,
                tm / iters * 1e3, pass * 1e3);
        fprintf(stderr, "  projected tok/s by per-draft acceptance rate:");
        for (double acc = 0.5; acc < 0.96; acc += 0.1) {
            double exp_tok = 0, pr = 1;
            for (int k = 0; k <= K; k++) {
                exp_tok += pr;
                pr *= acc;
            }
            fprintf(stderr, "  %.0f%%: %.1f", acc * 100, exp_tok / pass);
        }
        fprintf(stderr, "\n");
        free(hb);
    }
    free(toks);
    ik_state_free(st);
    return 0;
}

int main(int argc, char **argv) {
    if (argc < 2) usage();
    const char *cmd = argv[1];
    args_t a;
    parse(argc, argv, &a);
    if (!strcmp(cmd, "tokenize") && a.tok_path) {
        // tokenizer only: no model needed. Input from -p, or stdin if -p is "-"
        ik_tokenizer *tok = ik_tok_load_file(a.tok_path);
        IK_CHECK(tok, "cannot load %s", a.tok_path);
        char *text;
        if (a.prompt && strcmp(a.prompt, "-")) text = strdup(a.prompt);
        else {
            size_t cap = 1 << 20, len = 0;
            text = malloc(cap);
            size_t r;
            while ((r = fread(text + len, 1, cap - len - 1, stdin)) > 0) {
                len += r;
                if (len + 1 >= cap) text = realloc(text, cap *= 2);
            }
            text[len] = 0;
        }
        int cap = (int)strlen(text) + 16;
        int *ids = malloc(sizeof(int) * cap);
        int n = ik_tok_encode(tok, text, 1, ids, cap);
        for (int i = 0; i < n; i++) printf("%d%s", ids[i], i + 1 < n ? " " : "\n");
        if (n == 0) printf("\n");
        return 0;
    }
    if (!a.model) usage();
    ik_model model;
    if (ik_model_load(&model, a.model, a.mlock) != 0) return 1;
    if (!strcmp(cmd, "info")) {
        ik_model_print(&model);
        return 0;
    }
    if (a.verbose) ik_model_print(&model);
    if (!strcmp(cmd, "tokenize")) {
        ik_tokenizer *tok = load_tok(&a, &model);
        int *ids = malloc(sizeof(int) * (strlen(a.prompt ? a.prompt : "") + 16));
        int n = ik_tok_encode(tok, a.prompt ? a.prompt : "", 1, ids, (int)strlen(a.prompt ? a.prompt : "") + 16);
        for (int i = 0; i < n; i++) printf("%d%s", ids[i], i + 1 < n ? " " : "\n");
        return 0;
    }
    ik_pool *pool = ik_pool_create(a.threads);
    if (!strcmp(cmd, "mmbench")) {
        extern void ik_debug_mmbench(ik_state *, int);
        ik_state *st = ik_state_create(&model, pool, 256);
        ik_debug_mmbench(st, a.n_predict > 0 && a.n_predict < 600 ? a.n_predict : 40);
        return 0;
    }
    if (!strcmp(cmd, "ppl")) {
        // perplexity of a text file (-p PATH): a numerical sanity check on real weights
        ik_tokenizer *tok = load_tok(&a, &model);
        IK_CHECK(a.prompt, "ppl needs -p FILE");
        FILE *f = fopen(a.prompt, "rb");
        IK_CHECK(f, "cannot open %s", a.prompt);
        fseek(f, 0, SEEK_END);
        long L = ftell(f);
        fseek(f, 0, SEEK_SET);
        char *text = malloc(L + 1);
        IK_CHECK(fread(text, 1, L, f) == (size_t)L, "read");
        text[L] = 0;
        fclose(f);
        int *ids = malloc(sizeof(int) * (L + 16));
        int n = ik_tok_encode(tok, text, 0, ids, (int)L + 16);
        if (a.n_predict > 0 && n > a.n_predict) n = a.n_predict;
        ik_state *st = ik_state_create(&model, pool, n + 16);
        apply_speed_opts(&a, st, tok, model.cfg.vocab);
        const int V = model.cfg.vocab;
        double nll = 0;
        int cnt = 0, top1 = 0;
        double t0 = ik_time();
        for (int i = 0; i + 1 < n; i += IK_MAX_VERIFY) {
            int b = IK_MIN(IK_MAX_VERIFY, n - 1 - i);
            const float *lg = ik_forward(st, ids + i, b, IK_FWD_ALL_LOGITS, NULL);
            for (int j = 0; j < b; j++) {
                const float *r = lg + (size_t)j * V;
                float mx = r[0];
                for (int v = 1; v < V; v++) mx = fmaxf(mx, r[v]);
                double se = 0;
                for (int v = 0; v < V; v++) se += exp((double)r[v] - mx);
                int target = ids[i + j + 1];
                nll += -(r[target] - mx - log(se));
                top1 += ik_argmax(r, V) == target;
                cnt++;
            }
            if ((cnt & 63) < IK_MAX_VERIFY)
                fprintf(stderr, "\r%d/%d tokens  ppl %.3f  top-1 %.1f%%", cnt, n - 1, exp(nll / cnt), 100.0 * top1 / cnt);
        }
        fprintf(stderr, "\r%d tokens: perplexity %.3f, top-1 accuracy %.1f%% (%.1fs), %.2f experts/token-layer\n", cnt,
                exp(nll / cnt), 100.0 * top1 / cnt, ik_time() - t0,
                st->expert_tokens ? (double)st->experts_run / st->expert_tokens : 0.0);
        return 0;
    }
    if (!strcmp(cmd, "bench")) {
        cmd_bench(&a, &model, pool);
        ik_pool_destroy(pool);
        return 0;
    }
    ik_tokenizer *tok = load_tok(&a, &model);
    if (!strcmp(cmd, "serve")) {
        ik_serve_opts so = {0};
        so.host = a.host ? a.host : "127.0.0.1";
        so.port = a.port > 0 ? a.port : 8080;
        so.ctx = a.ctx_set ? a.ctx : 32768;
        so.think = a.think == 2;
        so.spec_k = a.spec_k;
        so.draft_vocab = a.draft_vocab;
        so.experts = a.experts;
        so.max_tokens = a.n_set ? a.n_predict : 4096;
        so.slots = a.slots > 0 ? a.slots : 2;
        so.model_name = a.name ? a.name : "qwen3.5-35b-a3b";
        return ik_serve(&model, tok, pool, &so);
    }
    ik_state *st = ik_state_create(&model, pool, a.ctx);
    apply_speed_opts(&a, st, tok, model.cfg.vocab);
    ik_engine *eng = ik_engine_create(st);
    ik_gen_params gp;
    setup_params(&a, tok, &gp);
    print_ctx pc = {tok, -1};
    if (!strcmp(cmd, "run")) {
        IK_CHECK(a.prompt, "run needs -p");
        char *text = a.raw ? strdup(a.prompt) : build_turn(&a, a.prompt, 1, 0);
        int cap = (int)strlen(text) + 16;
        int *ids = malloc(sizeof(int) * cap);
        int n = ik_tok_encode(tok, text, 1, ids, cap);
        ik_gen_stats S;
        ik_engine_generate(eng, ids, n, &gp, print_token, &pc, &S);
        print_stats(&S, st, a.verbose);
        free(ids);
        free(text);
    } else if (!strcmp(cmd, "chat")) {
        char line[65536];
        int first = 1;
        fprintf(stderr, "chat (empty line or Ctrl-D to quit)\n");
        for (;;) {
            fprintf(stderr, "\n> ");
            ik_pool_sleep(pool);
            if (!fgets(line, sizeof line, stdin)) break;
            size_t L = strlen(line);
            while (L && (line[L - 1] == '\n' || line[L - 1] == '\r')) line[--L] = 0;
            if (!L) break;
            // the engine keeps the final sampled token pending; if it was not
            // <|im_end|> the assistant turn must be closed explicitly
            int im_end = ik_tok_find(tok, "<|im_end|>");
            int last = first ? -1 : ik_engine_last_token(eng);
            char *text = build_turn(&a, line, first, !first && last != im_end && last != ik_tok_eos(tok));
            first = 0;
            int cap = (int)strlen(text) + 16;
            int *ids = malloc(sizeof(int) * cap);
            int n = ik_tok_encode(tok, text, 1, ids, cap);
            ik_gen_stats S;
            ik_engine_generate(eng, ids, n, &gp, print_token, &pc, &S);
            print_stats(&S, st, a.verbose);
            free(ids);
            free(text);
        }
    } else {
        usage();
    }
    ik_engine_free(eng);
    ik_state_free(st);
    ik_tok_free(tok);
    ik_pool_destroy(pool);
    ik_model_free(&model);
    return 0;
}

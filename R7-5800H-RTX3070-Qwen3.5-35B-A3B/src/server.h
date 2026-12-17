// OpenAI-compatible HTTP server (`qe serve`), ported from the i5-6300U engine.
// It talks to the engine through the small C API in ik_compat.h.
#pragma once
#include "common.h"
#include "tokenizer.h"
#include "sampler.h"

#define IK_MAX_VERIFY 1

typedef struct ik_engine ik_engine;
typedef struct ik_snapshot ik_snapshot;

typedef struct {
    int max_new;
    int spec_k, draft_vocab, adaptive;   // unused (no MTP head in the GGUF)
    void (*on_prefill)(void *hook_user);
    void *hook_user;
    ik_sampler sampler;
    int stop_ids[8];
    int n_stop;
} ik_gen_params;

typedef struct {
    int n_prompt, n_gen;
    double t_prefill, t_decode;
    int n_steps, n_drafted, n_accepted;
} ik_gen_stats;

typedef int (*ik_token_cb)(int token, void *user);

void ik_engine_reset(ik_engine *e);
int ik_engine_generate(ik_engine *e, const int *prompt, int n_prompt, const ik_gen_params *p, ik_token_cb cb, void *user,
                       ik_gen_stats *stats);
int ik_engine_history(const ik_engine *e, int *out, int max);
int ik_engine_last_token(const ik_engine *e);
void ik_engine_feed(ik_engine *e, const int *toks, int n, int spec);
int ik_engine_pos(const ik_engine *e);
int ik_engine_ntok(const ik_engine *e);
void ik_engine_idle(ik_engine *e);
// snapshots are not implemented (prefix reuse of the live state only)
static inline ik_snapshot *ik_engine_snapshot(const ik_engine *e) { (void)e; return 0; }
static inline int ik_snapshot_usable(const ik_engine *e, const ik_snapshot *s, const int *t, int n) { (void)e; (void)s; (void)t; (void)n; return 0; }
static inline void ik_engine_restore(ik_engine *e, const ik_snapshot *s) { (void)e; (void)s; }
static inline int ik_snapshot_pos(const ik_snapshot *s) { (void)s; return 0; }
static inline void ik_snapshot_free(ik_snapshot *s) { (void)s; }

typedef struct {
    const char *host;
    int port;
    int ctx;
    int think;
    int spec_k, draft_vocab, experts;
    int max_tokens;
    int slots;
    const char *model_name;
} ik_serve_opts;

int ik_serve(ik_engine *e, const ik_tokenizer *tok, const ik_serve_opts *opts);

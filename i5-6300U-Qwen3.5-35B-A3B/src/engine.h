// Generation driver: prefill, decode, MTP self-speculative decoding.
#pragma once
#include "model.h"
#include "sampler.h"
#include "tokenizer.h"

typedef struct {
    int max_new;        // max tokens to generate
    int spec_k;         // MTP draft tokens per step (0 = off)
    int draft_vocab;    // vocabulary prefix used for drafting (0 = full)
    int adaptive;       // turn drafting off while it is slower than plain decoding
    // called once the prompt has been processed, before the first token is sampled
    void (*on_prefill)(void *hook_user);
    // testing: override draft token for absolute position pos (return < 0 to keep MTP's)
    int (*draft_hook)(void *hook_user, int pos);
    void *hook_user;
    ik_sampler sampler;
    int stop_ids[8];
    int n_stop;
    int echo_stats;
} ik_gen_params;

typedef struct {
    int n_prompt, n_gen;
    double t_prefill, t_decode;
    int n_steps;        // decode forward passes
    int n_drafted, n_accepted;
} ik_gen_stats;

// Called for each generated token; return non-zero to stop.
typedef int (*ik_token_cb)(int token, void *user);

typedef struct ik_engine ik_engine;

ik_engine *ik_engine_create(ik_state *st);
void ik_engine_free(ik_engine *e);
void ik_engine_reset(ik_engine *e);
// Append prompt tokens and generate. The conversation state is kept, so a
// later call continues from where this one stopped.
int ik_engine_generate(ik_engine *e, const int *prompt, int n_prompt, const ik_gen_params *p, ik_token_cb cb,
                       void *user, ik_gen_stats *stats);
// Copy the conversation token history (prompt + generated) into out.
int ik_engine_history(const ik_engine *e, int *out, int max);
// Last token of the history (the pending token after a generate call), or -1.
int ik_engine_last_token(const ik_engine *e);

// Process tokens (append to the history) without sampling anything.
void ik_engine_feed(ik_engine *e, const int *toks, int n, int spec);
// Number of processed tokens / tokens in the history (incl. a pending one).
int ik_engine_pos(const ik_engine *e);
int ik_engine_ntok(const ik_engine *e);

// State snapshots (recurrent state + token prefix), for reusing processed
// prompt prefixes across requests. Take one only when no token is pending.
typedef struct ik_snapshot ik_snapshot;
ik_snapshot *ik_engine_snapshot(const ik_engine *e);
// 1 if the snapshot can be restored now (its tokens are still what the KV
// cache holds) and is a prefix of toks[0..n).
int ik_snapshot_usable(const ik_engine *e, const ik_snapshot *s, const int *toks, int n);
void ik_engine_restore(ik_engine *e, const ik_snapshot *s);
int ik_snapshot_pos(const ik_snapshot *s);
size_t ik_snapshot_bytes(const ik_snapshot *s);
void ik_snapshot_free(ik_snapshot *s);

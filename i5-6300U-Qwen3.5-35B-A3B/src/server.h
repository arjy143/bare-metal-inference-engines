// OpenAI-compatible HTTP server (`ik serve`).
#pragma once
#include "engine.h"

typedef struct {
    const char *host;
    int port;
    int ctx;
    int think;        // default for enable_thinking
    int spec_k;
    int draft_vocab;
    int experts;
    int max_tokens;   // default max completion tokens
    int slots;        // independent conversation slots (1 or 2)
    const char *model_name;
} ik_serve_opts;

int ik_serve(const ik_model *model, const ik_tokenizer *tok, ik_pool *pool, const ik_serve_opts *opts);

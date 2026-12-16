// Qwen3.5-MoE (hybrid Gated-DeltaNet / gated-attention MoE) model definition.
#pragma once
#include "common.h"
#include "quant.h"
#include "threadpool.h"

#define IKM_MAGIC 0x314d4b49u /* "IKM1" */
#define IKM_VERSION 1
#define IK_MAX_LAYERS 128
#define IK_MAX_BATCH 64   // max tokens per forward call
#define IK_MAX_VERIFY 8   // max tokens per speculative verify pass
#define IK_TENSOR_NAME 96

typedef struct {
    int32_t n_layers;
    int32_t hidden;
    int32_t vocab;
    int32_t n_heads;
    int32_t n_kv_heads;
    int32_t head_dim;
    int32_t rope_dim;
    float rope_theta;
    float rms_eps;
    int32_t lin_nk;   // linear-attention key heads
    int32_t lin_nv;   // linear-attention value heads
    int32_t lin_dk;
    int32_t lin_dv;
    int32_t conv_k;
    int32_t n_experts;
    int32_t n_experts_used;
    int32_t moe_inter;
    int32_t shared_inter;
    int32_t n_mtp;
    int32_t norm_topk;
    uint8_t layer_full[IK_MAX_LAYERS]; // 1 = full attention, 0 = gated delta net
    int32_t reserved[30];
} ik_config;

typedef struct {
    char name[IK_TENSOR_NAME];
    int32_t type;
    int32_t ndim;
    int64_t dims[4]; // dims[ndim-1] is the contiguous (input) dimension
    uint64_t offset;
    uint64_t nbytes;
} ikm_tensor;

typedef struct {
    uint32_t magic;
    uint32_t version;
    ik_config cfg;
    uint32_t n_tensors;
    uint32_t pad;
} ikm_header;

// A 2-D matrix [rows, cols] (or a stack of experts, each [rows, cols]).
typedef struct {
    int type;
    int64_t rows, cols;
    size_t row_bytes;
    const uint8_t *data;
    int64_t n_mat;       // >1 for expert stacks
    size_t mat_bytes;    // bytes per expert
} ik_mat;

static inline const uint8_t *ik_mat_row(const ik_mat *m, int64_t r) { return m->data + (size_t)r * m->row_bytes; }
static inline ik_mat ik_mat_sub(const ik_mat *m, int64_t e) {
    ik_mat s = *m;
    s.data = m->data + (size_t)e * m->mat_bytes;
    s.n_mat = 1;
    return s;
}

typedef struct {
    int is_full;
    const float *attn_norm, *post_norm;
    // gated attention
    ik_mat wq, wk, wv, wo;
    const float *q_norm, *k_norm;
    // gated delta net
    ik_mat w_qkv, w_z, w_ba, w_out;   // w_ba = [b rows; a rows]
    const float *conv_w;              // [conv_dim][conv_k]
    const float *conv_wT;             // [conv_k][conv_dim] (transposed copy, owned)
    const float *A_log, *dt_bias, *ssm_norm;
    // MoE
    ik_mat router;      // [n_experts + 1, hidden]; last row = shared expert gate
    ik_mat exp_gate_up; // n_experts x [2*inter, hidden]
    ik_mat exp_down;    // n_experts x [hidden, inter]
    ik_mat sh_gate_up;  // [2*shared_inter, hidden]
    ik_mat sh_down;     // [hidden, shared_inter]
} ik_layer;

typedef struct {
    const float *pre_fc_norm_emb, *pre_fc_norm_hidden, *norm;
    ik_mat fc; // [hidden, 2*hidden]
    ik_layer layer;
} ik_mtp;

typedef struct {
    ik_config cfg;
    ik_layer layers[IK_MAX_LAYERS];
    ik_mtp mtp;
    int has_mtp;
    ik_mat embed;  // [vocab, hidden]
    ik_mat lm_head; // [vocab, hidden]
    const float *final_norm;
    const uint8_t *tok_blob;
    size_t tok_blob_size;
    // mapping
    void *map;
    size_t map_size;
    int fd;
    const ikm_tensor *tensors;
    int n_tensors;
    size_t weight_bytes;
} ik_model;

// Derived dims
static inline int ik_key_dim(const ik_config *c) { return c->lin_nk * c->lin_dk; }
static inline int ik_val_dim(const ik_config *c) { return c->lin_nv * c->lin_dv; }
static inline int ik_conv_dim(const ik_config *c) { return 2 * ik_key_dim(c) + ik_val_dim(c); }

int ik_model_load(ik_model *m, const char *path, int lock_memory);
void ik_model_free(ik_model *m);
void ik_model_print(const ik_model *m);

// ----------------------------------------------------------------------------
// Inference state
// ----------------------------------------------------------------------------
typedef struct ik_scratch ik_scratch;

typedef struct {
    const ik_model *model;
    ik_pool *pool;
    int max_ctx;
    int pos;                     // committed tokens
    // per layer recurrent state
    float *ssm[IK_MAX_LAYERS];     // [nv][dk][dv]
    float *ssm_alt[IK_MAX_LAYERS]; // verify target buffer
    float *conv[IK_MAX_LAYERS];    // [(conv_k-1)][conv_dim], oldest first
    uint16_t *kc[IK_MAX_LAYERS];   // [max_ctx][nkv][hd] fp16
    uint16_t *vc[IK_MAX_LAYERS];
    // MTP attention cache
    uint16_t *mtp_kc, *mtp_vc;
    // pending verify info
    int verify_n;                  // tokens in last verify pass (0 if none pending)
    float *replay[IK_MAX_LAYERS];  // [IK_MAX_VERIFY][conv_dim + 2*nv] saved recurrence inputs
    float *conv_in[IK_MAX_LAYERS]; // [IK_MAX_VERIFY][conv_dim] raw conv inputs (pre-conv)
    ik_scratch *s;
    // optional (lossy) output vocabulary restriction: logits are computed for
    // ids [0, vocab_limit) and [vocab_tail0, vocab_tail1) only; others = -inf
    int vocab_limit, vocab_tail0, vocab_tail1;
    // optional (lossy) number of routed experts per token (0 = model default)
    int experts_used;
    float expert_p; // optional (lossy) dynamic expert pruning threshold (0 = off)
    // stats
    double t_mixer, t_moe, t_head, t_attn_core;
    double prof[16];
    long experts_run, expert_tokens; // routed experts executed / (token, layer) pairs
} ik_state;

enum { PF_NORMQ, PF_INPROJ, PF_DN, PF_ATTN, PF_OUTPROJ, PF_ROUTER, PF_ROUTE, PF_GU, PF_HQ, PF_DOWN, PF_HEAD, PF_COUNT };
extern const char *ik_prof_names[PF_COUNT];

ik_state *ik_state_create(const ik_model *m, ik_pool *pool, int max_ctx);
void ik_state_free(ik_state *st);
void ik_state_reset(ik_state *st);

enum {
    IK_FWD_VERIFY = 1,      // do not commit recurrent state (call ik_commit afterwards)
    IK_FWD_ALL_LOGITS = 2,  // compute logits for every token (else last token only)
    IK_FWD_NO_LOGITS = 4,
};

// Run n tokens (n <= IK_MAX_BATCH; n <= IK_MAX_VERIFY in verify mode) starting at
// position st->pos. Returns pointer to logits [n_out][vocab] (n_out = n with
// ALL_LOGITS, else 1). hidden_out (optional) receives final normed hidden states
// [n][hidden]. Without VERIFY the tokens are committed (st->pos += n).
const float *ik_forward(ik_state *st, const int *tokens, int n, int flags, float *hidden_out);

// After a VERIFY forward: keep the first m (1..n) tokens.
void ik_commit(ik_state *st, int m);

// MTP draft head: given main-model final hidden states h[n] (for positions
// pos0..pos0+n-1) and the next tokens tok[n] (token at pos+1), run the MTP
// layer, writing its attention cache at those positions. Returns logits for the
// last row over the first `draft_vocab` vocabulary entries, and the MTP output
// hidden (normed) of the last row in hidden_out.
const float *ik_mtp_forward(ik_state *st, const float *h, const int *tok, int n, int pos0, int draft_vocab,
                            float *hidden_out);

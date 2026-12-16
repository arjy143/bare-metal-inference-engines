// ik-convert: HuggingFace Qwen3.5-MoE safetensors -> IKM (quantised) model file.
//
//   ik-convert MODEL_DIR out.ikm [--tokenizer tok.bin] [--preset NAME] [--type-CAT TYPE ...]
//   ik-convert --synthetic out.ikm [--config config.json] [--experts N] [--layers N] ...
//
// Categories: embed lm_head attn ssm ssm_ba router shared exp_gu exp_down mtp_fc mtp_attn mtp_exp
#define _GNU_SOURCE
#include "../src/model.h"
#include "../src/quant.h"
#include "json.h"
#include <dirent.h>
#include <stdarg.h>
#include <fcntl.h>
#include <pthread.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

// ---------------------------------------------------------------------------
// safetensors index
// ---------------------------------------------------------------------------
typedef struct {
    char *name;
    int dtype; // IK_F32 / IK_F16 / IK_BF16
    int ndim;
    int64_t shape[8];
    const uint8_t *data;
} st_tensor;

static st_tensor *g_st;
static int g_nst, g_capst;

static void add_shard(const char *path) {
    int fd = open(path, O_RDONLY);
    IK_CHECK(fd >= 0, "open %s", path);
    struct stat sb;
    fstat(fd, &sb);
    uint8_t *map = mmap(NULL, sb.st_size, PROT_READ, MAP_SHARED, fd, 0);
    IK_CHECK(map != MAP_FAILED, "mmap %s", path);
    madvise(map, sb.st_size, MADV_SEQUENTIAL);
    uint64_t hlen;
    memcpy(&hlen, map, 8);
    jnode *h = j_parse((const char *)map + 8, hlen);
    IK_CHECK(h && h->type == J_OBJ, "bad safetensors header in %s", path);
    const uint8_t *base = map + 8 + hlen;
    for (jnode *t = h->child; t; t = t->next) {
        if (!strcmp(t->key, "__metadata__")) continue;
        if (g_nst == g_capst) {
            g_capst = g_capst ? g_capst * 2 : 1024;
            g_st = realloc(g_st, sizeof(st_tensor) * g_capst);
        }
        st_tensor *s = &g_st[g_nst++];
        memset(s, 0, sizeof(*s));
        s->name = strdup(t->key);
        const char *dt = j_get(t, "dtype")->str;
        s->dtype = !strcmp(dt, "F32") ? IK_F32 : !strcmp(dt, "F16") ? IK_F16 : !strcmp(dt, "BF16") ? IK_BF16 : -1;
        IK_CHECK(s->dtype >= 0, "unsupported dtype %s for %s", dt, s->name);
        jnode *shape = j_get(t, "shape");
        s->ndim = j_len(shape);
        IK_CHECK(s->ndim <= 8, "%s: too many dims", s->name);
        for (int i = 0; i < s->ndim; i++) s->shape[i] = (int64_t)j_at(shape, i)->num;
        jnode *offs = j_get(t, "data_offsets");
        s->data = base + (uint64_t)j_at(offs, 0)->num;
    }
}

static const st_tensor *st_find(const char *name) {
    for (int i = 0; i < g_nst; i++)
        if (!strcmp(g_st[i].name, name)) return &g_st[i];
    return NULL;
}

static const st_tensor *st_need(const char *name) {
    const st_tensor *t = st_find(name);
    IK_CHECK(t, "missing tensor %s in checkpoint", name);
    return t;
}

static int64_t st_cols(const st_tensor *t) { return t->shape[t->ndim - 1]; }
static int64_t st_numel(const st_tensor *t) {
    int64_t n = 1;
    for (int i = 0; i < t->ndim; i++) n *= t->shape[i];
    return n;
}

static void st_row(const st_tensor *t, int64_t row, int64_t cols, float *dst) {
    const uint8_t *p = t->data;
    int es = t->dtype == IK_F32 ? 4 : 2;
    p += (size_t)row * cols * es;
    if (t->dtype == IK_F32) memcpy(dst, p, cols * 4);
    else if (t->dtype == IK_F16) {
        const uint16_t *h = (const uint16_t *)p;
        for (int64_t i = 0; i < cols; i++) dst[i] = ik_f16_to_f32(h[i]);
    } else {
        const uint16_t *h = (const uint16_t *)p;
        for (int64_t i = 0; i < cols; i++) dst[i] = ik_bf16_to_f32(h[i]);
    }
}

// ---------------------------------------------------------------------------
// Output tensor descriptions
// ---------------------------------------------------------------------------
enum { SRC_ROWS, SRC_EXPERTS_SPLIT, SRC_RAW, SRC_SYNTH };
#define MAX_PARTS 4

typedef struct {
    char name[IK_TENSOR_NAME];
    int type;
    int ndim;
    int64_t dims[4];
    int src;
    // SRC_ROWS: concatenation of parts along rows (each part's rows reshaped to cols)
    const st_tensor *parts[MAX_PARTS];
    int nparts;
    float add; // value added to every element (norm +1 folding)
    // SRC_EXPERTS_SPLIT: per expert, rows = concat of named tensors
    char exp_fmt[MAX_PARTS][160];
    int exp_nfmt;
    int n_exp;
    // SRC_RAW
    const uint8_t *raw;
    size_t raw_size;
    // SRC_SYNTH
    int synth_kind; // 0 = gaussian matrix, 1 = ones (norm), 2 = A_log, 3 = dt_bias, 4 = conv
    int rt_type;    // >= 0: round-trip through this type, store f32
    uint64_t offset, nbytes;
} out_tensor;

static int g_roundtrip = 0; // store quantise->dequantise round trip as f32 (testing)
static int g_dry = 0;       // only print the layout
static out_tensor *g_out;
static int g_nout, g_capout;

static out_tensor *new_out(const char *name, int type, int ndim, int64_t d0, int64_t d1, int64_t d2) {
    if (g_nout == g_capout) {
        g_capout = g_capout ? g_capout * 2 : 256;
        g_out = realloc(g_out, sizeof(out_tensor) * g_capout);
    }
    out_tensor *o = &g_out[g_nout++];
    memset(o, 0, sizeof(*o));
    snprintf(o->name, sizeof o->name, "%s", name);
    o->ndim = ndim;
    o->dims[0] = d0;
    o->dims[1] = d1;
    o->dims[2] = d2;
    int64_t cols = o->dims[ndim - 1];
    // quantised types need cols % QK == 0
    if (ik_type_is_quant(type) && cols % QK != 0) type = IK_F16;
    if (ndim == 1) type = IK_F32;
    o->type = type;
    o->rt_type = -1;
    if (g_roundtrip && ik_type_is_quant(type)) {
        o->rt_type = type;
        o->type = IK_F32;
    }
    return o;
}

static int64_t out_rows(const out_tensor *o) {
    int64_t r = 1;
    for (int i = 0; i < o->ndim - 1; i++) r *= o->dims[i];
    return r;
}
static int64_t out_cols(const out_tensor *o) { return o->dims[o->ndim - 1]; }

// ---------------------------------------------------------------------------
// Synthetic data
// ---------------------------------------------------------------------------
#define SYN_POOL 61
static uint64_t g_seed = 0x1234567;
static float synth_gauss(uint64_t *s) {
    double u1, u2;
    *s = *s * 6364136223846793005ULL + 1442695040888963407ULL;
    u1 = ((*s >> 11) + 1.0) / 9007199254740993.0;
    *s = *s * 6364136223846793005ULL + 1442695040888963407ULL;
    u2 = (*s >> 11) / 9007199254740992.0;
    return (float)(sqrt(-2.0 * log(u1)) * cos(2 * M_PI * u2));
}

static void synth_row(const out_tensor *o, int64_t row, int64_t cols, float *dst) {
    uint64_t s = g_seed ^ (uint64_t)(row % SYN_POOL) * 0x9E3779B97F4A7C15ULL ^ (uint64_t)cols * 31;
    switch (o->synth_kind) {
    case 1: for (int64_t i = 0; i < cols; i++) dst[i] = 1.0f; break;
    case 2: for (int64_t i = 0; i < cols; i++) dst[i] = logf(1.0f + 15.0f * (float)((i * 37) % 100) / 100.0f); break;
    case 3: for (int64_t i = 0; i < cols; i++) dst[i] = 1.0f; break;
    case 4: for (int64_t i = 0; i < cols; i++) dst[i] = 0.4f * synth_gauss(&s); break;
    default: {
        float sc = 1.0f / sqrtf((float)cols);
        for (int64_t i = 0; i < cols; i++) dst[i] = sc * synth_gauss(&s);
    }
    }
}

// ---------------------------------------------------------------------------
// Row production
// ---------------------------------------------------------------------------
static void produce_row(const out_tensor *o, int64_t row, float *dst) {
    const int64_t cols = out_cols(o);
    if (o->src == SRC_SYNTH) {
        synth_row(o, row, cols, dst);
        return;
    }
    if (o->src == SRC_ROWS) {
        int64_t r = row;
        for (int k = 0; k < o->nparts; k++) {
            const st_tensor *t = o->parts[k];
            int64_t prow = st_numel(t) / cols;
            if (r < prow) {
                st_row(t, r, cols, dst);
                if (o->add != 0)
                    for (int64_t i = 0; i < cols; i++) dst[i] += o->add;
                return;
            }
            r -= prow;
        }
        IK_DIE("row %ld out of range for %s", (long)row, o->name);
    }
    if (o->src == SRC_EXPERTS_SPLIT) {
        int64_t rows_per_exp = o->dims[1];
        int e = (int)(row / rows_per_exp);
        int64_t r = row % rows_per_exp;
        for (int k = 0; k < o->exp_nfmt; k++) {
            char nm[200];
            snprintf(nm, sizeof nm, o->exp_fmt[k], e);
            const st_tensor *t = st_need(nm);
            int64_t prow = st_numel(t) / cols;
            if (r < prow) {
                st_row(t, r, cols, dst);
                return;
            }
            r -= prow;
        }
        IK_DIE("expert row out of range for %s", o->name);
    }
    IK_DIE("bad source");
}

typedef struct {
    const out_tensor *o;
    int64_t r0, r1;
    uint8_t *buf;
    size_t row_bytes;
    int ith, nth;
    // synthetic: quantised pool
    const uint8_t *pool;
} job_t;

static void *job_fn(void *arg) {
    job_t *j = arg;
    const int64_t cols = out_cols(j->o);
    float *row = malloc(cols * 4);
    for (int64_t r = j->r0 + j->ith; r < j->r1; r += j->nth) {
        uint8_t *dst = j->buf + (size_t)(r - j->r0) * j->row_bytes;
        if (j->pool) {
            memcpy(dst, j->pool + (size_t)(r % SYN_POOL) * j->row_bytes, j->row_bytes);
            continue;
        }
        produce_row(j->o, r, row);
        if (j->o->rt_type >= 0) {
            uint8_t *tmp = malloc(ik_row_size(j->o->rt_type, cols));
            ik_quantize_row(j->o->rt_type, row, tmp, cols);
            ik_dequantize_row(j->o->rt_type, tmp, row, cols);
            free(tmp);
        }
        ik_quantize_row(j->o->type, row, dst, cols);
    }
    free(row);
    return NULL;
}

static int g_threads = 4;

static void write_tensor(FILE *f, const out_tensor *o) {
    if (o->src == SRC_RAW) {
        fwrite(o->raw, 1, o->raw_size, f);
        return;
    }
    const int64_t rows = out_rows(o), cols = out_cols(o);
    const size_t rb = ik_row_size(o->type, cols);
    uint8_t *pool = NULL;
    if (o->src == SRC_SYNTH) {
        pool = malloc(rb * SYN_POOL);
        float *tmp = malloc(cols * 4);
        for (int i = 0; i < SYN_POOL; i++) {
            synth_row(o, i, cols, tmp);
            ik_quantize_row(o->type, tmp, pool + (size_t)i * rb, cols);
        }
        free(tmp);
    }
    int64_t chunk = IK_MAX(1, (int64_t)(64 << 20) / (int64_t)rb);
    uint8_t *buf = malloc(rb * IK_MIN(chunk, rows));
    for (int64_t r0 = 0; r0 < rows; r0 += chunk) {
        int64_t r1 = IK_MIN(rows, r0 + chunk);
        pthread_t th[64];
        job_t jobs[64];
        int nth = IK_MIN(g_threads, 64);
        for (int t = 0; t < nth; t++) {
            jobs[t] = (job_t){o, r0, r1, buf, rb, t, nth, pool};
            pthread_create(&th[t], NULL, job_fn, &jobs[t]);
        }
        for (int t = 0; t < nth; t++) pthread_join(th[t], NULL);
        fwrite(buf, 1, rb * (r1 - r0), f);
    }
    free(buf);
    free(pool);
}

// ---------------------------------------------------------------------------
// Recipe
// ---------------------------------------------------------------------------
enum { C_EMBED, C_LMHEAD, C_ATTN, C_SSM, C_SSM_BA, C_ROUTER, C_SHARED, C_EXP_GU, C_EXP_DOWN, C_MTP_FC, C_MTP_ATTN,
       C_MTP_EXP, C_COUNT };
static const char *CAT_NAMES[C_COUNT] = {"embed", "lm_head", "attn", "ssm", "ssm_ba", "router", "shared",
                                         "exp_gu", "exp_down", "mtp_fc", "mtp_attn", "mtp_exp"};
static int g_types[C_COUNT];

static void preset(const char *name) {
    int q2 = IK_Q2, q3 = IK_Q3, q4 = IK_Q4, q8 = IK_Q8;
    if (!strcmp(name, "default")) { // ~11 GiB for Qwen3.5-35B-A3B
        int t[C_COUNT] = {q4, q4, q4, q4, q8, q8, q4, q2, q2, q4, q4, q2};
        memcpy(g_types, t, sizeof t);
    } else if (!strcmp(name, "fast")) { // smaller dense part: fewer bytes per token
        int t[C_COUNT] = {q4, q3, q3, q3, q8, q8, q4, q2, q2, q3, q3, q2};
        memcpy(g_types, t, sizeof t);
    } else if (!strcmp(name, "quality")) { // ~16 GiB
        int t[C_COUNT] = {q4, q4, q4, q4, q8, q8, q8, q3, q3, q4, q4, q3};
        memcpy(g_types, t, sizeof t);
    } else if (!strcmp(name, "f32")) {
        for (int i = 0; i < C_COUNT; i++) g_types[i] = IK_F32;
    } else if (!strcmp(name, "q8")) {
        for (int i = 0; i < C_COUNT; i++) g_types[i] = q8;
    } else {
        IK_DIE("unknown preset %s (default|fast|quality|q8|f32)", name);
    }
}

// ---------------------------------------------------------------------------
// Build output tensor list
// ---------------------------------------------------------------------------
static ik_config g_cfg;
static int g_synth = 0;
static char g_pfx[64]; // "model.language_model." or "model."

static const st_tensor *hf(const char *fmt, ...) __attribute__((format(printf, 1, 2)));
static const st_tensor *hf(const char *fmt, ...) {
    char nm[256];
    va_list ap;
    va_start(ap, fmt);
    vsnprintf(nm, sizeof nm, fmt, ap);
    va_end(ap);
    return st_need(nm);
}

static out_tensor *mat_rows(const char *name, int cat, int64_t rows, int64_t cols, int nparts, const st_tensor **parts) {
    out_tensor *o = new_out(name, g_types[cat], 2, rows, cols, 0);
    if (g_synth) {
        o->src = SRC_SYNTH;
        return o;
    }
    o->src = SRC_ROWS;
    int64_t tot = 0;
    for (int i = 0; i < nparts; i++) {
        o->parts[i] = parts[i];
        tot += st_numel(parts[i]);
        IK_CHECK(st_cols(parts[i]) == cols || st_numel(parts[i]) % cols == 0, "%s: part cols mismatch", name);
    }
    o->nparts = nparts;
    IK_CHECK(tot == rows * cols, "%s: expected %ld elements, got %ld", name, (long)(rows * cols), (long)tot);
    return o;
}

static void vec_f32(const char *name, int64_t n, const st_tensor *t, float add, int synth_kind) {
    out_tensor *o = new_out(name, IK_F32, 1, n, 0, 0);
    if (g_synth) {
        o->src = SRC_SYNTH;
        o->synth_kind = synth_kind;
        return;
    }
    o->src = SRC_ROWS;
    o->parts[0] = t;
    o->nparts = 1;
    o->add = add;
    IK_CHECK(st_numel(t) == n, "%s: size mismatch", name);
}

static void add_layer(const char *out_pfx, const char *hf_pfx, int is_full, int mtp) {
    const ik_config *c = &g_cfg;
    const int64_t H = c->hidden;
    char nm[160];
#define O(s) (snprintf(nm, sizeof nm, "%s.%s", out_pfx, s), nm)
#define HF(s) (g_synth ? NULL : hf("%s.%s", hf_pfx, s))
    vec_f32(O("attn_norm"), H, HF("input_layernorm.weight"), 1.0f, 1);
    vec_f32(O("post_norm"), H, HF("post_attention_layernorm.weight"), 1.0f, 1);
    int cat_attn = mtp ? C_MTP_ATTN : C_ATTN;
    if (is_full) {
        const int64_t qd = (int64_t)c->n_heads * c->head_dim, kvd = (int64_t)c->n_kv_heads * c->head_dim;
        const st_tensor *p[2];
        p[0] = HF("self_attn.q_proj.weight");
        mat_rows(O("wq"), cat_attn, 2 * qd, H, 1, p);
        p[0] = HF("self_attn.k_proj.weight");
        mat_rows(O("wk"), cat_attn, kvd, H, 1, p);
        p[0] = HF("self_attn.v_proj.weight");
        mat_rows(O("wv"), cat_attn, kvd, H, 1, p);
        p[0] = HF("self_attn.o_proj.weight");
        mat_rows(O("wo"), cat_attn, H, qd, 1, p);
        vec_f32(O("q_norm"), c->head_dim, HF("self_attn.q_norm.weight"), 1.0f, 1);
        vec_f32(O("k_norm"), c->head_dim, HF("self_attn.k_norm.weight"), 1.0f, 1);
    } else {
        const int64_t cd = ik_conv_dim(c), vd = ik_val_dim(c), nv = c->lin_nv;
        const st_tensor *p[2];
        p[0] = HF("linear_attn.in_proj_qkv.weight");
        mat_rows(O("w_qkv"), C_SSM, cd, H, 1, p);
        p[0] = HF("linear_attn.in_proj_z.weight");
        mat_rows(O("w_z"), C_SSM, vd, H, 1, p);
        p[0] = HF("linear_attn.in_proj_b.weight");
        p[1] = HF("linear_attn.in_proj_a.weight");
        mat_rows(O("w_ba"), C_SSM_BA, 2 * nv, H, 2, p);
        p[0] = HF("linear_attn.out_proj.weight");
        mat_rows(O("w_out"), C_SSM, H, vd, 1, p);
        out_tensor *cw = new_out(O("conv_w"), IK_F32, 2, cd, c->conv_k, 0);
        cw->type = IK_F32;
        if (g_synth) {
            cw->src = SRC_SYNTH;
            cw->synth_kind = 4;
        } else {
            cw->src = SRC_ROWS;
            cw->parts[0] = HF("linear_attn.conv1d.weight");
            cw->nparts = 1;
        }
        vec_f32(O("A_log"), nv, HF("linear_attn.A_log"), 0.0f, 2);
        vec_f32(O("dt_bias"), nv, HF("linear_attn.dt_bias"), 0.0f, 3);
        vec_f32(O("ssm_norm"), c->lin_dv, HF("linear_attn.norm.weight"), 0.0f, 1);
    }
    // MoE
    const int64_t E = c->n_experts, I = c->moe_inter, SI = c->shared_inter;
    {
        const st_tensor *p[2] = {HF("mlp.gate.weight"), HF("mlp.shared_expert_gate.weight")};
        mat_rows(O("router"), C_ROUTER, E + 1, H, 2, p);
    }
    {
        const st_tensor *p[2] = {HF("mlp.shared_expert.gate_proj.weight"), HF("mlp.shared_expert.up_proj.weight")};
        mat_rows(O("sh_gate_up"), C_SHARED, 2 * SI, H, 2, p);
        p[0] = HF("mlp.shared_expert.down_proj.weight");
        mat_rows(O("sh_down"), C_SHARED, H, SI, 1, p);
    }
    int cat_gu = mtp ? C_MTP_EXP : C_EXP_GU, cat_dn = mtp ? C_MTP_EXP : C_EXP_DOWN;
    out_tensor *gu = new_out(O("exp_gate_up"), g_types[cat_gu], 3, E, 2 * I, H);
    out_tensor *dn = new_out(O("exp_down"), g_types[cat_dn], 3, E, H, I);
    if (g_synth) {
        gu->src = dn->src = SRC_SYNTH;
    } else {
        char fused[200];
        snprintf(fused, sizeof fused, "%s.mlp.experts.gate_up_proj", hf_pfx);
        if (st_find(fused)) {
            const st_tensor *t = st_need(fused);
            IK_CHECK(t->ndim == 3 && t->shape[0] == E && t->shape[1] == 2 * I && t->shape[2] == H,
                     "%s: unexpected shape (expected [E, 2I, H])", fused);
            gu->src = SRC_ROWS;
            gu->parts[0] = t;
            gu->nparts = 1;
            snprintf(fused, sizeof fused, "%s.mlp.experts.down_proj", hf_pfx);
            t = st_need(fused);
            IK_CHECK(t->ndim == 3 && t->shape[0] == E && t->shape[1] == H && t->shape[2] == I,
                     "%s: unexpected shape (expected [E, H, I])", fused);
            dn->src = SRC_ROWS;
            dn->parts[0] = t;
            dn->nparts = 1;
        } else {
            gu->src = dn->src = SRC_EXPERTS_SPLIT;
            snprintf(gu->exp_fmt[0], 160, "%s.mlp.experts.%%d.gate_proj.weight", hf_pfx);
            snprintf(gu->exp_fmt[1], 160, "%s.mlp.experts.%%d.up_proj.weight", hf_pfx);
            gu->exp_nfmt = 2;
            snprintf(dn->exp_fmt[0], 160, "%s.mlp.experts.%%d.down_proj.weight", hf_pfx);
            dn->exp_nfmt = 1;
            gu->n_exp = dn->n_exp = (int)E;
        }
    }
#undef O
#undef HF
}

static void build(const uint8_t *tok_blob, size_t tok_size) {
    const ik_config *c = &g_cfg;
    const int64_t H = c->hidden, V = c->vocab;
    char p[256];
    {
        const st_tensor *pt[1] = {NULL};
        if (!g_synth) pt[0] = hf("%sembed_tokens.weight", g_pfx);
        mat_rows("embed", C_EMBED, V, H, 1, pt);
    }
    for (int l = 0; l < c->n_layers; l++) {
        char op[32];
        snprintf(op, sizeof op, "blk.%d", l);
        snprintf(p, sizeof p, "%slayers.%d", g_pfx, l);
        add_layer(op, p, c->layer_full[l], 0);
    }
    vec_f32("final_norm", H, g_synth ? NULL : hf("%snorm.weight", g_pfx), 1.0f, 1);
    if (c->n_mtp > 0 && (g_synth || st_find("mtp.fc.weight"))) {
        const st_tensor *pt[1] = {g_synth ? NULL : st_need("mtp.fc.weight")};
        mat_rows("mtp.fc", C_MTP_FC, H, 2 * H, 1, pt);
        vec_f32("mtp.pre_fc_norm_emb", H, g_synth ? NULL : st_need("mtp.pre_fc_norm_embedding.weight"), 1.0f, 1);
        vec_f32("mtp.pre_fc_norm_hidden", H, g_synth ? NULL : st_need("mtp.pre_fc_norm_hidden.weight"), 1.0f, 1);
        vec_f32("mtp.norm", H, g_synth ? NULL : st_need("mtp.norm.weight"), 1.0f, 1);
        add_layer("mtp.blk", "mtp.layers.0", 1, 1);
    } else {
        g_cfg.n_mtp = 0;
    }
    {
        const st_tensor *pt[1] = {NULL};
        if (!g_synth) {
            pt[0] = st_find("lm_head.weight");
            if (!pt[0]) pt[0] = hf("%sembed_tokens.weight", g_pfx); // tied embeddings
        }
        mat_rows("lm_head", C_LMHEAD, V, H, 1, pt);
    }
    if (tok_blob) {
        out_tensor *o = new_out("tokenizer", IK_F32, 1, (int64_t)tok_size, 0, 0);
        o->src = SRC_RAW;
        o->raw = tok_blob;
        o->raw_size = tok_size;
    }
}

// ---------------------------------------------------------------------------
// Config
// ---------------------------------------------------------------------------
static void default_config(void) {
    // Qwen3.5-35B-A3B
    ik_config *c = &g_cfg;
    memset(c, 0, sizeof(*c));
    c->n_layers = 40;
    c->hidden = 2048;
    c->vocab = 248320;
    c->n_heads = 16;
    c->n_kv_heads = 2;
    c->head_dim = 256;
    c->rope_dim = 64;
    c->rope_theta = 10000000.0f;
    c->rms_eps = 1e-6f;
    c->lin_nk = 16;
    c->lin_nv = 32;
    c->lin_dk = 128;
    c->lin_dv = 128;
    c->conv_k = 4;
    c->n_experts = 256;
    c->n_experts_used = 8;
    c->moe_inter = 512;
    c->shared_inter = 512;
    c->n_mtp = 1;
    c->norm_topk = 1;
    for (int l = 0; l < c->n_layers; l++) c->layer_full[l] = (l % 4) == 3;
}

static void load_config(const char *path) {
    size_t n;
    char *s = j_read_file(path, &n);
    IK_CHECK(s, "cannot read %s", path);
    jnode *root = j_parse(s, n);
    jnode *tc = j_get(root, "text_config");
    if (!tc) tc = root;
    ik_config *c = &g_cfg;
    default_config();
#define GETI(field, key) c->field = (int)j_num(j_get(tc, key), c->field)
    GETI(n_layers, "num_hidden_layers");
    GETI(hidden, "hidden_size");
    GETI(vocab, "vocab_size");
    GETI(n_heads, "num_attention_heads");
    GETI(n_kv_heads, "num_key_value_heads");
    GETI(head_dim, "head_dim");
    GETI(lin_nk, "linear_num_key_heads");
    GETI(lin_nv, "linear_num_value_heads");
    GETI(lin_dk, "linear_key_head_dim");
    GETI(lin_dv, "linear_value_head_dim");
    GETI(conv_k, "linear_conv_kernel_dim");
    GETI(n_experts, "num_experts");
    GETI(n_experts_used, "num_experts_per_tok");
    GETI(moe_inter, "moe_intermediate_size");
    GETI(shared_inter, "shared_expert_intermediate_size");
    GETI(n_mtp, "mtp_num_hidden_layers");
#undef GETI
    c->rms_eps = (float)j_num(j_get(tc, "rms_norm_eps"), c->rms_eps);
    jnode *nt = j_get(tc, "norm_topk_prob");
    if (nt) c->norm_topk = (int)j_num(nt, 1);
    jnode *rp = j_get(tc, "rope_parameters");
    if (!rp) rp = j_get(tc, "rope_scaling");
    double theta = j_num(j_get(tc, "rope_theta"), 0);
    double prf = j_num(j_get(tc, "partial_rotary_factor"), 0);
    if (rp) {
        if (theta == 0) theta = j_num(j_get(rp, "rope_theta"), 0);
        if (prf == 0) prf = j_num(j_get(rp, "partial_rotary_factor"), 0);
    }
    if (theta > 0) c->rope_theta = (float)theta;
    if (prf <= 0) prf = 0.25;
    c->rope_dim = (int)(c->head_dim * prf);
    jnode *lt = j_get(tc, "layer_types");
    IK_CHECK(c->n_layers <= IK_MAX_LAYERS, "too many layers");
    if (lt) {
        IK_CHECK(j_len(lt) >= c->n_layers, "layer_types too short");
        for (int l = 0; l < c->n_layers; l++) c->layer_full[l] = !strcmp(j_at(lt, l)->str, "full_attention");
    } else {
        int interval = (int)j_num(j_get(tc, "full_attention_interval"), 4);
        for (int l = 0; l < c->n_layers; l++) c->layer_full[l] = ((l + 1) % interval) == 0;
    }
    free(s);
}

static void scan_dir(const char *dir) {
    DIR *d = opendir(dir);
    IK_CHECK(d, "cannot open directory %s", dir);
    struct dirent *e;
    char **names = NULL;
    int n = 0;
    while ((e = readdir(d))) {
        size_t L = strlen(e->d_name);
        if (L > 12 && !strcmp(e->d_name + L - 12, ".safetensors")) {
            names = realloc(names, sizeof(char *) * (n + 1));
            names[n++] = strdup(e->d_name);
        }
    }
    closedir(d);
    IK_CHECK(n > 0, "no .safetensors files in %s", dir);
    for (int i = 0; i < n; i++) {
        char path[4096];
        snprintf(path, sizeof path, "%s/%s", dir, names[i]);
        add_shard(path);
        free(names[i]);
    }
    free(names);
    fprintf(stderr, "indexed %d tensors from %d shards\n", g_nst, n);
}

int main(int argc, char **argv) {
    const char *in_dir = NULL, *out = NULL, *tok_path = NULL, *cfg_path = NULL;
    int n_exp_override = 0, n_layers_override = 0, no_mtp = 0;
    preset("default");
    g_threads = (int)sysconf(_SC_NPROCESSORS_ONLN);
    int pos = 0;
    for (int i = 1; i < argc; i++) {
        const char *a = argv[i];
        if (!strcmp(a, "--synthetic")) g_synth = 1;
        else if (!strcmp(a, "--tokenizer") && i + 1 < argc) tok_path = argv[++i];
        else if (!strcmp(a, "--config") && i + 1 < argc) cfg_path = argv[++i];
        else if (!strcmp(a, "--preset") && i + 1 < argc) preset(argv[++i]);
        else if (!strcmp(a, "--experts") && i + 1 < argc) n_exp_override = atoi(argv[++i]);
        else if (!strcmp(a, "--layers") && i + 1 < argc) n_layers_override = atoi(argv[++i]);
        else if (!strcmp(a, "--threads") && i + 1 < argc) g_threads = atoi(argv[++i]);
        else if (!strcmp(a, "--roundtrip")) g_roundtrip = 1;
        else if (!strcmp(a, "--dry-run")) g_dry = 1;
        else if (!strcmp(a, "--no-mtp")) no_mtp = 1;
        else if (!strncmp(a, "--type-", 7) && i + 1 < argc) {
            int found = 0;
            for (int k = 0; k < C_COUNT; k++)
                if (!strcmp(a + 7, CAT_NAMES[k])) {
                    int t = ik_type_from_name(argv[++i]);
                    IK_CHECK(t >= 0, "unknown type %s", argv[i]);
                    g_types[k] = t;
                    found = 1;
                }
            IK_CHECK(found, "unknown category %s", a + 7);
        } else if (a[0] == '-') {
            IK_DIE("unknown option %s", a);
        } else if (pos == 0 && !g_synth) {
            in_dir = a;
            pos++;
        } else {
            out = a;
        }
    }
    if (!out || (!g_synth && !in_dir)) {
        fprintf(stderr,
                "usage: ik-convert MODEL_DIR out.ikm [--tokenizer t.tok] [--preset default|fast|quality|q8|f32]\n"
                "                  [--type-CAT TYPE]  (CAT: embed lm_head attn ssm ssm_ba router shared exp_gu\n"
                "                   exp_down mtp_fc mtp_attn mtp_exp; TYPE: f32 f16 q8 q4 q3 q2)\n"
                "                  [--no-mtp] [--dry-run] [--threads N]\n"
                "       ik-convert --synthetic out.ikm [--config config.json] [--experts N] [--layers N]\n");
        return 1;
    }
    if (g_synth) {
        if (cfg_path) load_config(cfg_path);
        else default_config();
    } else {
        char path[4096];
        snprintf(path, sizeof path, "%s/config.json", in_dir);
        load_config(cfg_path ? cfg_path : path);
        scan_dir(in_dir);
        if (st_find("model.language_model.embed_tokens.weight")) strcpy(g_pfx, "model.language_model.");
        else strcpy(g_pfx, "model.");
    }
    if (n_exp_override > 0) g_cfg.n_experts = n_exp_override;
    if (n_layers_override > 0) g_cfg.n_layers = n_layers_override;
    if (no_mtp) g_cfg.n_mtp = 0;

    uint8_t *tok = NULL;
    size_t tok_size = 0;
    if (tok_path) {
        FILE *f = fopen(tok_path, "rb");
        IK_CHECK(f, "cannot open %s", tok_path);
        fseek(f, 0, SEEK_END);
        tok_size = ftell(f);
        fseek(f, 0, SEEK_SET);
        tok = malloc(tok_size);
        IK_CHECK(fread(tok, 1, tok_size, f) == tok_size, "read tokenizer");
        fclose(f);
    }
    build(tok, tok_size);

    // layout
    uint64_t off = sizeof(ikm_header) + sizeof(ikm_tensor) * g_nout;
    off = (off + 4095) & ~4095ull;
    size_t total_w = 0;
    for (int i = 0; i < g_nout; i++) {
        out_tensor *o = &g_out[i];
        o->nbytes = o->src == SRC_RAW ? o->raw_size : ik_row_size(o->type, out_cols(o)) * out_rows(o);
        o->offset = off;
        off += o->nbytes;
        off = (off + 4095) & ~4095ull;
        total_w += o->nbytes;
    }
    fprintf(stderr, "%s %s: %d tensors, %.2f GiB (%.2f GB)\n", g_dry ? "would write" : "writing", out, g_nout,
            off / 1073741824.0, off / 1e9);
    if (g_dry) return 0;
    FILE *f = fopen(out, "wb");
    IK_CHECK(f, "cannot create %s", out);
    ikm_header hdr = {0};
    hdr.magic = IKM_MAGIC;
    hdr.version = IKM_VERSION;
    hdr.cfg = g_cfg;
    hdr.n_tensors = g_nout;
    fwrite(&hdr, sizeof hdr, 1, f);
    for (int i = 0; i < g_nout; i++) {
        ikm_tensor t = {0};
        snprintf(t.name, sizeof t.name, "%s", g_out[i].name);
        t.type = g_out[i].type;
        t.ndim = g_out[i].ndim;
        for (int k = 0; k < 4; k++) t.dims[k] = g_out[i].dims[k];
        t.offset = g_out[i].offset;
        t.nbytes = g_out[i].nbytes;
        fwrite(&t, sizeof t, 1, f);
    }
    double t0 = ik_time();
    for (int i = 0; i < g_nout; i++) {
        out_tensor *o = &g_out[i];
        long cur = ftell(f);
        static const uint8_t zeros[4096];
        IK_CHECK((uint64_t)cur <= o->offset, "layout error");
        fwrite(zeros, 1, o->offset - cur, f);
        write_tensor(f, o);
        if (o->nbytes > (8u << 20) || i == g_nout - 1)
            fprintf(stderr, "%s  [%3d/%3d] %-28s %-5s %8.1f MiB  (%.0fs)%s", isatty(2) ? "\r" : "", i + 1, g_nout,
                    o->name, ik_type_name(o->type), o->nbytes / 1048576.0, ik_time() - t0, isatty(2) ? "" : "\n");
    }
    long cur = ftell(f);
    static const uint8_t zeros[4096];
    if ((uint64_t)cur < off) fwrite(zeros, 1, off - cur, f);
    fclose(f);
    fprintf(stderr, "\ndone: %.2f GiB of tensor data\n", total_w / 1073741824.0);
    return 0;
}

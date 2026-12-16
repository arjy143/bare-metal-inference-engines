#define _GNU_SOURCE
#include "model.h"
#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

// ============================================================================
// Loading
// ============================================================================

static const ikm_tensor *find_tensor(const ik_model *m, const char *name) {
    for (int i = 0; i < m->n_tensors; i++)
        if (strcmp(m->tensors[i].name, name) == 0) return &m->tensors[i];
    return NULL;
}

static const void *tensor_data(const ik_model *m, const ikm_tensor *t) { return (const uint8_t *)m->map + t->offset; }

static const float *get_f32(const ik_model *m, const char *name, int64_t expect, int required) {
    const ikm_tensor *t = find_tensor(m, name);
    if (!t) {
        if (required) IK_DIE("missing tensor %s", name);
        return NULL;
    }
    IK_CHECK(t->type == IK_F32, "tensor %s must be f32", name);
    int64_t n = 1;
    for (int i = 0; i < t->ndim; i++) n *= t->dims[i];
    IK_CHECK(expect < 0 || n == expect, "tensor %s has %ld elements, expected %ld", name, (long)n, (long)expect);
    return tensor_data(m, t);
}

static ik_mat get_mat(const ik_model *m, const char *name, int64_t rows, int64_t cols, int64_t n_mat, int required) {
    ik_mat r = {0};
    const ikm_tensor *t = find_tensor(m, name);
    if (!t) {
        if (required) IK_DIE("missing tensor %s", name);
        return r;
    }
    int64_t trows = t->ndim >= 2 ? t->dims[t->ndim - 2] : 1;
    int64_t tcols = t->dims[t->ndim - 1];
    int64_t tn = t->ndim == 3 ? t->dims[0] : 1;
    IK_CHECK(trows == rows && tcols == cols && tn == n_mat, "tensor %s shape mismatch: got [%ld,%ld,%ld] want [%ld,%ld,%ld]",
             name, (long)tn, (long)trows, (long)tcols, (long)n_mat, (long)rows, (long)cols);
    r.type = t->type;
    r.rows = rows;
    r.cols = cols;
    r.row_bytes = ik_row_size(t->type, cols);
    r.data = tensor_data(m, t);
    r.n_mat = n_mat;
    r.mat_bytes = r.row_bytes * rows;
    IK_CHECK(r.mat_bytes * n_mat == t->nbytes, "tensor %s size mismatch", name);
    return r;
}

static void load_layer(ik_model *m, ik_layer *L, const char *pfx, int is_full) {
    const ik_config *c = &m->cfg;
    char nm[160];
#define N(s) (snprintf(nm, sizeof nm, "%s.%s", pfx, s), nm)
    const int H = c->hidden;
    L->is_full = is_full;
    L->attn_norm = get_f32(m, N("attn_norm"), H, 1);
    L->post_norm = get_f32(m, N("post_norm"), H, 1);
    if (is_full) {
        L->wq = get_mat(m, N("wq"), (int64_t)c->n_heads * c->head_dim * 2, H, 1, 1);
        L->wk = get_mat(m, N("wk"), (int64_t)c->n_kv_heads * c->head_dim, H, 1, 1);
        L->wv = get_mat(m, N("wv"), (int64_t)c->n_kv_heads * c->head_dim, H, 1, 1);
        L->wo = get_mat(m, N("wo"), H, (int64_t)c->n_heads * c->head_dim, 1, 1);
        L->q_norm = get_f32(m, N("q_norm"), c->head_dim, 1);
        L->k_norm = get_f32(m, N("k_norm"), c->head_dim, 1);
    } else {
        L->w_qkv = get_mat(m, N("w_qkv"), ik_conv_dim(c), H, 1, 1);
        L->w_z = get_mat(m, N("w_z"), ik_val_dim(c), H, 1, 1);
        L->w_ba = get_mat(m, N("w_ba"), 2 * c->lin_nv, H, 1, 1);
        L->w_out = get_mat(m, N("w_out"), H, ik_val_dim(c), 1, 1);
        L->conv_w = get_f32(m, N("conv_w"), (int64_t)ik_conv_dim(c) * c->conv_k, 1);
        {
            const int cd = ik_conv_dim(c), K = c->conv_k;
            float *wT = ik_malloc(sizeof(float) * cd * K);
            for (int ch = 0; ch < cd; ch++)
                for (int k = 0; k < K; k++) wT[(size_t)k * cd + ch] = L->conv_w[(size_t)ch * K + k];
            L->conv_wT = wT;
        }
        L->A_log = get_f32(m, N("A_log"), c->lin_nv, 1);
        L->dt_bias = get_f32(m, N("dt_bias"), c->lin_nv, 1);
        L->ssm_norm = get_f32(m, N("ssm_norm"), c->lin_dv, 1);
    }
    L->router = get_mat(m, N("router"), c->n_experts + 1, H, 1, 1);
    L->exp_gate_up = get_mat(m, N("exp_gate_up"), 2 * c->moe_inter, H, c->n_experts, 1);
    L->exp_down = get_mat(m, N("exp_down"), H, c->moe_inter, c->n_experts, 1);
    L->sh_gate_up = get_mat(m, N("sh_gate_up"), 2 * c->shared_inter, H, 1, 1);
    L->sh_down = get_mat(m, N("sh_down"), H, c->shared_inter, 1, 1);
#undef N
}

int ik_model_load(ik_model *m, const char *path, int lock_memory) {
    memset(m, 0, sizeof(*m));
    int fd = open(path, O_RDONLY);
    if (fd < 0) {
        perror(path);
        return -1;
    }
    struct stat sb;
    fstat(fd, &sb);
    m->map_size = sb.st_size;
    // MAP_POPULATE reads the whole file and builds the page tables up front, so
    // generation runs at full speed from the first token instead of faulting
    // weights in from disk
    double t_load = ik_time();
    m->map = mmap(NULL, m->map_size, PROT_READ, MAP_SHARED | MAP_POPULATE, fd, 0);
    if (m->map == MAP_FAILED) {
        perror("mmap");
        close(fd);
        return -1;
    }
    m->fd = fd;
    const ikm_header *h = m->map;
    IK_CHECK(h->magic == IKM_MAGIC, "%s: not an IKM model file", path);
    IK_CHECK(h->version == IKM_VERSION, "%s: unsupported version %u", path, h->version);
    m->cfg = h->cfg;
    m->n_tensors = h->n_tensors;
    m->tensors = (const ikm_tensor *)(h + 1);
    const ik_config *c = &m->cfg;
    IK_CHECK(c->n_layers > 0 && c->n_layers <= IK_MAX_LAYERS, "bad layer count");
    IK_CHECK(c->hidden > 0 && c->vocab > 0 && c->n_heads > 0 && c->n_kv_heads > 0 && c->head_dim > 0 &&
                 c->lin_nk > 0 && c->lin_nv > 0 && c->lin_dk > 0 && c->lin_dv > 0 && c->conv_k > 0 &&
                 c->n_experts > 0 && c->n_experts_used > 0 && c->moe_inter > 0 && c->shared_inter > 0,
             "%s: corrupt config", path);
    IK_CHECK(c->lin_dk <= 128 && c->lin_dv <= 128 && c->lin_dv % 8 == 0 && c->head_dim <= 512 && c->head_dim % 8 == 0 &&
                 c->n_heads % c->n_kv_heads == 0 && c->n_heads / c->n_kv_heads <= 8 && c->lin_nv % c->lin_nk == 0 &&
                 c->rope_dim <= c->head_dim && c->n_experts <= 1024 && c->n_experts_used <= 16,
             "%s: model dimensions not supported by this engine", path);

    // Weights are streamed every token: ask the kernel to keep them resident.
    if (lock_memory && mlock(m->map, m->map_size) != 0) perror("mlock (continuing without)");
    if (ik_time() - t_load > 2.0) fprintf(stderr, "model mapped in %.1fs\n", ik_time() - t_load);

    m->embed = get_mat(m, "embed", c->vocab, c->hidden, 1, 1);
    m->lm_head = get_mat(m, "lm_head", c->vocab, c->hidden, 1, 1);
    m->final_norm = get_f32(m, "final_norm", c->hidden, 1);
    for (int l = 0; l < c->n_layers; l++) {
        char pfx[32];
        snprintf(pfx, sizeof pfx, "blk.%d", l);
        load_layer(m, &m->layers[l], pfx, c->layer_full[l]);
    }
    m->has_mtp = 0;
    if (c->n_mtp > 0 && find_tensor(m, "mtp.fc")) {
        m->has_mtp = 1;
        m->mtp.fc = get_mat(m, "mtp.fc", c->hidden, 2 * c->hidden, 1, 1);
        m->mtp.pre_fc_norm_emb = get_f32(m, "mtp.pre_fc_norm_emb", c->hidden, 1);
        m->mtp.pre_fc_norm_hidden = get_f32(m, "mtp.pre_fc_norm_hidden", c->hidden, 1);
        m->mtp.norm = get_f32(m, "mtp.norm", c->hidden, 1);
        load_layer(m, &m->mtp.layer, "mtp.blk", 1);
    }
    const ikm_tensor *tk = find_tensor(m, "tokenizer");
    if (tk) {
        m->tok_blob = tensor_data(m, tk);
        m->tok_blob_size = tk->nbytes;
    }
    m->weight_bytes = 0;
    for (int i = 0; i < m->n_tensors; i++) m->weight_bytes += m->tensors[i].nbytes;
    return 0;
}

void ik_model_free(ik_model *m) {
    if (m->map) munmap(m->map, m->map_size);
    if (m->fd > 0) close(m->fd);
    memset(m, 0, sizeof(*m));
}

static size_t mat_bytes_total(const ik_mat *mt) { return mt->mat_bytes * (mt->n_mat ? mt->n_mat : 1); }

void ik_model_print(const ik_model *m) {
    const ik_config *c = &m->cfg;
    int nfull = 0;
    for (int l = 0; l < c->n_layers; l++) nfull += c->layer_full[l];
    fprintf(stderr, "model: %d layers (%d full-attn, %d delta-net), hidden %d, vocab %d\n", c->n_layers, nfull,
            c->n_layers - nfull, c->hidden, c->vocab);
    fprintf(stderr, "  attn: %d heads / %d kv, head_dim %d, rope_dim %d, theta %.0f\n", c->n_heads, c->n_kv_heads,
            c->head_dim, c->rope_dim, c->rope_theta);
    fprintf(stderr, "  delta-net: %d k-heads, %d v-heads, dk %d, dv %d, conv %d\n", c->lin_nk, c->lin_nv, c->lin_dk,
            c->lin_dv, c->conv_k);
    fprintf(stderr, "  moe: %d experts, top-%d, inter %d, shared inter %d; mtp: %s\n", c->n_experts,
            c->n_experts_used, c->moe_inter, c->shared_inter, m->has_mtp ? "yes" : "no");
    // active bytes per token
    size_t active = mat_bytes_total(&m->lm_head) + m->embed.row_bytes;
    for (int l = 0; l < c->n_layers; l++) {
        const ik_layer *L = &m->layers[l];
        if (L->is_full)
            active += mat_bytes_total(&L->wq) + mat_bytes_total(&L->wk) + mat_bytes_total(&L->wv) + mat_bytes_total(&L->wo);
        else
            active += mat_bytes_total(&L->w_qkv) + mat_bytes_total(&L->w_z) + mat_bytes_total(&L->w_ba) +
                      mat_bytes_total(&L->w_out);
        active += mat_bytes_total(&L->router) + mat_bytes_total(&L->sh_gate_up) + mat_bytes_total(&L->sh_down);
        active += (L->exp_gate_up.mat_bytes + L->exp_down.mat_bytes) * c->n_experts_used;
    }
    fprintf(stderr, "  file %.2f GiB, weights %.2f GiB, active weights/token %.1f MiB\n", m->map_size / 1073741824.0,
            m->weight_bytes / 1073741824.0, active / 1048576.0);
    fprintf(stderr, "  types: embed %s, lm_head %s, L0 mixer %s, experts %s/%s, shared %s, router %s\n",
            ik_type_name(m->embed.type), ik_type_name(m->lm_head.type),
            ik_type_name(m->layers[0].is_full ? m->layers[0].wq.type : m->layers[0].w_qkv.type),
            ik_type_name(m->layers[0].exp_gate_up.type), ik_type_name(m->layers[0].exp_down.type),
            ik_type_name(m->layers[0].sh_gate_up.type), ik_type_name(m->layers[0].router.type));
}

// ============================================================================
// Scratch / state
// ============================================================================

#define ATT_MAXCH 8
#define ATT_MINCH 256

struct ik_scratch {
    int B;
    float *x, *xn, *mix_out, *moe_out; // [B][H]
    blk_q8k *xq;                        // [B][H/QK]
    float *qkv, *z, *ba;                // [B][conv_dim], [B][vdim], [B][2nv]
    float *qf, *kf, *vf;                // [B][nh*hd*2], [B][nkv*hd] x2
    float *o;                           // [B][omax]
    blk_q8k *oq;
    float *rlog;                        // [B][E+1]
    int *sel;                           // [B][topk]
    float *selw;                        // [B][topk]
    float *shw;                         // [B]
    float *h;                           // [B*(topk+1)][imax]
    float *hu;                          // up projections, same layout as h
    float *hd;                          // [pairs][H] per-(expert, token) down outputs
    blk_q8k *hq;
    float *logits;                      // [IK_MAX_VERIFY][V]
    float *dlogits;                     // [V] draft logits
    float *qn;                          // [B][nh*hd] normed+rope'd queries
    float *att_part;                    // partial attention results
    float *dn_local;                    // [nthreads][dk*dv]
    float *mtp_in;                      // [B][2H]
    blk_q8k *mtp_inq;
    float *emb;                         // [B][H]
    int omax, imax;
};

static void *big_alloc(size_t n) {
    // anonymous mapping: zero pages, only touched pages become resident
    void *p = mmap(NULL, n, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
    IK_CHECK(p != MAP_FAILED, "mmap of %zu bytes failed", n);
    return p;
}
static void big_free(void *p, size_t n) {
    if (p) munmap(p, n);
}

// Attention runs in fixed chunks of ATT_MINCH positions (so a token's result
// does not depend on the batch it is computed in); one partial per chunk.
static size_t att_part_floats(const ik_config *c, int max_ctx) {
    int g = c->n_heads / c->n_kv_heads;
    size_t nch = (size_t)(max_ctx + ATT_MINCH - 1) / ATT_MINCH;
    return (size_t)IK_MAX_BATCH * c->n_kv_heads * nch * g * (c->head_dim + 2);
}

static size_t q8k_blocks(int64_t n) { return (size_t)((n + QK - 1) / QK); }

ik_state *ik_state_create(const ik_model *m, ik_pool *pool, int max_ctx) {
    const ik_config *c = &m->cfg;
    ik_state *st = ik_calloc(sizeof(ik_state));
    st->model = m;
    st->pool = pool;
    st->max_ctx = max_ctx;
    const int H = c->hidden, B = IK_MAX_BATCH;
    const int nv = c->lin_nv, dk = c->lin_dk, dv = c->lin_dv;
    const int cd = ik_conv_dim(c), vd = ik_val_dim(c);
    const size_t kvrow = (size_t)c->n_kv_heads * c->head_dim;
    for (int l = 0; l < c->n_layers; l++) {
        if (c->layer_full[l]) {
            st->kc[l] = big_alloc((size_t)max_ctx * kvrow * 2);
            st->vc[l] = big_alloc((size_t)max_ctx * kvrow * 2);
        } else {
            st->ssm[l] = ik_calloc((size_t)nv * dk * dv * 4);
            st->ssm_alt[l] = ik_calloc((size_t)nv * dk * dv * 4);
            st->conv[l] = ik_calloc((size_t)(c->conv_k - 1) * cd * 4);
            st->replay[l] = ik_calloc((size_t)IK_MAX_VERIFY * nv * (2 * dk + dv + 2) * 4);
            st->conv_in[l] = ik_calloc((size_t)IK_MAX_VERIFY * cd * 4);
        }
    }
    if (m->has_mtp) {
        st->mtp_kc = big_alloc((size_t)max_ctx * kvrow * 2);
        st->mtp_vc = big_alloc((size_t)max_ctx * kvrow * 2);
    }
    ik_scratch *s = ik_calloc(sizeof(ik_scratch));
    st->s = s;
    s->B = B;
    int omax = IK_MAX(vd, c->n_heads * c->head_dim);
    omax = IK_MAX(omax, 2 * H);
    s->omax = omax;
    s->imax = IK_MAX(c->moe_inter, c->shared_inter);
    int topk = c->n_experts_used;
    s->x = ik_malloc((size_t)B * H * 4);
    s->xn = ik_malloc((size_t)B * H * 4);
    s->mix_out = ik_malloc((size_t)B * H * 4);
    s->moe_out = ik_malloc((size_t)B * H * 4);
    s->emb = ik_malloc((size_t)B * H * 4);
    s->xq = ik_malloc((size_t)B * q8k_blocks(2 * H) * sizeof(blk_q8k));
    s->qkv = ik_malloc((size_t)B * cd * 4);
    s->z = ik_malloc((size_t)B * vd * 4);
    s->ba = ik_malloc((size_t)B * 2 * nv * 4);
    s->qf = ik_malloc((size_t)B * c->n_heads * c->head_dim * 2 * 4);
    s->kf = ik_malloc((size_t)B * kvrow * 4);
    s->vf = ik_malloc((size_t)B * kvrow * 4);
    s->o = ik_malloc((size_t)B * omax * 4);
    s->oq = ik_malloc((size_t)B * q8k_blocks(omax) * sizeof(blk_q8k));
    s->rlog = ik_malloc((size_t)B * (c->n_experts + 1) * 4);
    s->sel = ik_malloc((size_t)B * topk * sizeof(int));
    s->selw = ik_malloc((size_t)B * topk * 4);
    s->shw = ik_malloc((size_t)B * 4);
    s->h = ik_malloc((size_t)B * (topk + 1) * s->imax * 4);
    s->hq = ik_malloc((size_t)B * (topk + 1) * q8k_blocks(s->imax) * sizeof(blk_q8k));
    s->hu = ik_malloc((size_t)B * (topk + 1) * s->imax * 4);
    s->hd = ik_malloc((size_t)B * (topk + 1) * H * 4);
    s->logits = ik_malloc((size_t)IK_MAX_VERIFY * c->vocab * 4);
    s->dlogits = ik_malloc((size_t)c->vocab * 4);
    s->qn = ik_malloc((size_t)B * c->n_heads * c->head_dim * 4);
    s->att_part = big_alloc(att_part_floats(c, max_ctx) * 4);
    s->dn_local = ik_malloc((size_t)ik_pool_size(pool) * dk * dv * 4);
    s->mtp_in = ik_malloc((size_t)B * 2 * H * 4);
    s->mtp_inq = ik_malloc((size_t)B * q8k_blocks(2 * H) * sizeof(blk_q8k));
    ik_state_reset(st);
    return st;
}

void ik_state_reset(ik_state *st) {
    const ik_config *c = &st->model->cfg;
    const int nv = c->lin_nv, dk = c->lin_dk, dv = c->lin_dv;
    for (int l = 0; l < c->n_layers; l++) {
        if (!c->layer_full[l]) {
            memset(st->ssm[l], 0, (size_t)nv * dk * dv * 4);
            memset(st->conv[l], 0, (size_t)(c->conv_k - 1) * ik_conv_dim(c) * 4);
        }
    }
    st->pos = 0;
    st->verify_n = 0;
}

void ik_state_free(ik_state *st) {
    if (!st) return;
    const ik_config *c = &st->model->cfg;
    const size_t kvbytes = (size_t)st->max_ctx * c->n_kv_heads * c->head_dim * 2;
    for (int l = 0; l < c->n_layers; l++) {
        big_free(st->kc[l], kvbytes);
        big_free(st->vc[l], kvbytes);
        free(st->ssm[l]);
        free(st->ssm_alt[l]);
        free(st->conv[l]);
        free(st->replay[l]);
        free(st->conv_in[l]);
    }
    big_free(st->mtp_kc, kvbytes);
    big_free(st->mtp_vc, kvbytes);
    ik_scratch *s = st->s;
    free(s->x); free(s->xn); free(s->mix_out); free(s->moe_out); free(s->emb); free(s->xq);
    free(s->qkv); free(s->z); free(s->ba); free(s->qf); free(s->kf); free(s->vf);
    free(s->o); free(s->oq); free(s->rlog); free(s->sel); free(s->selw); free(s->shw);
    free(s->h); free(s->hu); free(s->hd); free(s->hq); free(s->logits); free(s->dlogits); free(s->qn);
    big_free(s->att_part, att_part_floats(c, st->max_ctx) * 4);
    free(s->dn_local); free(s->mtp_in); free(s->mtp_inq);
    free(s);
    free(st);
}

const char *ik_prof_names[PF_COUNT] = {"norm+quant", "in-proj", "deltanet", "attention", "out-proj",
                                       "router", "routing", "exp gate/up", "exp quant", "exp down", "lm_head"};
#define PROF_START() double _pt = ik_time()
#define PROF(id) do { double _n = ik_time(); st->prof[id] += _n - _pt; _pt = _n; } while (0)

// ============================================================================
// Basic ops
// ============================================================================

static void rmsnorm(float *y, const float *x, const float *w, int n, float eps) {
    __m256 acc = _mm256_setzero_ps();
    int i = 0;
    for (; i + 8 <= n; i += 8) {
        __m256 v = _mm256_loadu_ps(x + i);
        acc = _mm256_fmadd_ps(v, v, acc);
    }
    float ss = ik_hsum_ps(acc);
    for (; i < n; i++) ss += x[i] * x[i];
    float r = 1.0f / sqrtf(ss / n + eps);
    __m256 vr = _mm256_set1_ps(r);
    for (i = 0; i + 8 <= n; i += 8)
        _mm256_storeu_ps(y + i, _mm256_mul_ps(_mm256_mul_ps(_mm256_loadu_ps(x + i), vr), _mm256_loadu_ps(w + i)));
    for (; i < n; i++) y[i] = x[i] * r * w[i];
}

static void vec_add(float *y, const float *x, int n) {
    int i = 0;
    for (; i + 8 <= n; i += 8) _mm256_storeu_ps(y + i, _mm256_add_ps(_mm256_loadu_ps(y + i), _mm256_loadu_ps(x + i)));
    for (; i < n; i++) y[i] += x[i];
}

// Activations for a batch of columns: float and q8k views.
typedef struct {
    int n;
    int dim;
    const float *f;      // [n][dim]
    const blk_q8k *q;    // [n][dim/QK]  (NULL if dim % QK)
} ik_act;

static ik_act make_act(const float *f, blk_q8k *qbuf, int n, int dim) {
    ik_act a = {n, dim, f, NULL};
    if (dim % QK == 0 && qbuf) {
        for (int t = 0; t < n; t++) ik_quantize_q8k(f + (size_t)t * dim, qbuf + (size_t)t * (dim / QK), dim);
        a.q = qbuf;
    }
    return a;
}

static inline const void *act_col(const ik_act *a, int type, int t) {
    if (ik_type_is_quant(type)) return a->q + (size_t)t * (a->dim / QK);
    return a->f + (size_t)t * a->dim;
}

// ============================================================================
// Generic multi-matrix mat-vec / mat-mat task
// ============================================================================

#define MM_MAX_ITEMS 8

typedef struct {
    const ik_mat *m;
    int64_t row0, nrows;   // row range of m to compute
    const ik_act *act;
    float *out;            // out[t*ostride + (r - row0)]
    int64_t ostride;
    int64_t rows_per_unit, units, unit_base;
} mm_item;

typedef struct {
    mm_item it[MM_MAX_ITEMS];
    int n;
    int64_t total;
    ik_counter ctr;
} mm_task;

static int64_t rows_per_unit_for(const ik_mat *m, int ncols) {
    // aim for ~24 KiB of weights per unit (more for larger batches)
    int64_t target = 24 * 1024;
    int64_t r = target / (int64_t)m->row_bytes;
    if (ncols > 4) r = IK_MAX(r / 2, 4);
    if (r < 4) r = 4;
    if (r > 256) r = 256;
    return r;
}

static void mm_add(mm_task *t, const ik_mat *m, int64_t row0, int64_t nrows, const ik_act *act, float *out,
                   int64_t ostride) {
    IK_CHECK(t->n < MM_MAX_ITEMS, "too many mm items");
    IK_CHECK(m->cols == act->dim, "mm: dim mismatch %ld vs %d", (long)m->cols, act->dim);
    IK_CHECK(!ik_type_is_quant(m->type) || act->q, "mm: quantised matrix needs q8k activations");
    mm_item *it = &t->it[t->n++];
    it->m = m;
    it->row0 = row0;
    it->nrows = nrows;
    it->act = act;
    it->out = out;
    it->ostride = ostride;
    it->rows_per_unit = rows_per_unit_for(m, act->n);
    it->units = (nrows + it->rows_per_unit - 1) / it->rows_per_unit;
    it->unit_base = t->total;
    t->total += it->units;
}

static void mm_worker(void *ctx, int ith, int nth) {
    (void)ith;
    (void)nth;
    mm_task *t = ctx;
    float tmp[256 * IK_MAX_BATCH];
    for (;;) {
        int64_t u = atomic_fetch_add_explicit(&t->ctr.next, 1, memory_order_relaxed);
        if (u >= t->total) break;
        int k = 0;
        while (k + 1 < t->n && u >= t->it[k + 1].unit_base) k++;
        const mm_item *it = &t->it[k];
        const ik_mat *m = it->m;
        const ik_gemm_fn gemm = ik_get_gemm(m->type);
        int64_t lu = u - it->unit_base;
        int64_t r0 = it->row0 + lu * it->rows_per_unit;
        int64_t r1 = IK_MIN(r0 + it->rows_per_unit, it->row0 + it->nrows);
        const ik_act *a = it->act;
        const void *ycols[IK_MAX_BATCH];
        for (int c = 0; c < a->n; c++) ycols[c] = act_col(a, m->type, c);
        for (int64_t rb = r0; rb < r1; rb += 256) {
            int nr = (int)IK_MIN(256, r1 - rb);
            if (a->n == 1) {
                gemm((int)m->cols, ik_mat_row(m, rb), m->row_bytes, nr, ycols, 1, it->out + (rb - it->row0), 1);
                continue;
            }
            gemm((int)m->cols, ik_mat_row(m, rb), m->row_bytes, nr, ycols, a->n, tmp, a->n);
            for (int r = 0; r < nr; r++)
                for (int c = 0; c < a->n; c++) it->out[(int64_t)c * it->ostride + (rb + r - it->row0)] = tmp[r * a->n + c];
        }
    }
}

static void mm_run(ik_state *st, mm_task *t) {
    atomic_store(&t->ctr.next, 0);
    ik_pool_run(st->pool, mm_worker, t);
}

// ============================================================================
// Gated DeltaNet
// ============================================================================

static void conv_hist_update(float *hist, const float *x, int m, int K1, int C) {
    // hist: [K1][C] oldest first; append m rows of x, keep last K1
    if (K1 <= 0) return;
    if (m >= K1) {
        memcpy(hist, x + (size_t)(m - K1) * C, (size_t)K1 * C * 4);
    } else {
        memmove(hist, hist + (size_t)m * C, (size_t)(K1 - m) * C * 4);
        memcpy(hist + (size_t)(K1 - m) * C, x, (size_t)m * C * 4);
    }
}

// Causal depthwise conv + silu for channels [c0, c0+len) over n tokens.
static void conv_silu(const float *hist, const float *x, const float *w, int n, int K, int C, int c0, int len,
                      float *out, int ostride) {
    const int K1 = K - 1;
    for (int t = 0; t < n; t++) {
        for (int c = c0; c < c0 + len; c++) {
            float s = 0;
            for (int k = 0; k < K; k++) {
                int src = t + k - K1; // index into x; negative -> hist
                float v = src >= 0 ? x[(size_t)src * C + c] : hist[(size_t)(K1 + src) * C + c];
                s += w[(size_t)c * K + k] * v;
            }
            out[(size_t)t * ostride + (c - c0)] = ik_silu(s);
        }
    }
}

// Same, vectorised over channels with transposed weights wT[k][C] (len, c0 % 8 == 0).
static void conv_silu_vec(const float *hist, const float *x, const float *wT, int n, int K, int C, int c0, int len,
                          float *out, int ostride) {
    const int K1 = K - 1;
    for (int t = 0; t < n; t++) {
        for (int c = c0; c < c0 + len; c += 8) {
            __m256 s = _mm256_setzero_ps();
            for (int k = 0; k < K; k++) {
                int src = t + k - K1;
                const float *v = src >= 0 ? x + (size_t)src * C + c : hist + (size_t)(K1 + src) * C + c;
                s = _mm256_fmadd_ps(_mm256_loadu_ps(wT + (size_t)k * C + c), _mm256_loadu_ps(v), s);
            }
            _mm256_storeu_ps(out + (size_t)t * ostride + (c - c0), ik_silu_ps(s));
        }
    }
}

static void l2norm_scale(float *x, int n, float scale) {
    float ss = 0;
    for (int i = 0; i < n; i++) ss += x[i] * x[i];
    float r = scale / sqrtf(ss + 1e-6f);
    for (int i = 0; i < n; i++) x[i] *= r;
}

// One recurrence step on state S [dk][dv]. If o != NULL, writes output.
// S_new = g*S + k (beta*(v - g*S^T k))^T ; o = S_new^T q
static void dn_step(float *S, const float *q, const float *k, const float *v, float g, float beta, float *o, int dk,
                    int dv) {
    // vectorised over dv in chunks of 64 (dv % 8 == 0)
    float delta[512];
    float qk = 0;
    for (int i = 0; i < dk; i++) qk += q[i] * k[i];
    for (int j0 = 0; j0 < dv; j0 += 64) {
        const int nu = IK_MIN(8, (dv - j0) / 8); // dv % 8 == 0 (checked at load)
        __m256 akv[8], aq[8];
        for (int u = 0; u < 8; u++) akv[u] = aq[u] = _mm256_setzero_ps();
        for (int i = 0; i < dk; i++) {
            const float *row = S + (size_t)i * dv + j0;
            __m256 ki = _mm256_set1_ps(k[i]), qi = _mm256_set1_ps(q[i]);
            for (int u = 0; u < nu; u++) {
                __m256 sv = _mm256_loadu_ps(row + 8 * u);
                akv[u] = _mm256_fmadd_ps(sv, ki, akv[u]);
                aq[u] = _mm256_fmadd_ps(sv, qi, aq[u]);
            }
        }
        __m256 vg = _mm256_set1_ps(g), vb = _mm256_set1_ps(beta), vqk = _mm256_set1_ps(qk);
        for (int u = 0; u < nu; u++) {
            __m256 kvm = _mm256_mul_ps(akv[u], vg);
            __m256 d = _mm256_mul_ps(_mm256_sub_ps(_mm256_loadu_ps(v + j0 + 8 * u), kvm), vb);
            _mm256_storeu_ps(delta + j0 + 8 * u, d);
            if (o) _mm256_storeu_ps(o + j0 + 8 * u, _mm256_fmadd_ps(aq[u], vg, _mm256_mul_ps(vqk, d)));
        }
    }
    const __m256 vg = _mm256_set1_ps(g);
    for (int i = 0; i < dk; i++) {
        float *row = S + (size_t)i * dv;
        __m256 ki = _mm256_set1_ps(k[i]);
        for (int j = 0; j < dv; j += 8) {
            __m256 s = _mm256_loadu_ps(row + j);
            s = _mm256_fmadd_ps(ki, _mm256_loadu_ps(delta + j), _mm256_mul_ps(s, vg));
            _mm256_storeu_ps(row + j, s);
        }
    }
}

typedef struct {
    ik_state *st;
    const ik_layer *L;
    int l;
    int n;
    int verify;
    const float *qkv, *z, *ba;
    float *o;
    ik_counter ctr;
} dn_task;

static void dn_worker(void *ctx, int ith, int nth) {
    (void)nth;
    dn_task *T = ctx;
    ik_state *st = T->st;
    const ik_config *c = &st->model->cfg;
    const ik_layer *L = T->L;
    const int nk = c->lin_nk, nv = c->lin_nv, dk = c->lin_dk, dv = c->lin_dv;
    const int kd = nk * dk, cd = ik_conv_dim(c), K = c->conv_k;
    const int ratio = nv / nk;
    const int n = T->n;
    const float qscale = 1.0f / sqrtf((float)dk);
    const float *hist = st->conv[T->l];
    float qc[IK_MAX_BATCH * 128], kc[IK_MAX_BATCH * 128], vc[IK_MAX_BATCH * 128];
    IK_CHECK(dk <= 128 && dv <= 128, "head dims > 128 unsupported");
    for (;;) {
        int h = atomic_fetch_add_explicit(&T->ctr.next, 1, memory_order_relaxed);
        if (h >= nv) break;
        const int kh = h / ratio;
        if (L->conv_wT && dk % 8 == 0 && dv % 8 == 0) {
            conv_silu_vec(hist, T->qkv, L->conv_wT, n, K, cd, kh * dk, dk, qc, dk);
            conv_silu_vec(hist, T->qkv, L->conv_wT, n, K, cd, kd + kh * dk, dk, kc, dk);
            conv_silu_vec(hist, T->qkv, L->conv_wT, n, K, cd, 2 * kd + h * dv, dv, vc, dv);
        } else {
            conv_silu(hist, T->qkv, L->conv_w, n, K, cd, kh * dk, dk, qc, dk);
            conv_silu(hist, T->qkv, L->conv_w, n, K, cd, kd + kh * dk, dk, kc, dk);
            conv_silu(hist, T->qkv, L->conv_w, n, K, cd, 2 * kd + h * dv, dv, vc, dv);
        }
        float *S = st->ssm[T->l] + (size_t)h * dk * dv;
        if (T->verify) {
            float *loc = st->s->dn_local + (size_t)ith * dk * dv;
            memcpy(loc, S, (size_t)dk * dv * 4);
            S = loc;
        }
        const float A = -expf(L->A_log[h]);
        for (int t = 0; t < n; t++) {
            float *q = qc + t * dk, *k = kc + t * dk, *v = vc + t * dv;
            l2norm_scale(q, dk, qscale);
            l2norm_scale(k, dk, 1.0f);
            float beta = ik_sigmoid(T->ba[(size_t)t * 2 * nv + h]);
            float g = expf(A * ik_softplus(T->ba[(size_t)t * 2 * nv + nv + h] + L->dt_bias[h]));
            float *o = T->o + (size_t)t * nv * dv + (size_t)h * dv;
            dn_step(S, q, k, v, g, beta, o, dk, dv);
            if (T->verify) {
                float *rp = st->replay[T->l] + ((size_t)t * nv + h) * (2 * dk + dv + 2);
                memcpy(rp, q, dk * 4);
                memcpy(rp + dk, k, dk * 4);
                memcpy(rp + 2 * dk, v, dv * 4);
                rp[2 * dk + dv] = g;
                rp[2 * dk + dv + 1] = beta;
            }
            // gated RMSNorm: rmsnorm(o) * w * silu(z)
            const float *zz = T->z + (size_t)t * nv * dv + (size_t)h * dv;
            float ss = 0;
            for (int j = 0; j < dv; j++) ss += o[j] * o[j];
            float r = 1.0f / sqrtf(ss / dv + c->rms_eps);
            int j = 0;
            const __m256 vr = _mm256_set1_ps(r);
            for (; j + 8 <= dv; j += 8)
                _mm256_storeu_ps(o + j, _mm256_mul_ps(_mm256_mul_ps(_mm256_mul_ps(_mm256_loadu_ps(o + j), vr),
                                                                    _mm256_loadu_ps(L->ssm_norm + j)),
                                                      ik_silu_ps(_mm256_loadu_ps(zz + j))));
            for (; j < dv; j++) o[j] = o[j] * r * L->ssm_norm[j] * ik_silu(zz[j]);
        }
        if (T->verify) {
            float *dst = st->ssm_alt[T->l] + (size_t)h * dk * dv;
            for (int i = 0; i < dk * dv; i += 8) _mm256_stream_ps(dst + i, _mm256_load_ps(S + i));
        }
    }
    _mm_sfence();
}

// ============================================================================
// Gated full attention
// ============================================================================

static void rope_apply(float *x, int rope_dim, int pos, float theta) {
    const int half = rope_dim / 2;
    static __thread float inv_freq[256], cache_theta = -1;
    static __thread int cache_dim = -1, cache_pos = -1;
    static __thread float cs_c[256], sn_c[256];
    if (cache_theta != theta || cache_dim != rope_dim) {
        for (int i = 0; i < half && i < 256; i++) inv_freq[i] = powf(theta, -2.0f * i / rope_dim);
        cache_theta = theta;
        cache_dim = rope_dim;
        cache_pos = -1;
    }
    if (cache_pos != pos) {
        for (int i = 0; i < half; i++) {
            float ang = pos * inv_freq[i];
            cs_c[i] = cosf(ang);
            sn_c[i] = sinf(ang);
        }
        cache_pos = pos;
    }
    for (int i = 0; i < half; i++) {
        float cs = cs_c[i], sn = sn_c[i];
        float a = x[i], b = x[i + half];
        x[i] = a * cs - b * sn;
        x[i + half] = b * cs + a * sn;
    }
}

typedef struct {
    ik_state *st;
    const uint16_t *kc, *vc;
    int n, pos0;
    int chunk, nch_max;
    const float *q;  // [n][nh][hd] (rope'd, normed)
    float *part;
    ik_counter ctr;
    int total;
} att_task;

static void att_worker(void *ctx, int ith, int nth) {
    (void)ith;
    (void)nth;
    att_task *T = ctx;
    const ik_config *c = &T->st->model->cfg;
    const int nkv = c->n_kv_heads, hd = c->head_dim, g = c->n_heads / nkv;
    const float scale = 1.0f / sqrtf((float)hd);
    float sc[8][ATT_MINCH * 4];
    IK_CHECK(g <= 8 && hd <= 512, "attention config unsupported");
    for (;;) {
        int u = atomic_fetch_add_explicit(&T->ctr.next, 1, memory_order_relaxed);
        if (u >= T->total) break;
        int ch = u % T->nch_max;
        int kvh = (u / T->nch_max) % nkv;
        int t = u / (T->nch_max * nkv);
        int npos = T->pos0 + t + 1;
        int p0 = ch * T->chunk, p1 = IK_MIN(npos, p0 + T->chunk);
        float *part = T->part + ((size_t)(t * nkv + kvh) * T->nch_max + ch) * g * (hd + 2);
        if (p0 >= p1) {
            for (int hh = 0; hh < g; hh++) {
                part[hh * (hd + 2)] = -INFINITY;
                part[hh * (hd + 2) + 1] = 0;
            }
            continue;
        }
        const float *qb = T->q + ((size_t)t * c->n_heads + kvh * g) * hd;
        // scores, in sub-chunks of ATT_MINCH*4 positions
        float m[8], l[8];
        float acc[8][512] __attribute__((aligned(32)));
        for (int hh = 0; hh < g; hh++) {
            m[hh] = -INFINITY;
            l[hh] = 0;
            memset(acc[hh], 0, hd * 4);
        }
        for (int s0 = p0; s0 < p1; s0 += ATT_MINCH * 4) {
            int s1 = IK_MIN(p1, s0 + ATT_MINCH * 4);
            for (int p = s0; p < s1; p++) {
                const uint16_t *kr = T->kc + ((size_t)p * nkv + kvh) * hd;
                __m256 a[8];
                for (int hh = 0; hh < g; hh++) a[hh] = _mm256_setzero_ps();
                for (int d = 0; d < hd; d += 8) {
                    __m256 kv = _mm256_cvtph_ps(_mm_loadu_si128((const __m128i *)(kr + d)));
                    for (int hh = 0; hh < g; hh++) a[hh] = _mm256_fmadd_ps(kv, _mm256_loadu_ps(qb + hh * hd + d), a[hh]);
                }
                for (int hh = 0; hh < g; hh++) sc[hh][p - s0] = ik_hsum_ps(a[hh]) * scale;
            }
            for (int hh = 0; hh < g; hh++) {
                float mx = m[hh];
                for (int p = 0; p < s1 - s0; p++) mx = fmaxf(mx, sc[hh][p]);
                float corr = expf(m[hh] - mx);
                if (m[hh] == -INFINITY) corr = 0;
                l[hh] *= corr;
                for (int d = 0; d < hd; d++) acc[hh][d] *= corr;
                for (int p = 0; p < s1 - s0; p++) {
                    float e = expf(sc[hh][p] - mx);
                    sc[hh][p] = e;
                    l[hh] += e;
                }
                m[hh] = mx;
            }
            for (int p = s0; p < s1; p++) {
                const uint16_t *vr = T->vc + ((size_t)p * nkv + kvh) * hd;
                for (int d = 0; d < hd; d += 8) {
                    __m256 vv = _mm256_cvtph_ps(_mm_loadu_si128((const __m128i *)(vr + d)));
                    for (int hh = 0; hh < g; hh++) {
                        __m256 av = _mm256_load_ps(acc[hh] + d);
                        _mm256_store_ps(acc[hh] + d, _mm256_fmadd_ps(_mm256_set1_ps(sc[hh][p - s0]), vv, av));
                    }
                }
            }
        }
        for (int hh = 0; hh < g; hh++) {
            part[hh * (hd + 2)] = m[hh];
            part[hh * (hd + 2) + 1] = l[hh];
            memcpy(part + hh * (hd + 2) + 2, acc[hh], hd * 4);
        }
    }
}

// q/k/v projections already in s->qf/kf/vf. Writes attention output (gated) into s->o.
static void attention_core(ik_state *st, const ik_layer *L, uint16_t *kcache, uint16_t *vcache, int n, int pos0) {
    const ik_config *c = &st->model->cfg;
    ik_scratch *s = st->s;
    const int nh = c->n_heads, nkv = c->n_kv_heads, hd = c->head_dim, g = nh / nkv;
    IK_CHECK(pos0 + n <= st->max_ctx, "context length %d exceeded", st->max_ctx);
    float qtmp[512];
    float *q_all = s->qn;
    for (int t = 0; t < n; t++) {
        const int pos = pos0 + t;
        for (int h = 0; h < nh; h++) {
            const float *src = s->qf + (size_t)t * nh * hd * 2 + (size_t)h * hd * 2; // [q | gate]
            rmsnorm(qtmp, src, L->q_norm, hd, c->rms_eps);
            rope_apply(qtmp, c->rope_dim, pos, c->rope_theta);
            memcpy(q_all + ((size_t)t * nh + h) * hd, qtmp, hd * 4);
        }
        for (int h = 0; h < nkv; h++) {
            float kt[512];
            rmsnorm(kt, s->kf + (size_t)t * nkv * hd + (size_t)h * hd, L->k_norm, hd, c->rms_eps);
            rope_apply(kt, c->rope_dim, pos, c->rope_theta);
            uint16_t *kd = kcache + ((size_t)pos * nkv + h) * hd;
            uint16_t *vd = vcache + ((size_t)pos * nkv + h) * hd;
            const float *vs = s->vf + (size_t)t * nkv * hd + (size_t)h * hd;
            for (int d = 0; d < hd; d += 8) {
                _mm_storeu_si128((__m128i *)(kd + d), _mm256_cvtps_ph(_mm256_loadu_ps(kt + d), _MM_FROUND_TO_NEAREST_INT));
                _mm_storeu_si128((__m128i *)(vd + d), _mm256_cvtps_ph(_mm256_loadu_ps(vs + d), _MM_FROUND_TO_NEAREST_INT));
            }
        }
    }
    // chunking
    int maxpos = pos0 + n;
    const int chunk = ATT_MINCH;
    int nch = (maxpos + chunk - 1) / chunk;
    att_task T = {.st = st, .kc = kcache, .vc = vcache, .n = n, .pos0 = pos0, .chunk = chunk, .nch_max = nch,
                  .q = q_all, .part = s->att_part};
    T.total = n * nkv * nch;
    atomic_store(&T.ctr.next, 0);
    double t0 = ik_time();
    ik_pool_run(st->pool, att_worker, &T);
    st->t_attn_core += ik_time() - t0;
    // merge + gate
    for (int t = 0; t < n; t++) {
        for (int kvh = 0; kvh < nkv; kvh++) {
            for (int hh = 0; hh < g; hh++) {
                const int h = kvh * g + hh;
                float M = -INFINITY;
                for (int ch = 0; ch < nch; ch++) {
                    const float *p = s->att_part + ((size_t)(t * nkv + kvh) * nch + ch) * g * (hd + 2) + hh * (hd + 2);
                    M = fmaxf(M, p[0]);
                }
                float out[512];
                memset(out, 0, hd * 4);
                float Ls = 0;
                for (int ch = 0; ch < nch; ch++) {
                    const float *p = s->att_part + ((size_t)(t * nkv + kvh) * nch + ch) * g * (hd + 2) + hh * (hd + 2);
                    if (p[0] == -INFINITY) continue;
                    float w = expf(p[0] - M);
                    Ls += p[1] * w;
                    for (int d = 0; d < hd; d++) out[d] += w * p[2 + d];
                }
                const float *gate = s->qf + (size_t)t * nh * hd * 2 + (size_t)h * hd * 2 + hd;
                float *dst = s->o + (size_t)t * nh * hd + (size_t)h * hd;
                float inv = 1.0f / Ls;
                for (int d = 0; d < hd; d++) dst[d] = out[d] * inv * ik_sigmoid(gate[d]);
            }
        }
    }
}

// ============================================================================
// MoE
// ============================================================================

typedef struct {
    const ik_mat *gu;   // gate_up matrix (single expert view)
    const ik_mat *down;
    int ntok;
    int tok[IK_MAX_BATCH];
    float w[IK_MAX_BATCH];
    int pair0;          // index of first (slot, token) pair in h buffers
    int inter;
} moe_slot;

typedef struct {
    ik_state *st;
    moe_slot *slots;
    int nslots;
    const ik_act *act;  // normed input
    int H;
    // gate_up units
    int gu_rpu;
    int *gu_units_base; // prefix sums per slot
    int gu_total;
    // down units
    int dn_total;
    float *out;         // [n][H]
    int n;
    int npairs;
    int *pair_slot;
    // down units: contiguous row chunks of one expert
    int *dn_units_base;
    int dn_rows_unit;
    ik_counter ctr;
} moe_task;

// Units: (slot, matrix half (gate/up), row chunk) -> each unit is one
// contiguous stream of weight rows. Gate goes to s->h, up to s->hu.
static void moe_gu_worker(void *ctx, int ith, int nth) {
    (void)ith;
    (void)nth;
    moe_task *T = ctx;
    ik_scratch *s = T->st->s;
    float res[64 * IK_MAX_BATCH];
    for (;;) {
        int u = atomic_fetch_add_explicit(&T->ctr.next, 1, memory_order_relaxed);
        if (u >= T->gu_total) break;
        int si = 0;
        while (si + 1 < T->nslots && u >= T->gu_units_base[si + 1]) si++;
        moe_slot *sl = &T->slots[si];
        const ik_mat *m = sl->gu;
        const ik_gemm_fn gemm = ik_get_gemm(m->type);
        const int per_half = (sl->inter + T->gu_rpu - 1) / T->gu_rpu;
        const int lu = u - T->gu_units_base[si];
        const int half = lu / per_half;
        const int r0 = (lu % per_half) * T->gu_rpu;
        const int r1 = IK_MIN(r0 + T->gu_rpu, sl->inter);
        float *dst = half ? s->hu : s->h;
        const void *ycols[IK_MAX_BATCH];
        for (int j = 0; j < sl->ntok; j++) ycols[j] = act_col(T->act, m->type, sl->tok[j]);
        const int nt = sl->ntok;
        for (int rb = r0; rb < r1; rb += 64) {
            int nr = IK_MIN(64, r1 - rb);
            gemm((int)m->cols, ik_mat_row(m, half * sl->inter + rb), m->row_bytes, nr, ycols, nt, res, nt);
            for (int r = 0; r < nr; r++)
                for (int q = 0; q < nt; q++) dst[(size_t)(sl->pair0 + q) * s->imax + rb + r] = res[r * nt + q];
        }
    }
}

static void moe_quant_worker(void *ctx, int ith, int nth) {
    (void)ith;
    (void)nth;
    moe_task *T = ctx;
    ik_scratch *s = T->st->s;
    for (;;) {
        int p = atomic_fetch_add_explicit(&T->ctr.next, 1, memory_order_relaxed);
        if (p >= T->npairs) break;
        moe_slot *sl = &T->slots[T->pair_slot[p]];
        float *h = s->h + (size_t)p * s->imax;
        const float *u = s->hu + (size_t)p * s->imax;
        int i = 0;
        for (; i + 8 <= sl->inter; i += 8)
            _mm256_storeu_ps(h + i, _mm256_mul_ps(ik_silu_ps(_mm256_loadu_ps(h + i)), _mm256_loadu_ps(u + i)));
        for (; i < sl->inter; i++) h[i] = ik_silu(h[i]) * u[i];
        if (!ik_type_is_quant(sl->down->type)) continue;
        ik_quantize_q8k(h, s->hq + (size_t)p * q8k_blocks(s->imax), sl->inter);
    }
}

static void moe_down_worker_pairs(void *ctx, int ith, int nth) {
    (void)ith;
    (void)nth;
    moe_task *T = ctx;
    ik_scratch *s = T->st->s;
    const int H = T->H;
    float res[64 * IK_MAX_BATCH];
    for (;;) {
        int u = atomic_fetch_add_explicit(&T->ctr.next, 1, memory_order_relaxed);
        if (u >= T->dn_total) break;
        int si = 0;
        while (si + 1 < T->nslots && u >= T->dn_units_base[si + 1]) si++;
        moe_slot *sl = &T->slots[si];
        const ik_mat *m = sl->down;
        const ik_gemm_fn gemm = ik_get_gemm(m->type);
        const int qz = ik_type_is_quant(m->type);
        const int nt = sl->ntok;
        const void *ycols[IK_MAX_BATCH];
        for (int j = 0; j < nt; j++) {
            int p = sl->pair0 + j;
            ycols[j] = qz ? (const void *)(s->hq + (size_t)p * q8k_blocks(s->imax)) : (const void *)(s->h + (size_t)p * s->imax);
        }
        const int r0 = (u - T->dn_units_base[si]) * T->dn_rows_unit;
        const int r1 = IK_MIN(r0 + T->dn_rows_unit, H);
        for (int rb = r0; rb < r1; rb += 64) {
            int nr = IK_MIN(64, r1 - rb);
            gemm((int)m->cols, ik_mat_row(m, rb), m->row_bytes, nr, ycols, nt, res, nt);
            for (int r = 0; r < nr; r++)
                for (int k = 0; k < nt; k++) s->hd[(size_t)(sl->pair0 + k) * H + rb + r] = res[r * nt + k];
        }
    }
}

// Router softmax + top-k for each token.
static void moe_route(const ik_config *c, int K, float expert_p, const float *logits, int *sel, float *selw, float *shw) {
    const int E = c->n_experts;
    float mx = -INFINITY;
    for (int e = 0; e < E; e++) mx = fmaxf(mx, logits[e]);
    // top-k on logits (softmax is monotonic); then softmax-normalised weights
    for (int k = 0; k < K; k++) {
        int best = -1;
        float bv = -INFINITY;
        for (int e = 0; e < E; e++) {
            int taken = 0;
            for (int j = 0; j < k; j++)
                if (sel[j] == e) taken = 1;
            if (!taken && (best < 0 || logits[e] > bv)) {
                bv = logits[e];
                best = e;
            }
        }
        sel[k] = best;
    }
    if (c->norm_topk) {
        float sum = 0;
        for (int k = 0; k < K; k++) sum += (selw[k] = expf(logits[sel[k]] - mx));
        for (int k = 0; k < K; k++) selw[k] /= sum;
    } else {
        float sum = 0;
        for (int e = 0; e < E; e++) sum += expf(logits[e] - mx);
        for (int k = 0; k < K; k++) selw[k] = expf(logits[sel[k]] - mx) / sum;
    }
    if (expert_p > 0 && expert_p < 1) {
        // (lossy) dynamic pruning: keep experts in routing order until their
        // normalised weights cover expert_p (at least 4), renormalise the kept
        // ones; dropped experts get weight 0 and are skipped.
        float cum = 0, tot = 0;
        int keep = K;
        for (int k = 0; k < K; k++) tot += selw[k];
        for (int k = 0; k < K; k++) {
            cum += selw[k] / tot;
            if (k + 1 >= 4 && cum >= expert_p) {
                keep = k + 1;
                break;
            }
        }
        float ks = 0;
        for (int k = 0; k < keep; k++) ks += selw[k];
        for (int k = 0; k < K; k++) selw[k] = k < keep ? selw[k] / ks : 0.0f;
    }
    *shw = ik_sigmoid(logits[E]);
}

// xn already normalised (act). Writes MoE output into out [n][H].
static void moe_forward(ik_state *st, const ik_layer *L, const ik_act *act, int n, float *out, int is_mtp) {
    const ik_config *c = &st->model->cfg;
    ik_scratch *s = st->s;
    const int E = c->n_experts, H = c->hidden;
    // lossy expert reductions apply to the main model only (the MTP draft layer
    // keeps all experts, which keeps its drafts closer to the main model)
    const int K = (!is_mtp && st->experts_used > 0 && st->experts_used < c->n_experts_used) ? st->experts_used
                                                                                            : c->n_experts_used;
    const float expert_p = is_mtp ? 0.0f : st->expert_p;
    PROF_START();
    // router (+ shared gate as last row)
    {
        mm_task t = {0};
        mm_add(&t, &L->router, 0, E + 1, act, s->rlog, E + 1);
        mm_run(st, &t);
    }
    PROF(PF_ROUTER);
    for (int t = 0; t < n; t++) moe_route(c, K, expert_p, s->rlog + (size_t)t * (E + 1), s->sel + t * K, s->selw + t * K, s->shw + t);
    // group by expert
    static __thread int slot_of[1024];
    IK_CHECK(E <= 1024, "too many experts");
    moe_slot slots[IK_MAX_BATCH * 8 + 1 > 512 ? 512 : IK_MAX_BATCH * 8 + 1];
    ik_mat sub_gu[512], sub_dn[512];
    int tk_slot[IK_MAX_BATCH * 16], tk_idx[IK_MAX_BATCH * 16];
    IK_CHECK(K <= 16, "too many experts per token");
    int nslots = 0;
    for (int e = 0; e < E; e++) slot_of[e] = -1;
    for (int t = 0; t < n; t++) {
        for (int k = 0; k < K; k++) {
            int e = s->sel[t * K + k];
            if (s->selw[t * K + k] == 0.0f) { // pruned expert
                tk_slot[t * K + k] = -1;
                continue;
            }
            st->experts_run++;
            int si = slot_of[e];
            if (si < 0) {
                IK_CHECK(nslots < 511, "too many active experts");
                si = slot_of[e] = nslots++;
                sub_gu[si] = ik_mat_sub(&L->exp_gate_up, e);
                sub_dn[si] = ik_mat_sub(&L->exp_down, e);
                slots[si].gu = &sub_gu[si];
                slots[si].down = &sub_dn[si];
                slots[si].ntok = 0;
                slots[si].inter = c->moe_inter;
            }
            moe_slot *sl = &slots[si];
            tk_slot[t * K + k] = si;
            tk_idx[t * K + k] = sl->ntok;
            sl->tok[sl->ntok] = t;
            sl->w[sl->ntok] = s->selw[t * K + k];
            sl->ntok++;
        }
    }
    st->expert_tokens += n;
    // shared expert as an extra slot
    {
        int si = nslots++;
        slots[si].gu = &L->sh_gate_up;
        slots[si].down = &L->sh_down;
        slots[si].ntok = n;
        slots[si].inter = c->shared_inter;
        for (int t = 0; t < n; t++) {
            slots[si].tok[t] = t;
            slots[si].w[t] = s->shw[t];
        }
    }
    int pairs = 0;
    for (int si = 0; si < nslots; si++) {
        slots[si].pair0 = pairs;
        pairs += slots[si].ntok;
    }
    int base[513];
    moe_task T = {.st = st, .slots = slots, .nslots = nslots, .act = act, .H = H, .out = out, .n = n};
    // gate_up units: ~ 16 KiB of each of gate and up per unit
    const ik_mat *g0 = slots[0].gu;
    T.gu_rpu = IK_MAX(8, (int)(32768 / g0->row_bytes));
    T.gu_rpu = IK_MIN(T.gu_rpu, 128);
    int tot = 0;
    for (int si = 0; si < nslots; si++) {
        base[si] = tot;
        tot += 2 * ((slots[si].inter + T.gu_rpu - 1) / T.gu_rpu);
    }
    base[nslots] = tot;
    T.gu_units_base = base;
    T.gu_total = tot;
    atomic_store(&T.ctr.next, 0);
    PROF(PF_ROUTE);
    ik_pool_run(st->pool, moe_gu_worker, &T);
    PROF(PF_GU);
    int pair_slot[IK_MAX_BATCH * 9 + 8];
    for (int si = 0; si < nslots; si++)
        for (int j = 0; j < slots[si].ntok; j++) pair_slot[slots[si].pair0 + j] = si;
    T.npairs = pairs;
    T.pair_slot = pair_slot;
    if (pairs <= 16) {
        // small: quantise on the calling thread (cheaper than a dispatch)
        atomic_store(&T.ctr.next, 0);
        moe_quant_worker(&T, 0, 1);
    } else {
        atomic_store(&T.ctr.next, 0);
        ik_pool_run(st->pool, moe_quant_worker, &T);
    }
    PROF(PF_HQ);
    // Down projection: units are contiguous row chunks of one expert; each
    // (expert, token) result goes to its own buffer, then every token sums its
    // experts in its own top-k order. The result is independent of thread
    // scheduling and of which other tokens share the batch.
    int dbase[513];
    T.dn_rows_unit = IK_MAX(64, (int)(32768 / slots[0].down->row_bytes));
    T.dn_rows_unit = (T.dn_rows_unit + 63) & ~63;
    int dt = 0;
    for (int si = 0; si < nslots; si++) {
        dbase[si] = dt;
        dt += (H + T.dn_rows_unit - 1) / T.dn_rows_unit;
    }
    dbase[nslots] = dt;
    T.dn_units_base = dbase;
    T.dn_total = dt;
    atomic_store(&T.ctr.next, 0);
    ik_pool_run(st->pool, moe_down_worker_pairs, &T);
    const int shs = nslots - 1;
    for (int t = 0; t < n; t++) {
        float *o = out + (size_t)t * H;
        memset(o, 0, sizeof(float) * H);
        for (int k = 0; k <= K; k++) {
            const int si = k < K ? tk_slot[t * K + k] : shs;
            if (si < 0) continue;
            const int j = k < K ? tk_idx[t * K + k] : t;
            const float wgt = slots[si].w[j];
            const float *r = s->hd + (size_t)(slots[si].pair0 + j) * H;
            const __m256 vw = _mm256_set1_ps(wgt);
            int h = 0;
            for (; h + 8 <= H; h += 8)
                _mm256_storeu_ps(o + h, _mm256_fmadd_ps(vw, _mm256_loadu_ps(r + h), _mm256_loadu_ps(o + h)));
            for (; h < H; h++) o[h] += wgt * r[h];
        }
    }
    PROF(PF_DOWN);
}

// ============================================================================
// Layer forward
// ============================================================================

// x: residual [n][H] updated in place. kc/vc: attention caches (full layers).
static void layer_forward(ik_state *st, const ik_layer *L, int l, float *x, int n, int pos0, uint16_t *kc,
                          uint16_t *vc, int verify) {
    const ik_config *c = &st->model->cfg;
    ik_scratch *s = st->s;
    const int H = c->hidden;
    double t0 = ik_time();
    PROF_START();
    for (int t = 0; t < n; t++) rmsnorm(s->xn + (size_t)t * H, x + (size_t)t * H, L->attn_norm, H, c->rms_eps);
    ik_act a = make_act(s->xn, s->xq, n, H);
    PROF(PF_NORMQ);
    if (L->is_full) {
        const int qd = c->n_heads * c->head_dim * 2, kvd = c->n_kv_heads * c->head_dim;
        mm_task t = {0};
        mm_add(&t, &L->wq, 0, qd, &a, s->qf, qd);
        mm_add(&t, &L->wk, 0, kvd, &a, s->kf, kvd);
        mm_add(&t, &L->wv, 0, kvd, &a, s->vf, kvd);
        mm_run(st, &t);
        PROF(PF_INPROJ);
        attention_core(st, L, kc, vc, n, pos0);
        PROF(PF_ATTN);
        const int od = c->n_heads * c->head_dim;
        ik_act ao = make_act(s->o, s->oq, n, od);
        mm_task t2 = {0};
        mm_add(&t2, &L->wo, 0, H, &ao, s->mix_out, H);
        mm_run(st, &t2);
        PROF(PF_OUTPROJ);
    } else {
        const int cd = ik_conv_dim(c), vd = ik_val_dim(c), nv = c->lin_nv;
        mm_task t = {0};
        mm_add(&t, &L->w_qkv, 0, cd, &a, s->qkv, cd);
        mm_add(&t, &L->w_z, 0, vd, &a, s->z, vd);
        mm_add(&t, &L->w_ba, 0, 2 * nv, &a, s->ba, 2 * nv);
        mm_run(st, &t);
        PROF(PF_INPROJ);
        dn_task T = {.st = st, .L = L, .l = l, .n = n, .verify = verify, .qkv = s->qkv, .z = s->z, .ba = s->ba, .o = s->o};
        atomic_store(&T.ctr.next, 0);
        ik_pool_run(st->pool, dn_worker, &T);
        if (verify) memcpy(st->conv_in[l], s->qkv, (size_t)n * cd * 4);
        else conv_hist_update(st->conv[l], s->qkv, n, c->conv_k - 1, cd);
        PROF(PF_DN);
        ik_act ao = make_act(s->o, s->oq, n, vd);
        mm_task t2 = {0};
        mm_add(&t2, &L->w_out, 0, H, &ao, s->mix_out, H);
        mm_run(st, &t2);
        PROF(PF_OUTPROJ);
    }
    for (int t = 0; t < n; t++) vec_add(x + (size_t)t * H, s->mix_out + (size_t)t * H, H);
    double t1 = ik_time();
    st->t_mixer += t1 - t0;
    for (int t = 0; t < n; t++) rmsnorm(s->xn + (size_t)t * H, x + (size_t)t * H, L->post_norm, H, c->rms_eps);
    ik_act a2 = make_act(s->xn, s->xq, n, H);
    moe_forward(st, L, &a2, n, s->moe_out, l < 0);
    for (int t = 0; t < n; t++) vec_add(x + (size_t)t * H, s->moe_out + (size_t)t * H, H);
    st->t_moe += ik_time() - t1;
}

static void embed_tokens(const ik_model *m, const int *tok, int n, float *out) {
    const int H = m->cfg.hidden;
    for (int t = 0; t < n; t++) {
        IK_CHECK(tok[t] >= 0 && tok[t] < m->cfg.vocab, "token id %d out of range", tok[t]);
        ik_dequantize_row(m->embed.type, ik_mat_row(&m->embed, tok[t]), out + (size_t)t * H, H);
    }
}

const float *ik_forward(ik_state *st, const int *tokens, int n, int flags, float *hidden_out) {
    const ik_model *m = st->model;
    const ik_config *c = &m->cfg;
    ik_scratch *s = st->s;
    const int H = c->hidden;
    const int verify = (flags & IK_FWD_VERIFY) != 0;
    IK_CHECK(n >= 1 && n <= IK_MAX_BATCH, "batch size %d out of range", n);
    IK_CHECK(!verify || n <= IK_MAX_VERIFY, "verify batch %d too large", n);
    IK_CHECK(st->verify_n == 0, "ik_forward called with uncommitted verify pass");
    const int pos0 = st->pos;
    embed_tokens(m, tokens, n, s->x);
    for (int l = 0; l < c->n_layers; l++)
        layer_forward(st, &m->layers[l], l, s->x, n, pos0, st->kc[l], st->vc[l], verify);
    double t0 = ik_time();
    // final norm for all tokens (hidden states are needed by MTP)
    for (int t = 0; t < n; t++) rmsnorm(s->xn + (size_t)t * H, s->x + (size_t)t * H, m->final_norm, H, c->rms_eps);
    if (hidden_out) memcpy(hidden_out, s->xn, (size_t)n * H * 4);
    const float *ret = NULL;
    if (!(flags & IK_FWD_NO_LOGITS)) {
        int first = (flags & IK_FWD_ALL_LOGITS) ? 0 : n - 1;
        int nout = n - first;
        IK_CHECK(nout <= IK_MAX_VERIFY, "too many logits rows");
        ik_act a = make_act(s->xn + (size_t)first * H, s->xq, nout, H);
        mm_task t = {0};
        if (st->vocab_limit > 0 && st->vocab_limit < c->vocab) {
            const int lim = st->vocab_limit;
            const int t0r = IK_MAX(lim, st->vocab_tail0), t1r = IK_MIN(c->vocab, st->vocab_tail1);
            for (int j = 0; j < nout; j++)
                for (int v = lim; v < c->vocab; v++) s->logits[(size_t)j * c->vocab + v] = -INFINITY;
            mm_add(&t, &m->lm_head, 0, lim, &a, s->logits, c->vocab);
            if (t1r > t0r) mm_add(&t, &m->lm_head, t0r, t1r - t0r, &a, s->logits + t0r, c->vocab);
        } else {
            mm_add(&t, &m->lm_head, 0, c->vocab, &a, s->logits, c->vocab);
        }
        mm_run(st, &t);
        st->prof[PF_HEAD] += ik_time() - t0;
        ret = s->logits;
    }
    st->t_head += ik_time() - t0;
    if (verify) st->verify_n = n;
    else st->pos += n;
    return ret;
}

typedef struct {
    ik_state *st;
    int m;
    ik_counter ctr;
} replay_task;

static void replay_worker(void *ctx, int ith, int nth) {
    (void)ith;
    (void)nth;
    replay_task *T = ctx;
    ik_state *st = T->st;
    const ik_config *c = &st->model->cfg;
    const int nv = c->lin_nv, dk = c->lin_dk, dv = c->lin_dv;
    const int total = c->n_layers * nv;
    for (;;) {
        int u = atomic_fetch_add_explicit(&T->ctr.next, 1, memory_order_relaxed);
        if (u >= total) break;
        int l = u / nv, h = u % nv;
        if (c->layer_full[l]) continue;
        float *S = st->ssm[l] + (size_t)h * dk * dv;
        for (int t = 0; t < T->m; t++) {
            const float *rp = st->replay[l] + ((size_t)t * nv + h) * (2 * dk + dv + 2);
            dn_step(S, rp, rp + dk, rp + 2 * dk, rp[2 * dk + dv], rp[2 * dk + dv + 1], NULL, dk, dv);
        }
    }
}

void ik_commit(ik_state *st, int m) {
    const ik_config *c = &st->model->cfg;
    const int n = st->verify_n;
    IK_CHECK(n > 0, "ik_commit without verify pass");
    IK_CHECK(m >= 1 && m <= n, "ik_commit: bad m=%d (n=%d)", m, n);
    if (m == n) {
        for (int l = 0; l < c->n_layers; l++) {
            if (c->layer_full[l]) continue;
            float *tmp = st->ssm[l];
            st->ssm[l] = st->ssm_alt[l];
            st->ssm_alt[l] = tmp;
        }
    } else {
        replay_task T = {.st = st, .m = m};
        atomic_store(&T.ctr.next, 0);
        ik_pool_run(st->pool, replay_worker, &T);
    }
    for (int l = 0; l < c->n_layers; l++)
        if (!c->layer_full[l]) conv_hist_update(st->conv[l], st->conv_in[l], m, c->conv_k - 1, ik_conv_dim(c));
    st->pos += m;
    st->verify_n = 0;
}

// ============================================================================
// MTP
// ============================================================================

const float *ik_mtp_forward(ik_state *st, const float *h, const int *tok, int n, int pos0, int draft_vocab,
                            float *hidden_out) {
    const ik_model *m = st->model;
    const ik_config *c = &m->cfg;
    ik_scratch *s = st->s;
    const int H = c->hidden;
    IK_CHECK(m->has_mtp, "model has no MTP head");
    IK_CHECK(n >= 1 && n <= IK_MAX_BATCH, "mtp batch");
    embed_tokens(m, tok, n, s->emb);
    for (int t = 0; t < n; t++) {
        rmsnorm(s->mtp_in + (size_t)t * 2 * H, s->emb + (size_t)t * H, m->mtp.pre_fc_norm_emb, H, c->rms_eps);
        rmsnorm(s->mtp_in + (size_t)t * 2 * H + H, h + (size_t)t * H, m->mtp.pre_fc_norm_hidden, H, c->rms_eps);
    }
    ik_act a = make_act(s->mtp_in, s->mtp_inq, n, 2 * H);
    mm_task t = {0};
    mm_add(&t, &m->mtp.fc, 0, H, &a, s->x, H);
    mm_run(st, &t);
    layer_forward(st, &m->mtp.layer, -1, s->x, n, pos0, st->mtp_kc, st->mtp_vc, 0);
    for (int i = 0; i < n; i++) rmsnorm(s->xn + (size_t)i * H, s->x + (size_t)i * H, m->mtp.norm, H, c->rms_eps);
    if (hidden_out) memcpy(hidden_out, s->xn + (size_t)(n - 1) * H, H * 4);
    if (draft_vocab <= 0) return NULL;
    if (draft_vocab > c->vocab) draft_vocab = c->vocab;
    ik_act al = make_act(s->xn + (size_t)(n - 1) * H, s->xq, 1, H);
    mm_task t2 = {0};
    mm_add(&t2, &m->lm_head, 0, draft_vocab, &al, s->dlogits, draft_vocab);
    mm_run(st, &t2);
    return s->dlogits;
}

// Micro-benchmark of the generic mat-vec path on one model matrix (debug aid).
void ik_debug_mmbench(ik_state *st, int seconds) {
    const ik_model *m = st->model;
    ik_scratch *s = st->s;
    for (int i = 0; i < m->cfg.hidden; i++) s->xn[i] = (float)((i * 37) % 17) - 8.0f;
    ik_act a = make_act(s->xn, s->xq, 1, m->cfg.hidden);
    double bytes = 0;
    for (int l = 0; l < m->cfg.n_layers; l++) {
        const ik_layer *Ll = &m->layers[l];
        const ik_mat *Wl = Ll->is_full ? &Ll->wq : &Ll->w_qkv;
        bytes += (double)Wl->rows * Wl->row_bytes;
    }
    double t0 = ik_time(), tw = t0, bw = 0;
    while (ik_time() - t0 < seconds) {
        for (int l = 0; l < m->cfg.n_layers; l++) {
            const ik_layer *Ll = &m->layers[l];
            const ik_mat *Wl = Ll->is_full ? &Ll->wq : &Ll->w_qkv;
            mm_task t = {0};
            mm_add(&t, Wl, 0, Wl->rows, &a, s->qkv, Wl->rows);
            mm_run(st, &t);
        }
        bw += bytes;
        if (ik_time() - tw > 5) {
            fprintf(stderr, "t=%4.0fs  %.1f GB/s\n", ik_time() - t0, bw / (ik_time() - tw) / 1e9);
            tw = ik_time();
            bw = 0;
        }
    }
}

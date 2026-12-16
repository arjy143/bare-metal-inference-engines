// Feasibility probe for exact top-k output-head screening with a low-rank proxy.
//   head_proxy_probe MODEL.ikm TEXT RANK NTOK
// Computes the top-RANK principal subspace of the (dequantised) output head,
// runs the model over TEXT, and for each position reports how many vocabulary
// rows a provable bound would still require to be evaluated exactly.
#include "../src/model.h"
#include "../src/tokenizer.h"
#include <pthread.h>

static int H, V;
static float *Gm; // H x H Gram matrix (upper triangle accumulated)

typedef struct {
    const ik_mat *W;
    int r0, r1;
    float *G;
} gram_job;

static void *gram_thread(void *arg) {
    gram_job *j = arg;
    const int B = 128;
    float *blk = ik_malloc(sizeof(float) * B * H);
    for (int r = j->r0; r < j->r1; r += B) {
        int nb = IK_MIN(B, j->r1 - r);
        for (int k = 0; k < nb; k++) ik_dequantize_row(j->W->type, ik_mat_row(j->W, r + k), blk + (size_t)k * H, H);
        for (int i = 0; i < H; i++) {
            float *gi = j->G + (size_t)i * H;
            for (int k = 0; k < nb; k++) {
                const float *bk = blk + (size_t)k * H;
                const __m256 a = _mm256_set1_ps(bk[i]);
                for (int c = i & ~7; c < H; c += 8)
                    _mm256_storeu_ps(gi + c, _mm256_fmadd_ps(a, _mm256_loadu_ps(bk + c), _mm256_loadu_ps(gi + c)));
            }
        }
    }
    free(blk);
    return NULL;
}

// Y = G * Q  (G symmetric HxH, Q H x r column-major blocks: Q[c*H + i])
static void sym_mul(const float *G, const float *Q, float *Y, int r) {
    for (int c = 0; c < r; c++) {
        const float *q = Q + (size_t)c * H;
        float *y = Y + (size_t)c * H;
        for (int i = 0; i < H; i++) {
            const float *g = G + (size_t)i * H;
            __m256 acc = _mm256_setzero_ps();
            for (int k = 0; k < H; k += 8) acc = _mm256_fmadd_ps(_mm256_loadu_ps(g + k), _mm256_loadu_ps(q + k), acc);
            y[i] = ik_hsum_ps(acc);
        }
    }
}

static void orthonormalize(float *Q, int r) {
    for (int c = 0; c < r; c++) {
        float *q = Q + (size_t)c * H;
        for (int pass = 0; pass < 2; pass++)
            for (int p = 0; p < c; p++) {
                const float *qp = Q + (size_t)p * H;
                double d = 0;
                for (int i = 0; i < H; i++) d += (double)q[i] * qp[i];
                for (int i = 0; i < H; i++) q[i] -= (float)d * qp[i];
            }
        double n = 0;
        for (int i = 0; i < H; i++) n += (double)q[i] * q[i];
        float inv = (float)(1.0 / sqrt(n + 1e-30));
        for (int i = 0; i < H; i++) q[i] *= inv;
    }
}

int main(int argc, char **argv) {
    if (argc < 5) return 1;
    ik_model m;
    if (ik_model_load(&m, argv[1], 0)) return 1;
    const int R = atoi(argv[3]), NT = atoi(argv[4]);
    H = m.cfg.hidden;
    V = m.cfg.vocab;
    double t0 = ik_time();
    // Gram matrix with 4 threads (each its own partial, summed)
    const int NTH = 4;
    pthread_t th[NTH];
    gram_job jobs[NTH];
    for (int t = 0; t < NTH; t++) {
        jobs[t] = (gram_job){&m.lm_head, V / NTH * t, t == NTH - 1 ? V : V / NTH * (t + 1), ik_calloc(sizeof(float) * H * H)};
        pthread_create(&th[t], NULL, gram_thread, &jobs[t]);
    }
    Gm = ik_calloc(sizeof(float) * H * H);
    for (int t = 0; t < NTH; t++) {
        pthread_join(th[t], NULL);
        for (size_t i = 0; i < (size_t)H * H; i++) Gm[i] += jobs[t].G[i];
        free(jobs[t].G);
    }
    for (int i = 0; i < H; i++) // symmetrise from upper triangle (rows were accumulated from column i&~7)
        for (int k = 0; k < i; k++) Gm[(size_t)i * H + k] = Gm[(size_t)k * H + i];
    fprintf(stderr, "gram %.1fs\n", ik_time() - t0);
    // subspace iteration
    float *Q = ik_malloc(sizeof(float) * H * R), *Y = ik_malloc(sizeof(float) * H * R);
    uint64_t s = 1;
    for (size_t i = 0; i < (size_t)H * R; i++) {
        s = s * 6364136223846793005ULL + 1442695040888963407ULL;
        Q[i] = (float)((int)(s >> 40) % 2001 - 1000);
    }
    orthonormalize(Q, R);
    for (int it = 0; it < 12; it++) {
        sym_mul(Gm, Q, Y, R);
        memcpy(Q, Y, sizeof(float) * H * R);
        orthonormalize(Q, R);
    }
    fprintf(stderr, "subspace %.1fs\n", ik_time() - t0);
    // per-row residual norms ||(I-P) w_v||
    float *rn = ik_malloc(sizeof(float) * V);
    float *w = ik_malloc(sizeof(float) * H);
    for (int v = 0; v < V; v++) {
        ik_dequantize_row(m.lm_head.type, ik_mat_row(&m.lm_head, v), w, H);
        double n2 = 0, p2 = 0;
        for (int i = 0; i < H; i++) n2 += (double)w[i] * w[i];
        for (int c = 0; c < R; c++) {
            double d = 0;
            for (int i = 0; i < H; i++) d += (double)w[i] * Q[(size_t)c * H + i];
            p2 += d * d;
        }
        rn[v] = (float)sqrt(fmax(0, n2 - p2));
    }
    fprintf(stderr, "row residuals %.1fs\n", ik_time() - t0);
    // hidden states from real text
    ik_tokenizer *tok = ik_tok_load_blob(m.tok_blob, m.tok_blob_size);
    FILE *f = fopen(argv[2], "rb");
    char *text = ik_calloc(1 << 20);
    size_t L = fread(text, 1, (1 << 20) - 1, f);
    fclose(f);
    int *ids = malloc(sizeof(int) * (L + 16));
    int n = IK_MIN(ik_tok_encode(tok, text, 0, ids, (int)L + 16), NT);
    ik_pool *pool = ik_pool_create(4);
    ik_state *st = ik_state_create(&m, pool, n + 16);
    float *hid = ik_malloc(sizeof(float) * H * IK_MAX_VERIFY);
    double sum_frac = 0, max_frac = 0;
    long tot_cand = 0, max_cand = 0, tot_rank = 0, max_rank = 0;
    int cnt = 0;
    float *proxy = ik_malloc(sizeof(float) * V);
    float *z = ik_malloc(sizeof(float) * R);
    for (int i = 0; i < n; i += IK_MAX_VERIFY) {
        int b = IK_MIN(IK_MAX_VERIFY, n - i);
        const float *lg = ik_forward(st, ids + i, b, IK_FWD_ALL_LOGITS, hid);
        for (int jx = 0; jx < b; jx++) {
            const float *h = hid + (size_t)jx * H;
            const float *ex = lg + (size_t)jx * V;
            double hn2 = 0, zp2 = 0;
            for (int k = 0; k < H; k++) hn2 += (double)h[k] * h[k];
            for (int c = 0; c < R; c++) {
                double d = 0;
                for (int k = 0; k < H; k++) d += (double)h[k] * Q[(size_t)c * H + k];
                z[c] = (float)d;
                zp2 += d * d;
            }
            double hres = sqrt(fmax(0, hn2 - zp2));
            double frac = hres / sqrt(hn2);
            sum_frac += frac;
            max_frac = fmax(max_frac, frac);
            // proxy logits: exact - (I-P) part  ==  w.Pz ; compute as exact - true residual is not
            // available, so compute w.(Q z) directly from dequantised rows (probe only)
            float hp[8192];
            for (int k = 0; k < H; k++) {
                double a = 0;
                for (int c = 0; c < R; c++) a += (double)Q[(size_t)c * H + k] * z[c];
                hp[k] = (float)a;
            }
            for (int v = 0; v < V; v++) {
                ik_dequantize_row(m.lm_head.type, ik_mat_row(&m.lm_head, v), w, H);
                double a = 0;
                for (int k = 0; k < H; k++) a += (double)w[k] * hp[k];
                proxy[v] = (float)a;
            }
            // T = 20th largest exact logit
            float top[20];
            for (int k = 0; k < 20; k++) top[k] = -INFINITY;
            for (int v = 0; v < V; v++)
                if (ex[v] > top[19]) {
                    int k = 19;
                    while (k > 0 && top[k - 1] < ex[v]) {
                        top[k] = top[k - 1];
                        k--;
                    }
                    top[k] = ex[v];
                }
            float T = top[19];
            long cand = 0;
            for (int v = 0; v < V; v++)
                if (proxy[v] + rn[v] * hres * 1.02 + 0.05 >= T) cand++;
            // worst proxy rank of the exact top-20
            long worst = 0;
            for (int v = 0; v < V; v++)
                if (ex[v] >= T) {
                    long rank = 0;
                    for (int u = 0; u < V; u++) rank += proxy[u] > proxy[v];
                    worst = IK_MAX(worst, rank);
                }
            tot_cand += cand;
            max_cand = IK_MAX(max_cand, cand);
            tot_rank += worst;
            max_rank = IK_MAX(max_rank, worst);
            cnt++;
            fprintf(stderr, "\rpos %d: |(I-P)h|/|h| %.3f, provable candidates %ld, worst proxy rank of top-20 %ld   ", cnt,
                    frac, cand, worst);
        }
    }
    printf("\nrank %d over %d positions: residual frac mean %.3f max %.3f | provable candidates mean %.0f max %ld | "
           "worst rank of true top-20: mean %.0f max %ld\n",
           R, cnt, sum_frac / cnt, max_frac, (double)tot_cand / cnt, max_cand, (double)tot_rank / cnt, max_rank);
    return 0;
}

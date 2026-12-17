#include "sampler.h"
#include "common.h"

void ik_sampler_init(ik_sampler *s, float temp, int top_k, float top_p, uint64_t seed) {
    memset(s, 0, sizeof(*s));
    s->temp = temp;
    s->top_k = top_k;
    s->top_p = top_p;
    s->rng = seed ? seed : 0x9E3779B97F4A7C15ULL;
}

static uint64_t xorshift(uint64_t *s) {
    uint64_t x = *s;
    x ^= x >> 12;
    x ^= x << 25;
    x ^= x >> 27;
    *s = x;
    return x * 0x2545F4914F6CDD1DULL;
}

float ik_rand01(ik_sampler *s) { return (float)((xorshift(&s->rng) >> 40) * (1.0 / 16777216.0)); }

int ik_argmax(const float *x, int n) {
    int best = 0;
    __m256 vb = _mm256_set1_ps(-INFINITY);
    int i = 0;
    for (; i + 8 <= n; i += 8) vb = _mm256_max_ps(vb, _mm256_loadu_ps(x + i));
    float mx = ik_hmax_ps(vb);
    for (; i < n; i++) mx = fmaxf(mx, x[i]);
    for (i = 0; i < n; i++)
        if (x[i] == mx) {
            best = i;
            break;
        }
    return best;
}

// min-heap helpers for top-k selection
static void heap_sift_down(float *v, int *id, int n, int i) {
    for (;;) {
        int l = 2 * i + 1, r = l + 1, m = i;
        if (l < n && v[l] < v[m]) m = l;
        if (r < n && v[r] < v[m]) m = r;
        if (m == i) return;
        float tv = v[i]; v[i] = v[m]; v[m] = tv;
        int ti = id[i]; id[i] = id[m]; id[m] = ti;
        i = m;
    }
}

void ik_build_dist(const ik_sampler *s, const float *logits, int n, ik_dist *d) {
    if (s->temp <= 0) {
        d->n = 1;
        d->ids[0] = ik_argmax(logits, n);
        d->p[0] = 1.0f;
        return;
    }
    int k = s->top_k > 0 ? IK_MIN(s->top_k, IK_DIST_MAX) : IK_DIST_MAX;
    k = IK_MIN(k, n);
    // select top-k via min-heap
    float *hv = d->p;
    int *hi = d->ids;
    for (int i = 0; i < k; i++) {
        hv[i] = logits[i];
        hi[i] = i;
    }
    for (int i = k / 2 - 1; i >= 0; i--) heap_sift_down(hv, hi, k, i);
    for (int i = k; i < n; i++) {
        if (logits[i] > hv[0]) {
            hv[0] = logits[i];
            hi[0] = i;
            heap_sift_down(hv, hi, k, 0);
        }
    }
    // heap sort descending: repeatedly extract min to the end
    for (int end = k - 1; end > 0; end--) {
        float tv = hv[0]; hv[0] = hv[end]; hv[end] = tv;
        int ti = hi[0]; hi[0] = hi[end]; hi[end] = ti;
        heap_sift_down(hv, hi, end, 0);
    }
    // now descending order
    float mx = hv[0];
    float inv_t = 1.0f / s->temp;
    double sum = 0;
    for (int i = 0; i < k; i++) {
        hv[i] = expf((hv[i] - mx) * inv_t);
        sum += hv[i];
    }
    int m = k;
    double cum = 0;
    for (int i = 0; i < k; i++) {
        hv[i] = (float)(hv[i] / sum);
    }
    if (s->min_p > 0) {
        float thr = hv[0] * s->min_p;
        for (int i = 1; i < m; i++)
            if (hv[i] < thr) {
                m = i;
                break;
            }
    }
    if (s->top_p < 1.0f) {
        for (int i = 0; i < m; i++) {
            cum += hv[i];
            if (cum >= s->top_p) {
                m = i + 1;
                break;
            }
        }
    }
    sum = 0;
    for (int i = 0; i < m; i++) sum += hv[i];
    for (int i = 0; i < m; i++) hv[i] = (float)(hv[i] / sum);
    d->n = m;
}

int ik_dist_sample(ik_sampler *s, const ik_dist *d) {
    if (d->n == 1) return d->ids[0];
    float r = ik_rand01(s), c = 0;
    for (int i = 0; i < d->n; i++) {
        c += d->p[i];
        if (r < c) return d->ids[i];
    }
    return d->ids[d->n - 1];
}

float ik_dist_prob(const ik_dist *d, int id) {
    for (int i = 0; i < d->n; i++)
        if (d->ids[i] == id) return d->p[i];
    return 0.0f;
}

int ik_sample_residual(ik_sampler *s, const ik_dist *p, const ik_dist *q) {
    static __thread float r[IK_DIST_MAX];
    double sum = 0;
    for (int i = 0; i < p->n; i++) {
        float v = p->p[i] - ik_dist_prob(q, p->ids[i]);
        r[i] = v > 0 ? v : 0;
        sum += r[i];
    }
    if (sum <= 0) return ik_dist_sample(s, p);
    float u = (float)(ik_rand01(s) * sum), c = 0;
    for (int i = 0; i < p->n; i++) {
        c += r[i];
        if (u < c) return p->ids[i];
    }
    return p->ids[p->n - 1];
}

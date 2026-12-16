// Token sampling (greedy / temperature / top-k / top-p / min-p) and the
// sparse distributions needed for speculative sampling.
#pragma once
#include <stdint.h>

#define IK_DIST_MAX 4096

typedef struct {
    float temp;      // <= 0 -> greedy
    int top_k;       // 0 -> IK_DIST_MAX
    float top_p;     // 1 -> off
    float min_p;     // 0 -> off
    float presence_penalty;
    uint64_t rng;
} ik_sampler;

typedef struct {
    int n;
    int ids[IK_DIST_MAX];
    float p[IK_DIST_MAX]; // normalised probabilities, sorted descending
} ik_dist;

void ik_sampler_init(ik_sampler *s, float temp, int top_k, float top_p, uint64_t seed);
int ik_argmax(const float *logits, int n);
// Build the processed distribution over logits[0..n).
void ik_build_dist(const ik_sampler *s, const float *logits, int n, ik_dist *d);
int ik_dist_sample(ik_sampler *s, const ik_dist *d);
float ik_dist_prob(const ik_dist *d, int id);
float ik_rand01(ik_sampler *s);
// Sample from normalised max(0, p - q).
int ik_sample_residual(ik_sampler *s, const ik_dist *p, const ik_dist *q);

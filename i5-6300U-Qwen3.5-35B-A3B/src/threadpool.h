// Persistent spinning thread pool with fork/join semantics.
#pragma once
#include <stdatomic.h>

typedef void (*ik_task_fn)(void *ctx, int ith, int nth);

typedef struct ik_pool ik_pool;

ik_pool *ik_pool_create(int nthreads);
void ik_pool_destroy(ik_pool *p);
int ik_pool_size(const ik_pool *p);
// Run fn(ctx, ith, nth) on every thread (the caller is thread 0) and wait.
void ik_pool_run(ik_pool *p, ik_task_fn fn, void *ctx);
// Let idle workers block instead of spinning (e.g. while waiting for user input).
void ik_pool_sleep(ik_pool *p);

// Shared work counter helper for dynamic scheduling inside a task.
typedef struct {
    _Alignas(64) atomic_int next;
} ik_counter;

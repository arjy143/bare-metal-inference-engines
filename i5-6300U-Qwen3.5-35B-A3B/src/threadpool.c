#define _GNU_SOURCE
#include "threadpool.h"
#include "common.h"
#include <linux/futex.h>
#include <pthread.h>
#include <sched.h>
#include <sys/syscall.h>
#include <unistd.h>

static void futex_wait(atomic_uint *addr, unsigned val) {
    syscall(SYS_futex, (unsigned *)addr, FUTEX_WAIT_PRIVATE, val, NULL, NULL, 0);
}
static void futex_wake_all(atomic_uint *addr) { syscall(SYS_futex, (unsigned *)addr, FUTEX_WAKE_PRIVATE, 0x7fffffff, NULL, NULL, 0); }

// Fork/join pool robust to preemption: all tasks distribute work through
// atomic counters, so the caller never waits for a worker that has not
// started. Protocol:
//   gen even  -> a task is open;   gen odd -> closed
//   worker: sees open gen g, increments `active`, re-checks gen == g, runs.
//   caller: runs the task itself, closes the generation, waits active == 0.
// spin accounting (diagnostics): cycles spent waiting vs total
_Atomic uint64_t ik_pool_spin_cycles, ik_pool_work_cycles, ik_pool_run_cycles, ik_pool_runs;
// per-task attribution of idle time (diagnostics)
#define IK_PROF_FN 32
void *ik_pool_fn_ptr[IK_PROF_FN];
_Atomic uint64_t ik_pool_fn_idle[IK_PROF_FN], ik_pool_fn_time[IK_PROF_FN];
static int fn_slot(void *fn) {
    for (int i = 0; i < IK_PROF_FN; i++) {
        if (ik_pool_fn_ptr[i] == fn) return i;
        if (!ik_pool_fn_ptr[i]) { ik_pool_fn_ptr[i] = fn; return i; }
    }
    return IK_PROF_FN - 1;
}

struct ik_pool {
    int n;
    pthread_t *threads;
    _Alignas(64) atomic_uint gen;
    _Alignas(64) atomic_int active;
    _Alignas(64) ik_task_fn fn;
    void *ctx;
    atomic_int quit;
    atomic_int sleeping;
    _Alignas(64) atomic_int nfutex; // workers blocked in futex_wait on gen
    uint64_t spin_limit;             // TSC cycles to spin before blocking (0 = never block)
    pthread_mutex_t mu;
    pthread_cond_t cv;
};

typedef struct {
    ik_pool *p;
    int ith;
} worker_arg;

static void *worker(void *arg) {
    worker_arg *wa = arg;
    ik_pool *p = wa->p;
    int ith = wa->ith;
    free(wa);
    unsigned seen = atomic_load_explicit(&p->gen, memory_order_acquire);
    for (;;) {
        unsigned g;
        int spins = 0;
        uint64_t s0 = __rdtsc();
        for (;;) {
            g = atomic_load_explicit(&p->gen, memory_order_acquire);
            if (g != seen && (g & 1) == 0) break;
            if (atomic_load_explicit(&p->quit, memory_order_relaxed)) return NULL;
            _mm_pause();
            if (p->spin_limit && (spins & 63) == 0 && __rdtsc() - s0 > p->spin_limit) {
                // idle for a while: block instead of burning power the busy cores could use
                atomic_fetch_add(&p->nfutex, 1);
                if (atomic_load(&p->gen) == g) futex_wait(&p->gen, g);
                atomic_fetch_sub(&p->nfutex, 1);
                s0 = __rdtsc();
                continue;
            }
            if (++spins > (1 << 14) && atomic_load_explicit(&p->sleeping, memory_order_relaxed)) {
                pthread_mutex_lock(&p->mu);
                while (atomic_load(&p->sleeping) && !atomic_load(&p->quit)) pthread_cond_wait(&p->cv, &p->mu);
                pthread_mutex_unlock(&p->mu);
                spins = 0;
            }
        }
        seen = g;
        if (atomic_load(&p->quit)) return NULL;
        uint64_t s1 = __rdtsc();
        atomic_fetch_add_explicit(&p->active, 1, memory_order_acq_rel);
        void *fnp = (void *)p->fn;
        if (atomic_load_explicit(&p->gen, memory_order_acquire) == g) p->fn(p->ctx, ith, p->n);
        uint64_t s1b = __rdtsc();
        int fs = fn_slot(fnp);
        // idle from finishing this task until the pool closes it (tail imbalance)
        while (atomic_load_explicit(&p->gen, memory_order_acquire) == g) _mm_pause();
        atomic_fetch_add_explicit(&ik_pool_fn_idle[fs], __rdtsc() - s1b, memory_order_relaxed);
        atomic_fetch_sub_explicit(&p->active, 1, memory_order_release);
        uint64_t s2 = __rdtsc();
        atomic_fetch_add_explicit(&ik_pool_spin_cycles, s1 - s0, memory_order_relaxed);
        atomic_fetch_add_explicit(&ik_pool_work_cycles, s2 - s1, memory_order_relaxed);
    }
}

ik_pool *ik_pool_create(int nthreads) {
    if (nthreads < 1) nthreads = 1;
    ik_pool *p = ik_calloc(sizeof(ik_pool));
    p->n = nthreads;
    p->threads = ik_calloc(sizeof(pthread_t) * nthreads);
    pthread_mutex_init(&p->mu, NULL);
    pthread_cond_init(&p->cv, NULL);
    atomic_store(&p->gen, 1);
    const char *sl = getenv("IK_SPIN_US");
    p->spin_limit = (uint64_t)((sl ? atof(sl) : 30.0) * 2400.0); // TSC runs at ~2.4 GHz
    for (int i = 1; i < nthreads; i++) {
        worker_arg *wa = malloc(sizeof(worker_arg));
        wa->p = p;
        wa->ith = i;
        pthread_create(&p->threads[i], NULL, worker, wa);
    }
    return p;
}

void ik_pool_destroy(ik_pool *p) {
    if (!p) return;
    atomic_store(&p->quit, 1);
    atomic_fetch_add(&p->gen, 2);
    futex_wake_all(&p->gen);
    pthread_mutex_lock(&p->mu);
    atomic_store(&p->sleeping, 0);
    pthread_cond_broadcast(&p->cv);
    pthread_mutex_unlock(&p->mu);
    for (int i = 1; i < p->n; i++) pthread_join(p->threads[i], NULL);
    free(p->threads);
    free(p);
}

int ik_pool_size(const ik_pool *p) { return p->n; }

void ik_pool_sleep(ik_pool *p) { atomic_store(&p->sleeping, 1); }

void ik_pool_run(ik_pool *p, ik_task_fn fn, void *ctx) {
    if (p->n == 1) {
        fn(ctx, 0, 1);
        return;
    }
    if (atomic_load_explicit(&p->sleeping, memory_order_relaxed)) {
        pthread_mutex_lock(&p->mu);
        atomic_store(&p->sleeping, 0);
        pthread_cond_broadcast(&p->cv);
        pthread_mutex_unlock(&p->mu);
    }
    uint64_t r0 = __rdtsc();
    p->fn = fn;
    p->ctx = ctx;
    unsigned g = atomic_load_explicit(&p->gen, memory_order_relaxed) + 1; // odd -> even: open
    atomic_store_explicit(&p->gen, g, memory_order_seq_cst);
    if (atomic_load(&p->nfutex) > 0) futex_wake_all(&p->gen);
    fn(ctx, 0, p->n);
    atomic_store_explicit(&p->gen, g + 1, memory_order_seq_cst); // close
    while (atomic_load_explicit(&p->active, memory_order_acquire) != 0) _mm_pause();
    atomic_fetch_add_explicit(&ik_pool_run_cycles, __rdtsc() - r0, memory_order_relaxed);
    atomic_fetch_add_explicit(&ik_pool_fn_time[fn_slot((void *)fn)], __rdtsc() - r0, memory_order_relaxed);
    atomic_fetch_add_explicit(&ik_pool_runs, 1, memory_order_relaxed);
}

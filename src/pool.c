#include "q4e_pool.h"

#include <pthread.h>
#include <pthread/qos.h>
#include <stdatomic.h>
#include <stdlib.h>

#define SPIN_COUNT (1 << 17)

typedef struct {
    q4e_pool * pool;
    int        index;
} worker_arg;

struct q4e_pool {
    int          n_workers;
    pthread_t *  threads;
    worker_arg * args;

    // one run: set by the caller before generation changes
    q4e_task_fn fn;
    void *      ctx;
    int         n;
    int         chunk;
    atomic_int  next;
    atomic_int  pending; // workers that did not finish the run yet

    atomic_ullong   generation;
    atomic_int      n_sleeping;
    atomic_bool     stop;
    pthread_mutex_t mutex;
    pthread_cond_t  cond;
};

static void work(q4e_pool * p, int thread) {
    for (;;) {
        int begin = atomic_fetch_add(&p->next, p->chunk);
        if (begin >= p->n) {
            break;
        }
        int end = begin + p->chunk < p->n ? begin + p->chunk : p->n;
        p->fn(p->ctx, begin, end, thread);
    }
}

static void * worker(void * varg) {
    worker_arg * arg  = varg;
    q4e_pool *   p    = arg->pool;
    uint64_t     seen = 0;
    // keep the workers on the performance cores
    pthread_set_qos_class_self_np(QOS_CLASS_USER_INTERACTIVE, 0);
    for (;;) {
        int      spin = 0;
        uint64_t g;
        while ((g = atomic_load(&p->generation)) == seen) {
            if (atomic_load(&p->stop)) {
                return NULL;
            }
            if (++spin < SPIN_COUNT) {
                __asm__ volatile("yield");
                continue;
            }
            pthread_mutex_lock(&p->mutex);
            atomic_fetch_add(&p->n_sleeping, 1);
            while (atomic_load(&p->generation) == seen && !atomic_load(&p->stop)) {
                pthread_cond_wait(&p->cond, &p->mutex);
            }
            atomic_fetch_sub(&p->n_sleeping, 1);
            pthread_mutex_unlock(&p->mutex);
        }
        seen = g;
        work(p, arg->index);
        atomic_fetch_sub(&p->pending, 1);
    }
}

static void wake(q4e_pool * p) {
    if (atomic_load(&p->n_sleeping) > 0) {
        pthread_mutex_lock(&p->mutex);
        pthread_cond_broadcast(&p->cond);
        pthread_mutex_unlock(&p->mutex);
    }
}

q4e_pool * q4e_pool_create(int n_threads) {
    q4e_pool * p = calloc(1, sizeof(*p));
    if (!p) {
        return NULL;
    }
    pthread_mutex_init(&p->mutex, NULL);
    pthread_cond_init(&p->cond, NULL);
    int n = n_threads > 1 ? n_threads - 1 : 0;
    p->threads = calloc((size_t) (n ? n : 1), sizeof(pthread_t));
    p->args    = calloc((size_t) (n ? n : 1), sizeof(worker_arg));
    if (!p->threads || !p->args) {
        q4e_pool_free(p);
        return NULL;
    }
    for (int i = 0; i < n; i++) {
        p->args[p->n_workers] = (worker_arg) { p, p->n_workers + 1 };
        if (pthread_create(&p->threads[p->n_workers], NULL, worker, &p->args[p->n_workers]) == 0) {
            p->n_workers++;
        }
    }
    return p;
}

void q4e_pool_free(q4e_pool * p) {
    if (!p) {
        return;
    }
    atomic_store(&p->stop, true);
    pthread_mutex_lock(&p->mutex);
    pthread_cond_broadcast(&p->cond);
    pthread_mutex_unlock(&p->mutex);
    for (int i = 0; i < p->n_workers; i++) {
        pthread_join(p->threads[i], NULL);
    }
    free(p->threads);
    free(p->args);
    pthread_mutex_destroy(&p->mutex);
    pthread_cond_destroy(&p->cond);
    free(p);
}

int q4e_pool_n_threads(const q4e_pool * p) {
    return p->n_workers + 1;
}

void q4e_pool_run(q4e_pool * p, int n, int chunk, q4e_task_fn fn, void * ctx) {
    if (n <= 0) {
        return;
    }
    if (chunk < 1) {
        chunk = 1;
    }
    if (p->n_workers == 0 || n <= chunk) {
        fn(ctx, 0, n, 0);
        return;
    }
    p->fn    = fn;
    p->ctx   = ctx;
    p->n     = n;
    p->chunk = chunk;
    atomic_store(&p->next, 0);
    atomic_store(&p->pending, p->n_workers);
    atomic_fetch_add(&p->generation, 1);
    wake(p);
    work(p, 0);
    // every worker must see this run before the next one starts
    while (atomic_load(&p->pending) > 0) {
        __asm__ volatile("yield");
    }
}

typedef struct {
    uint32_t       type;
    const void *   w;
    int            n_cols;
    const float *  x;
    const q4e_xq * xq;
    float *        y;
    atomic_bool    failed;
} matvec_ctx;

static void matvec_task(void * vctx, int begin, int end, int thread) {
    (void) thread;
    matvec_ctx * c = vctx;
    if (!q4e_matvec(c->type, c->w, c->n_cols, begin, end, c->x, c->xq, c->y)) {
        atomic_store(&c->failed, true);
    }
}

bool q4e_matvec_mt(q4e_pool * p, uint32_t type, const void * w, int n_cols, int n_rows, const float * x, const q4e_xq * xq, float * y) {
    matvec_ctx c = { type, w, n_cols, x, xq, y, false };
    // several chunks per thread, so that a thread on a slow core does not hold the others
    int chunk = n_rows / (q4e_pool_n_threads(p) * 4);
    q4e_pool_run(p, n_rows, chunk < 16 ? 16 : chunk, matvec_task, &c);
    return !atomic_load(&c.failed);
}

typedef struct {
    uint32_t               type;
    const void *           w;
    int                    n_cols;
    int                    n_in;
    const float * const *  x;
    const q4e_xq * const * xq;
    float * const *        y;
    atomic_bool            failed;
} matmul_ctx;

static void matmul_task(void * vctx, int begin, int end, int thread) {
    (void) thread;
    matmul_ctx * c = vctx;
    if (!q4e_matmul(c->type, c->w, c->n_cols, begin, end, c->n_in, c->x, c->xq, c->y)) {
        atomic_store(&c->failed, true);
    }
}

bool q4e_matmul_mt(q4e_pool * p, uint32_t type, const void * w, int n_cols, int n_rows, int n_in, const float * const * x, const q4e_xq * const * xq,
                   float * const * y) {
    matmul_ctx c = { type, w, n_cols, n_in, x, xq, y, false };
    // more inputs per row: smaller chunks keep the threads balanced
    int chunk = n_rows / (q4e_pool_n_threads(p) * 4);
    int min   = n_in >= 8 ? 2 : 16;
    q4e_pool_run(p, n_rows, chunk < min ? min : chunk, matmul_task, &c);
    return !atomic_load(&c.failed);
}

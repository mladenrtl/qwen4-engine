#pragma once

#include "q4e_kernels.h"

// work on items [begin, end); thread is 0 for the caller and 1.. for the workers
typedef void (*q4e_task_fn)(void * ctx, int begin, int end, int thread);

typedef struct q4e_pool q4e_pool;

// n_threads counts the caller; the workers spin for a short time between runs, then sleep
q4e_pool * q4e_pool_create(int n_threads);
void       q4e_pool_free(q4e_pool * p);
int        q4e_pool_n_threads(const q4e_pool * p);

// calls fn over n items in chunks, on all threads; returns when all items are done
void q4e_pool_run(q4e_pool * p, int n, int chunk, q4e_task_fn fn, void * ctx);

// q4e_matvec over all rows, split over the threads
bool q4e_matvec_mt(q4e_pool * p, uint32_t type, const void * w, int n_cols, int n_rows, const float * x, const q4e_xq * xq, float * y);

// q4e_matmul over all rows, split over the threads
bool q4e_matmul_mt(q4e_pool * p, uint32_t type, const void * w, int n_cols, int n_rows, int n_in, const float * const * x, const q4e_xq * const * xq,
                   float * const * y);

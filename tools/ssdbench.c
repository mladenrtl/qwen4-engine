// random-read benchmark with F_NOCACHE: reads blocks of a given size at random aligned offsets
// usage: ssdbench FILE [block_kib=1856] [threads=4] [reads_per_thread=400] [skew_bytes=0]
// skew_bytes moves every offset off the 16 KiB grid, like tensors in a GGUF file
#include <fcntl.h>
#include <pthread.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <sys/stat.h>
#include <time.h>
#include <unistd.h>

#define ALIGN 16384

typedef struct {
    const char * path;
    off_t        file_size;
    size_t       block;
    int          n_reads;
    off_t        skew;
    uint64_t     seed;
    uint64_t     bytes;
    double       max_ms;
} job_t;

static double now_ms(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return ts.tv_sec * 1e3 + ts.tv_nsec / 1e6;
}

static uint64_t rng(uint64_t * s) {
    *s ^= *s << 13;
    *s ^= *s >> 7;
    *s ^= *s << 17;
    return *s;
}

static void * worker(void * arg) {
    job_t * j = arg;
    int fd = open(j->path, O_RDONLY);
    if (fd < 0 || fcntl(fd, F_NOCACHE, 1) != 0) {
        perror("open");
        return NULL;
    }
    void * buf;
    if (posix_memalign(&buf, ALIGN, j->block) != 0) {
        return NULL;
    }
    uint64_t n_slots = (uint64_t) (j->file_size - j->block - ALIGN) / ALIGN;
    for (int i = 0; i < j->n_reads; i++) {
        off_t   off = (off_t) (rng(&j->seed) % n_slots) * ALIGN + j->skew;
        double  t0  = now_ms();
        ssize_t r   = pread(fd, buf, j->block, off);
        double  dt  = now_ms() - t0;
        if (r != (ssize_t) j->block) {
            perror("pread");
            break;
        }
        j->bytes += (uint64_t) r;
        if (dt > j->max_ms) {
            j->max_ms = dt;
        }
    }
    free(buf);
    close(fd);
    return NULL;
}

int main(int argc, char ** argv) {
    if (argc < 2) {
        fprintf(stderr, "usage: %s FILE [block_kib] [threads] [reads_per_thread]\n", argv[0]);
        return 1;
    }
    size_t block     = (size_t) (argc > 2 ? atol(argv[2]) : 1856) * 1024;
    int    n_threads = argc > 3 ? atoi(argv[3]) : 4;
    int    n_reads   = argc > 4 ? atoi(argv[4]) : 400;
    off_t  skew      = argc > 5 ? atol(argv[5]) % ALIGN : 0;
    block = (block + ALIGN - 1) / ALIGN * ALIGN;

    struct stat st;
    if (stat(argv[1], &st) != 0 || n_threads < 1 || n_threads > 64 || (off_t) block + ALIGN >= st.st_size) {
        fprintf(stderr, "bad arguments\n");
        return 1;
    }

    pthread_t th[64];
    job_t     jobs[64];
    double    t0 = now_ms();
    for (int i = 0; i < n_threads; i++) {
        jobs[i] = (job_t) { argv[1], st.st_size, block, n_reads, skew, 0x9E3779B97F4A7C15ull * (uint64_t) (i + 1) + (uint64_t) t0, 0, 0 };
        pthread_create(&th[i], NULL, worker, &jobs[i]);
    }
    uint64_t bytes  = 0;
    double   max_ms = 0;
    for (int i = 0; i < n_threads; i++) {
        pthread_join(th[i], NULL);
        bytes += jobs[i].bytes;
        if (jobs[i].max_ms > max_ms) {
            max_ms = jobs[i].max_ms;
        }
    }
    double sec    = (now_ms() - t0) / 1e3;
    double blocks = (double) bytes / (double) block;
    printf("block %zu KiB  skew %lld  threads %d  %.0f MiB/s  %.0f blocks/s  avg %.2f ms/block/thread  max %.1f ms\n",
           block / 1024, (long long) skew, n_threads, bytes / 1048576.0 / sec, blocks / sec, sec * 1e3 * n_threads / blocks, max_ms);
    return 0;
}

// checks q4e_ctx_write / q4e_ctx_read: a sequence resumed from a saved state gives exactly the logits of the
// sequence that never stopped
// usage: test-snapshot MODEL.gguf TEXT_FILE [n_tokens=1200] [split=803] [--no-gpu]
#include "q4e_cache.h"
#include "q4e_ctx.h"
#include "q4e_tokenizer.h"

#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include <time.h>
#include <unistd.h>

static double now_s(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double) ts.tv_sec + ts.tv_nsec * 1e-9;
}

static int fails = 0;

static void check(bool ok, const char * what) {
    printf("%s  %s\n", ok ? "ok   " : "FAIL ", what);
    fails += !ok;
}

int main(int argc, char ** argv) {
    bool gpu = true;
    if (argc > 1 && strcmp(argv[argc - 1], "--no-gpu") == 0) {
        gpu = false;
        argc--;
    }
    if (argc < 3) {
        fprintf(stderr, "usage: %s MODEL.gguf TEXT_FILE [n_tokens=1200] [split=803] [--no-gpu]\n", argv[0]);
        return 1;
    }
    const int n_want = argc > 3 ? atoi(argv[3]) : 1200;
    const int split  = argc > 4 ? atoi(argv[4]) : 803; // not a multiple of the chunk or the key block size

    FILE * f = fopen(argv[2], "rb");
    if (!f) {
        fprintf(stderr, "cannot open %s\n", argv[2]);
        return 1;
    }
    fseek(f, 0, SEEK_END);
    const long len = ftell(f);
    fseek(f, 0, SEEK_SET);
    char * text = malloc((size_t) len + 1);
    if (fread(text, 1, (size_t) len, f) != (size_t) len) {
        return 1;
    }
    fclose(f);

    q4e_params     mp = q4e_params_default();
    q4e_ctx_params cp = q4e_ctx_params_default();
    mp.runtime_reserve = q4e_reserve_for_ctx(cp.n_ctx);
    mp.gpu             = gpu;
    char        err[256] = { 0 };
    q4e_model * m = q4e_model_open(argv[1], NULL, &mp, err, sizeof(err));
    q4e_ctx *   c = m ? q4e_ctx_create(m, &cp, err, sizeof(err)) : NULL;
    if (!c) {
        fprintf(stderr, "%s\n", err);
        return 1;
    }
    q4e_tokenizer * tok = q4e_tokenizer_create(m->gguf, err, sizeof(err));
    const int       n_all = tok ? q4e_tokenize(tok, text, (size_t) len, true, NULL, 0) : 0;
    int32_t *       ids   = malloc(sizeof(int32_t) * (size_t) (n_all > 0 ? n_all : 1));
    if (n_all <= 0 || q4e_tokenize(tok, text, (size_t) len, true, ids, n_all) != n_all) {
        fprintf(stderr, "cannot tokenize %s\n", argv[2]);
        return 1;
    }
    const int n = n_all < n_want ? n_all : n_want;
    if (split <= 0 || split >= n) {
        fprintf(stderr, "split must be inside the %d tokens\n", n);
        return 1;
    }
    const int nv = q4e_n_vocab(c);
    printf("%d tokens, state saved after %d\n", n, split);

    // the sequence that never stops, with the state written on the way
    char path[] = "/tmp/q4e-test-snapshot-XXXXXX";
    int  fd     = mkstemp(path);
    FILE * sf   = fd >= 0 ? fdopen(fd, "w+b") : NULL;
    if (!sf) {
        fprintf(stderr, "cannot create a temporary file\n");
        return 1;
    }
    check(q4e_eval_batch(c, ids, split), "evaluate the first part");
    double t0 = now_s();
    check(q4e_ctx_write(c, sf), "write the state");
    const double t_write = now_s() - t0;
    struct stat st;
    fstat(fileno(sf), &st);
    check(q4e_eval_batch(c, ids + split, n - split), "evaluate the rest");
    float * a = malloc(sizeof(float) * (size_t) nv);
    memcpy(a, q4e_logits(c), sizeof(float) * (size_t) nv);

    // resumed from the file in a context that evaluated something else meanwhile
    q4e_ctx_reset(c);
    check(q4e_eval_batch(c, ids + 100, 40), "evaluate other tokens");
    rewind(sf);
    t0 = now_s();
    check(q4e_ctx_read(c, sf), "read the state");
    const double t_read = now_s() - t0;
    check(q4e_n_past(c) == split && memcmp(q4e_ctx_tokens(c), ids, sizeof(int32_t) * (size_t) split) == 0, "the state holds the first part");
    check(q4e_eval_batch(c, ids + split, n - split), "evaluate the rest again");
    const float * b    = q4e_logits(c);
    float         diff = 0;
    for (int i = 0; i < nv; i++) {
        diff = fmaxf(diff, fabsf(a[i] - b[i]));
    }
    check(memcmp(a, b, sizeof(float) * (size_t) nv) == 0, "the same logits, bit for bit");
    printf("      largest logit difference %g; state %.1f MiB, written in %.2f s, read in %.2f s\n", diff, st.st_size / 1048576.0, t_write, t_read);

    // the chunk split changes the numbers a little: with a GPU, chunks of 64 tokens or more run there (half-precision inputs)
    // and smaller ones on the CPU, so a request resumed near its end (a short tail on the CPU) differs from the same prompt
    // read in one pass; the next token must agree and the distributions stay within the noise between implementations:
    // CPU only about 1e-4 nats, GPU then CPU about 0.1 (TASKS.md 4.2), below llama.cpp's own CPU vs Metal gap of 0.39 (3.3b)
    {
        q4e_ctx_reset(c);
        check(q4e_eval_batch(c, ids, n), "evaluate all tokens in one pass");
        float * full = malloc(sizeof(float) * (size_t) nv);
        memcpy(full, q4e_logits(c), sizeof(float) * (size_t) nv);
        q4e_ctx_reset(c);
        check(q4e_eval_batch(c, ids, n - 40) && q4e_eval_batch(c, ids + n - 40, 40), "evaluate them with a 40-token tail, as a resumed request");
        const float * tail = q4e_logits(c);
        int           af = 0, at = 0;
        double        mf = -INFINITY, mt = -INFINITY, sf_ = 0, st_ = 0, kl = 0;
        for (int i = 0; i < nv; i++) {
            af = full[i] > full[af] ? i : af;
            at = tail[i] > tail[at] ? i : at;
            mf = fmax(mf, full[i]);
            mt = fmax(mt, tail[i]);
        }
        for (int i = 0; i < nv; i++) {
            sf_ += exp(full[i] - mf);
            st_ += exp(tail[i] - mt);
        }
        for (int i = 0; i < nv; i++) {
            const double pf = exp(full[i] - mf) / sf_, pt = exp(tail[i] - mt) / st_;
            kl += pf > 0 ? pf * log(pf / (pt > 1e-30 ? pt : 1e-30)) : 0;
        }
        check(af == at && kl < (gpu ? 0.3 : 0.01), gpu ? "the same next token, and the distributions within KL 0.3" : "the same next token, and the distributions within KL 0.01");
        printf("      next token %d / %d, KL divergence %.5f nats\n", af, at, kl);
        memcpy(a, full, sizeof(float) * (size_t) nv); // kept for the check with new contexts below
        free(full);
    }

    // one flipped bit in the middle of the attention cache or the recurrent state is caught by the checksum
    const long mid = (long) st.st_size / 2;
    fseek(sf, mid, SEEK_SET);
    const int byte = fgetc(sf);
    fseek(sf, mid, SEEK_SET);
    fputc(byte ^ 1, sf);
    rewind(sf);
    check(!q4e_ctx_read(c, sf) && q4e_n_past(c) == 0, "a state with one flipped bit is refused");
    fseek(sf, mid, SEEK_SET);
    fputc(byte, sf);
    rewind(sf);
    check(q4e_ctx_read(c, sf) && q4e_n_past(c) == split, "the repaired state is read again");

    // a file with more after its end, or a damaged header, is refused too
    fseek(sf, 0, SEEK_END);
    fputc(0, sf);
    rewind(sf);
    check(!q4e_ctx_read(c, sf) && q4e_n_past(c) == 0, "a state with data after its end is refused");
    rewind(sf);
    fputc('X', sf);
    rewind(sf);
    check(!q4e_ctx_read(c, sf) && q4e_n_past(c) == 0, "a damaged header is refused");

    // contexts freed and created again reuse memory the GPU saw before: the same prompt must give the same logits
    bool same = true;
    for (int round = 0; round < 3 && same; round++) {
        q4e_ctx_free(c);
        c    = q4e_ctx_create(m, &cp, err, sizeof(err));
        same = c && q4e_eval_batch(c, ids, n) && memcmp(a, q4e_logits(c), sizeof(float) * (size_t) nv) == 0;
    }
    check(same, "3 new contexts, one after another, give the same logits bit for bit");

    // a disk error in the middle of a chunk fails the evaluation; work the GPU had started must not change what comes after
    if (c) {
        q4e_ctx_reset(c);
        q4e_cache_fail_next(m->cache);
        check(!q4e_eval_batch(c, ids, n), "a read error fails the evaluation");
        q4e_ctx_reset(c);
        check(q4e_eval_batch(c, ids, n) && memcmp(a, q4e_logits(c), sizeof(float) * (size_t) nv) == 0,
              "after it, the same prompt gives the same logits bit for bit");
    }

    fclose(sf);
    unlink(path);
    printf(fails ? "%d checks failed\n" : "all snapshot checks passed\n", fails);
    return fails ? 1 : 0;
}

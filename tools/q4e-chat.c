// chat with the model in the terminal
// usage: q4e-chat MODEL.gguf [-p PROMPT] [-s SYSTEM] [-n MAX_TOKENS] [--temp T] [--top-k K] [--top-p P] [--min-p P]
//                 [--presence X] [--seed N] [--greedy] [--think] [--limit GIB] [--ctx N] [--coarse] [--trace FILE]
// with -p it answers once and exits; without it, it reads one message per line until an empty line
#include "q4e_ctx.h"
#include "q4e_sample.h"
#include "q4e_tokenizer.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/resource.h>
#include <time.h>

static double now_s(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return ts.tv_sec + ts.tv_nsec / 1e9;
}

typedef struct {
    int32_t * ids;
    int       n;
    int       cap;
} tokens;

// appends the tokens of a text; special is false for text typed by the user, so that it cannot inject control tokens
static bool add_text(tokens * t, const q4e_tokenizer * tok, const char * text, bool special) {
    const size_t len = strlen(text);
    for (;;) {
        const int n = q4e_tokenize(tok, text, len, special, t->ids + t->n, t->cap - t->n);
        if (n < 0) {
            return false;
        }
        if (n <= t->cap - t->n) {
            t->n += n;
            return true;
        }
        t->cap = (t->n + n) * 2;
        t->ids = realloc(t->ids, sizeof(int32_t) * (size_t) t->cap);
        if (!t->ids) {
            return false;
        }
    }
}

int main(int argc, char ** argv) {
    if (argc < 2) {
        fprintf(stderr,
                "usage: %s MODEL.gguf [-p PROMPT] [-s SYSTEM] [-n MAX_TOKENS] [--temp T] [--top-k K] [--top-p P] [--min-p P]\n"
                "       [--presence X] [--seed N] [--greedy] [--think] [--limit GIB] [--ctx N] [--coarse] [--trace FILE]\n",
                argv[0]);
        return 1;
    }
    q4e_params        mp = q4e_params_default();
    q4e_ctx_params    cp = q4e_ctx_params_default();
    q4e_sample_params sp = q4e_sample_params_default();
    const char *      prompt = NULL, * system = NULL;
    int               n_predict = 1024;
    bool              think = false;
    cp.n_ctx = 8192;
    sp.seed  = (uint64_t) time(NULL);
    for (int i = 2; i < argc; i++) {
        const char * a    = argv[i];
        const char * v    = i + 1 < argc ? argv[i + 1] : NULL;
        bool         used = true;
        if (strcmp(a, "--greedy") == 0) {
            sp.temp = 0;
            continue;
        } else if (strcmp(a, "--think") == 0) {
            think = true;
            continue;
        } else if (strcmp(a, "--coarse") == 0) {
            cp.fine = false;
            continue;
        } else if (!v) {
            used = false;
        } else if (strcmp(a, "-p") == 0) {
            prompt = v;
        } else if (strcmp(a, "-s") == 0) {
            system = v;
        } else if (strcmp(a, "-n") == 0) {
            n_predict = atoi(v);
        } else if (strcmp(a, "--temp") == 0) {
            sp.temp = (float) atof(v);
        } else if (strcmp(a, "--top-k") == 0) {
            sp.top_k = atoi(v);
        } else if (strcmp(a, "--top-p") == 0) {
            sp.top_p = (float) atof(v);
        } else if (strcmp(a, "--min-p") == 0) {
            sp.min_p = (float) atof(v);
        } else if (strcmp(a, "--presence") == 0) {
            sp.presence_penalty = (float) atof(v);
        } else if (strcmp(a, "--seed") == 0) {
            sp.seed = strtoull(v, NULL, 10);
        } else if (strcmp(a, "--limit") == 0) {
            mp.mem_limit = (uint64_t) (atof(v) * 1073741824.0);
        } else if (strcmp(a, "--ctx") == 0) {
            cp.n_ctx = atoi(v);
        } else if (strcmp(a, "--trace") == 0) {
            mp.trace_path = v;
        } else {
            used = false;
        }
        if (!used) {
            fprintf(stderr, "unknown or incomplete argument %s\n", a);
            return 1;
        }
        i++;
    }

    mp.runtime_reserve = q4e_reserve_for_ctx(cp.n_ctx);
    char            err[256] = { 0 };
    q4e_model *     m   = q4e_model_open(argv[1], NULL, &mp, err, sizeof(err));
    q4e_tokenizer * tok = m ? q4e_tokenizer_create(m->gguf, err, sizeof(err)) : NULL;
    q4e_ctx *       c   = tok ? q4e_ctx_create(m, &cp, err, sizeof(err)) : NULL;
    if (!c) {
        fprintf(stderr, "%s\n", err);
        return 1;
    }
    uint64_t      eos = 0;
    const int32_t im_end = q4e_token_find(tok, "<|im_end|>");
    q4e_kv_u64(q4e_gguf_find_kv(m->gguf, "tokenizer.ggml.eos_token_id"), &eos);

    tokens    t    = { 0 };
    int32_t * hist = malloc(sizeof(int32_t) * (size_t) cp.n_ctx);
    uint64_t  rng  = sp.seed * 0x9E3779B97F4A7C15ull + 1;
    char      line[16384], piece[512];
    bool      open_turn = false; // the last answer still needs its end marker
    if (!hist) {
        return 1;
    }

    for (int turn = 0;; turn++) {
        const char * user = prompt;
        if (!prompt) {
            fprintf(stderr, "\n> ");
            if (!fgets(line, sizeof(line), stdin)) {
                break;
            }
            line[strcspn(line, "\r\n")] = 0;
            if (line[0] == 0) {
                break;
            }
            user = line;
        }

        // the chat template of the model
        t.n = 0;
        bool ok = true;
        if (turn == 0) {
            ok = ok && add_text(&t, tok, think ? "<|im_start|>system\nReasoning effort is set to high.<|im_end|>\n"
                                               : "<|im_start|>system\nReasoning effort is set to off.<|im_end|>\n", true);
            if (system) {
                ok = ok && add_text(&t, tok, "<|im_start|>system\n", true) && add_text(&t, tok, system, false) && add_text(&t, tok, "<|im_end|>\n", true);
            }
        } else if (open_turn) {
            ok = ok && add_text(&t, tok, "<|im_end|>\n", true);
        }
        ok = ok && add_text(&t, tok, "<|im_start|>user\n", true) && add_text(&t, tok, user, false) &&
             add_text(&t, tok, think ? "<|im_end|>\n<|im_start|>assistant\n<think>" : "<|im_end|>\n<|im_start|>assistant\n<think></think>", true);
        if (!ok) {
            fprintf(stderr, "cannot tokenize the message\n");
            return 1;
        }
        if (q4e_n_past(c) + t.n + 8 > cp.n_ctx) {
            fprintf(stderr, "the context of %d tokens is full\n", cp.n_ctx);
            break;
        }

        const double t0 = now_s();
        memcpy(hist + q4e_n_past(c), t.ids, sizeof(int32_t) * (size_t) t.n);
        if (!q4e_eval_batch(c, t.ids, t.n)) {
            fprintf(stderr, "eval failed\n");
            return 1;
        }
        const double          t1 = now_s();
        const q4e_cache_stats s1 = q4e_cache_get_stats(m->cache);

        int n_gen = 0;
        open_turn = true;
        for (; n_gen < n_predict && q4e_n_past(c) < cp.n_ctx; n_gen++) {
            const int32_t id = q4e_sample(q4e_logits(c), q4e_n_vocab(c), &sp, hist, q4e_n_past(c), &rng);
            if (id == im_end || (uint64_t) id == eos) {
                break;
            }
            const int n = q4e_token_bytes(tok, id, piece, (int) sizeof(piece));
            fwrite(piece, 1, (size_t) (n < (int) sizeof(piece) ? n : (int) sizeof(piece)), stdout);
            fflush(stdout);
            hist[q4e_n_past(c)] = id;
            if (!q4e_eval(c, id)) {
                fprintf(stderr, "eval failed\n");
                return 1;
            }
        }
        const double          t2 = now_s();
        const q4e_cache_stats s2 = q4e_cache_get_stats(m->cache);
        struct rusage         ru;
        getrusage(RUSAGE_SELF, &ru);
        const uint64_t h = s2.hits - s1.hits, mi = s2.misses - s1.misses;
        printf("\n");
        fprintf(stderr, "[prompt %d tokens %.1f tok/s | answer %d tokens %.1f tok/s | expert hits %.1f%% | context %d/%d | peak memory %.2f GiB]\n", t.n,
                t.n / (t1 - t0), n_gen, n_gen > 0 ? n_gen / (t2 - t1) : 0.0, 100.0 * (double) h / (double) (h + mi + 1), q4e_n_past(c), cp.n_ctx,
                ru.ru_maxrss / 1073741824.0);
        if (prompt) {
            break;
        }
    }
    free(hist);
    free(t.ids);
    q4e_ctx_free(c);
    q4e_tokenizer_free(tok);
    q4e_model_close(m);
    return 0;
}

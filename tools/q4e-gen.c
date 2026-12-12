// evaluates the prompt tokens of a reference dump, then generates greedily; prints the text and the timings
// usage: q4e-gen MODEL.gguf PROMPT [n_predict=200] [--ctx N] [--profile] [--coarse] [--no-gpu] [--chunk N] [--trace FILE] [--limit GIB] [--replay] [--save-tokens FILE]
// PROMPT is a reference dump (its tokens are the prompt) or a text file with the full prompt, control tokens included
// --save-tokens writes the prompt and the generated tokens as int32, for ref-dump -i
// --replay: afterwards feeds the generated tokens again on a new context, in chunks of 1, 2, 4 and 8, to time chunked evaluation
#include "q4e_ctx.h"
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

// prints a token: the vocab stores bytes in the GPT-2 mapping, where U+0100.. stand for the bytes that are not printable
static void print_token(const q4e_kv * kv, const uint8_t ** index, int32_t id) {
    uint64_t len;
    memcpy(&len, index[id], 8);
    const uint8_t * p = index[id] + 8;
    for (uint64_t i = 0; i < len;) {
        uint32_t cp;
        int      n;
        if (p[i] < 0x80) {
            cp = p[i];
            n  = 1;
        } else if ((p[i] & 0xE0) == 0xC0 && i + 1 < len) {
            cp = (uint32_t) (p[i] & 0x1F) << 6 | (p[i + 1] & 0x3F);
            n  = 2;
        } else {
            fwrite(p + i, 1, (size_t) (len - i), stdout);
            break;
        }
        if (cp >= 0x100 && cp < 0x200) {
            // U+0100..U+0120 are bytes 0x00..0x20, U+0121..U+0142 are 0x7F..0xA0, U+0143 is 0xAD
            cp = cp <= 0x120 ? cp - 0x100 : cp <= 0x142 ? cp - 0x121 + 0x7F : 0xAD;
        }
        fputc((int) cp, stdout);
        i += (uint64_t) n;
    }
    (void) kv;
}

// one table of where the time of a phase went
static void print_profile(const char * what, const q4e_profile * p) {
    if (!p->tokens) {
        return;
    }
    const struct {
        const char * name;
        uint64_t     ns;
    } rows[] = {
        { "token embedding (SSD)", p->embed },  { "Engram rows + conv", p->ple },      { "hyper-connections", p->hc },
        { "DeltaNet projections", p->gdn_proj }, { "DeltaNet recurrence", p->gdn_rec }, { "attention projections", p->attn_proj },
        { "sparse block selection", p->attn_sel }, { "attention core", p->attn_core }, { "router + bookkeeping", p->router },
        { "expert SSD wait", p->expert_wait },  { "expert compute", p->expert_compute }, { "shared expert", p->shared },
        { "output head", p->head },
    };
    const double n   = (double) p->tokens, wall = (double) p->wall;
    uint64_t     sum = 0;
    printf("\n%s: %llu tokens, %.2f ms/token\n", what, (unsigned long long) p->tokens, wall / 1e6 / n);
    printf("  %-24s %9s %7s\n", "phase", "ms/token", "share");
    for (size_t i = 0; i < sizeof(rows) / sizeof(rows[0]); i++) {
        printf("  %-24s %9.2f %6.1f%%\n", rows[i].name, rows[i].ns / 1e6 / n, 100.0 * rows[i].ns / wall);
        sum += rows[i].ns;
    }
    printf("  %-24s %9.2f %6.1f%%\n", "other", (wall - (double) sum) / 1e6 / n, 100.0 * (wall - (double) sum) / wall);
    printf("  %-24s %9.2f %6.1f%%  (overlaps the phases above)\n", "all matrix products", p->matmul / 1e6 / n, 100.0 * p->matmul / wall);
}

int main(int argc, char ** argv) {
    if (argc < 3) {
        fprintf(stderr, "usage: %s MODEL.gguf DUMP.bin [n_predict] [--ctx N] [--profile] [--coarse] [--no-gpu] [--chunk N] [--trace FILE] [--limit GIB]\n", argv[0]);
        return 1;
    }
    q4e_params     mp = q4e_params_default();
    q4e_ctx_params cp = q4e_ctx_params_default();
    int            n_predict = 200;
    bool           replay = false, profile = false;
    const char *   save_path = NULL;
    for (int i = 3; i < argc; i++) {
        if (strcmp(argv[i], "--replay") == 0) {
            replay = true;
        } else if (strcmp(argv[i], "--profile") == 0) {
            profile = true;
        } else if (strcmp(argv[i], "--coarse") == 0) {
            cp.fine = false;
        } else if (strcmp(argv[i], "--no-gpu") == 0) {
            mp.gpu = false;
        } else if (strcmp(argv[i], "--chunk") == 0 && i + 1 < argc) {
            mp.gpu_chunk = atoi(argv[++i]);
        } else if (strcmp(argv[i], "--save-tokens") == 0 && i + 1 < argc) {
            save_path = argv[++i];
        } else if (strcmp(argv[i], "--trace") == 0 && i + 1 < argc) {
            mp.trace_path = argv[++i];
        } else if (strcmp(argv[i], "--limit") == 0 && i + 1 < argc) {
            mp.mem_limit = (uint64_t) (atof(argv[++i]) * 1073741824.0);
        } else if (strcmp(argv[i], "--ctx") == 0 && i + 1 < argc) {
            cp.n_ctx = atoi(argv[++i]);
        } else {
            n_predict = atoi(argv[i]);
        }
    }

    // a dump starts with its magic; anything else is prompt text, tokenized after the model is open
    FILE *    f = fopen(argv[2], "rb");
    char      magic[4] = { 0 };
    int32_t   n_prompt = 0;
    int32_t * prompt   = NULL;
    char *    text     = NULL;
    long      text_len = 0;
    if (!f) {
        fprintf(stderr, "cannot open %s\n", argv[2]);
        return 1;
    }
    if (fread(magic, 1, 4, f) == 4 && memcmp(magic, "Q4D1", 4) == 0) {
        if (fread(&n_prompt, 4, 1, f) != 1 || n_prompt <= 0) {
            return 1;
        }
        prompt = malloc(sizeof(int32_t) * (size_t) n_prompt);
        if (fread(prompt, 4, (size_t) n_prompt, f) != (size_t) n_prompt) {
            return 1;
        }
    } else {
        fseek(f, 0, SEEK_END);
        text_len = ftell(f);
        fseek(f, 0, SEEK_SET);
        text = malloc((size_t) text_len + 1);
        if (fread(text, 1, (size_t) text_len, f) != (size_t) text_len) {
            return 1;
        }
    }
    fclose(f);

    mp.runtime_reserve = q4e_reserve_for_ctx(cp.n_ctx);
    char        err[256] = { 0 };
    q4e_model * m = q4e_model_open(argv[1], NULL, &mp, err, sizeof(err));
    q4e_ctx *   c = m ? q4e_ctx_create(m, &cp, err, sizeof(err)) : NULL;
    if (!c) {
        fprintf(stderr, "%s\n", err);
        return 1;
    }
    if (text) {
        q4e_tokenizer * tok = q4e_tokenizer_create(m->gguf, err, sizeof(err));
        n_prompt = tok ? q4e_tokenize(tok, text, (size_t) text_len, true, NULL, 0) : 0;
        prompt   = malloc(sizeof(int32_t) * (size_t) (n_prompt > 0 ? n_prompt : 1));
        if (n_prompt <= 0 || q4e_tokenize(tok, text, (size_t) text_len, true, prompt, n_prompt) != n_prompt) {
            fprintf(stderr, "cannot tokenize %s\n", argv[2]);
            return 1;
        }
        q4e_tokenizer_free(tok);
    }

    const q4e_kv * kv_tok = q4e_gguf_find_kv(m->gguf, "tokenizer.ggml.tokens");
    uint64_t       eos = 0, eot = 0;
    q4e_kv_u64(q4e_gguf_find_kv(m->gguf, "tokenizer.ggml.eos_token_id"), &eos);
    eot = eos;
    q4e_kv_u64(q4e_gguf_find_kv(m->gguf, "tokenizer.ggml.eot_token_id"), &eot);
    const uint8_t ** index = malloc(sizeof(*index) * (size_t) kv_tok->arr_count);
    const uint8_t *  p     = kv_tok->data;
    for (uint64_t i = 0; i < kv_tok->arr_count; i++) {
        uint64_t len;
        index[i] = p;
        memcpy(&len, p, 8);
        p += 8 + len;
    }

    q4e_profile prof_prompt, prof_gen;
    q4e_ctx_profile_reset(c);
    const q4e_cache_stats s0 = q4e_cache_get_stats(m->cache);
    double t0 = now_s();
    if (!q4e_eval_batch(c, prompt, n_prompt)) {
        fprintf(stderr, "eval failed\n");
        return 1;
    }
    double          t1 = now_s();
    q4e_cache_stats s1 = q4e_cache_get_stats(m->cache);
    q4e_ctx_profile(c, &prof_prompt);
    q4e_ctx_profile_reset(c);
    int             n_gen = 0;
    static int32_t  gen[4096];
    for (; n_gen < n_predict && q4e_n_past(c) < cp.n_ctx; n_gen++) {
        const float * logits = q4e_logits(c);
        int           best   = 0;
        for (int v = 1; v < q4e_n_vocab(c); v++) {
            if (logits[v] > logits[best]) {
                best = v;
            }
        }
        if ((uint64_t) best == eos || (uint64_t) best == eot) {
            break;
        }
        print_token(kv_tok, index, best);
        fflush(stdout);
        if (n_gen < 4096) {
            gen[n_gen] = best;
        }
        if (!q4e_eval(c, best)) {
            fprintf(stderr, "eval failed\n");
            return 1;
        }
    }
    double          t2 = now_s();
    q4e_cache_stats s2 = q4e_cache_get_stats(m->cache);
    q4e_ctx_profile(c, &prof_gen);
    struct rusage   ru;
    getrusage(RUSAGE_SELF, &ru);
    const uint64_t h = s2.hits - s1.hits, mi = s2.misses - s1.misses;
    printf("\n\nprompt: %d tokens, %.1f ms/token (%.1f tok/s), expert hits %.1f%%\n", n_prompt, (t1 - t0) * 1e3 / n_prompt, n_prompt / (t1 - t0),
           100.0 * (double) (s1.hits - s0.hits) / (double) (s1.hits - s0.hits + s1.misses - s0.misses + 1));
    if (n_gen > 0) {
        printf("generation: %d tokens, %.1f ms/token (%.1f tok/s), expert hits %.1f%%, %.1f misses/token, read wait %.1f ms/token\n", n_gen,
               (t2 - t1) * 1e3 / n_gen, n_gen / (t2 - t1), 100.0 * (double) h / (double) (h + mi + 1), (double) mi / n_gen,
               (double) (s2.read_ns - s1.read_ns) / 1e6 / n_gen);
    }
    if (profile) {
        print_profile("prompt profile", &prof_prompt);
        print_profile("generation profile", &prof_gen);
    }
    printf("inputs: %s; cache %.2f GiB; peak resident %.2f GiB\n", cp.fine ? "15 bit" : "8 bit", q4e_cache_bytes(m->cache) / 1073741824.0,
           ru.ru_maxrss / 1073741824.0);
    if (save_path) {
        FILE * out = fopen(save_path, "wb");
        if (!out || fwrite(prompt, 4, (size_t) n_prompt, out) != (size_t) n_prompt ||
            fwrite(gen, 4, (size_t) (n_gen < 4096 ? n_gen : 4096), out) != (size_t) (n_gen < 4096 ? n_gen : 4096)) {
            fprintf(stderr, "cannot write %s\n", save_path);
            return 1;
        }
        fclose(out);
    }
    q4e_ctx_free(c);
    // the same tokens again in chunks: the logits are computed once per chunk, so add the output head time for a fair comparison
    static const int sizes[] = { 1, 2, 4, 8 };
    for (int k = 0; replay && k < 4; k++) {
        c = q4e_ctx_create(m, &cp, err, sizeof(err));
        if (!c || !q4e_eval_batch(c, prompt, n_prompt)) {
            fprintf(stderr, "replay failed\n");
            return 1;
        }
        const q4e_cache_stats r0 = q4e_cache_get_stats(m->cache);
        const double          a  = now_s();
        const int             n  = n_gen < 4096 ? n_gen / 8 * 8 : 4096;
        for (int i = 0; i < n; i += sizes[k]) {
            if (!q4e_eval_batch(c, gen + i, sizes[k])) {
                fprintf(stderr, "replay failed\n");
                return 1;
            }
        }
        const double          b  = now_s();
        const q4e_cache_stats r1 = q4e_cache_get_stats(m->cache);
        printf("replay in chunks of %d: %.1f ms/token, read wait %.1f ms/token, %.1f misses/token\n", sizes[k], (b - a) * 1e3 / n,
               (double) (r1.read_ns - r0.read_ns) / 1e6 / n, (double) (r1.misses - r0.misses) / n);
        q4e_ctx_free(c);
    }
    q4e_model_close(m);
    return 0;
}

// compares q4e_tokenize with the tokenizer of llama.cpp on text files, in pieces of a few lines
// usage: test-tokenizer MODEL.gguf FILE...
#include "llama.h"
#include "q4e_tokenizer.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define MAX_TOK 65536

int main(int argc, char ** argv) {
    if (argc < 3) {
        fprintf(stderr, "usage: %s MODEL.gguf FILE...\n", argv[0]);
        return 1;
    }
    llama_backend_init();
    struct llama_model_params mp = llama_model_default_params();
    mp.vocab_only = true;
    struct llama_model * model = llama_model_load_from_file(argv[1], mp);
    char                 err[256];
    q4e_gguf *           g = q4e_gguf_open(argv[1], err, sizeof(err));
    q4e_tokenizer *      t = g ? q4e_tokenizer_create(g, err, sizeof(err)) : NULL;
    if (!model || !t) {
        fprintf(stderr, "cannot load the vocabulary\n");
        return 1;
    }
    const struct llama_vocab * vocab = llama_model_get_vocab(model);
    int32_t * a = malloc(sizeof(int32_t) * MAX_TOK), * b = malloc(sizeof(int32_t) * MAX_TOK);
    long      n_pieces = 0, n_bad = 0, n_tokens = 0;
    for (int f = 2; f < argc; f++) {
        FILE * fp = fopen(argv[f], "rb");
        if (!fp) {
            fprintf(stderr, "cannot open %s\n", argv[f]);
            return 1;
        }
        fseek(fp, 0, SEEK_END);
        long size = ftell(fp);
        fseek(fp, 0, SEEK_SET);
        char * text = malloc((size_t) size + 1);
        if (fread(text, 1, (size_t) size, fp) != (size_t) size) {
            return 1;
        }
        fclose(fp);
        // pieces of 1 to 40 lines, and the whole file
        long start = 0;
        int  lines = 0, want = 1;
        for (long i = 0; i <= size; i++) {
            const bool end = i == size;
            lines += !end && text[i] == '\n';
            if (!end && lines < want) {
                continue;
            }
            const long len = (end ? size : i + 1) - start;
            for (int special = 0; special < 2 && len > 0; special++) {
                const int na = llama_tokenize(vocab, text + start, (int32_t) len, a, MAX_TOK, false, special != 0);
                const int nb = q4e_tokenize(t, text + start, (size_t) len, special != 0, b, MAX_TOK);
                n_pieces++;
                n_tokens += na > 0 ? na : 0;
                if (na != nb || (na > 0 && memcmp(a, b, sizeof(int32_t) * (size_t) na) != 0)) {
                    if (n_bad++ < 5) {
                        int d = 0;
                        while (d < na && d < nb && a[d] == b[d]) {
                            d++;
                        }
                        printf("MISMATCH in %s at byte %ld (%ld bytes, special %d): llama.cpp %d tokens, engine %d, first difference at token %d (%d vs %d)\n",
                               argv[f], start, len, special, na, nb, d, d < na ? a[d] : -1, d < nb ? b[d] : -1);
                        for (int side = 0; side < 2; side++) {
                            const int32_t * ids = side ? b : a;
                            printf("  %s:", side ? "engine   " : "llama.cpp");
                            for (int k = d > 2 ? d - 2 : 0; k < d + 4 && k < (side ? nb : na); k++) {
                                char buf[300];
                                int  n = q4e_token_bytes(t, ids[k], buf, 299);
                                buf[n < 299 ? n : 299] = 0;
                                printf(" %d[%s]", ids[k], buf);
                            }
                            printf("\n");
                        }
                    }
                }
            }
            start = end ? size : i + 1;
            lines = 0;
            want  = want % 40 + 1;
        }
        const int na = llama_tokenize(vocab, text, (int32_t) size, a, MAX_TOK, false, true);
        const int nb = q4e_tokenize(t, text, (size_t) size, true, b, MAX_TOK);
        if (na > 0) {
            n_pieces++;
            n_bad += na != nb || memcmp(a, b, sizeof(int32_t) * (size_t) na) != 0;
        }
        free(text);
    }
    printf("%ld pieces, %ld tokens, %ld mismatches\n", n_pieces, n_tokens, n_bad);
    return n_bad != 0;
}

// prints the tensor table of GGUF files and a size summary per group
// usage: gguf-info FILE... [-v]
#include "q4e_gguf.h"

#include <stdio.h>
#include <string.h>

int main(int argc, char ** argv) {
    bool verbose = false;
    for (int a = 1; a < argc; a++) {
        if (strcmp(argv[a], "-v") == 0) {
            verbose = true;
        }
    }
    for (int a = 1; a < argc; a++) {
        if (strcmp(argv[a], "-v") == 0) {
            continue;
        }
        char       err[256];
        q4e_gguf * g = q4e_gguf_open(argv[a], err, sizeof(err));
        if (!g) {
            fprintf(stderr, "%s\n", err);
            return 1;
        }
        uint64_t experts = 0, engram = 0, other = 0;
        for (uint64_t i = 0; i < g->n_tensors; i++) {
            const q4e_tensor * t = &g->tensors[i];
            if (strstr(t->name, "_exps.")) {
                experts += t->size;
            } else if (strncmp(t->name, "per_layer_token_embd", 20) == 0) {
                engram += t->size;
            } else {
                other += t->size;
            }
            if (verbose) {
                printf("%-44s %-7s [%llu, %llu, %llu] offset %llu size %llu\n", t->name, q4e_type_name(t->type),
                       (unsigned long long) t->dims[0], (unsigned long long) t->dims[1], (unsigned long long) t->dims[2],
                       (unsigned long long) t->offset, (unsigned long long) t->size);
            }
        }
        printf("%s\n  kv %llu  tensors %llu  data offset %llu\n  routed experts %.1f MiB  engram %.1f MiB  other %.1f MiB\n",
               argv[a], (unsigned long long) g->n_kv, (unsigned long long) g->n_tensors, (unsigned long long) g->data_offset,
               experts / 1048576.0, engram / 1048576.0, other / 1048576.0);
        q4e_gguf_close(g);
    }
    return 0;
}

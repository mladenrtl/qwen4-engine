// compares q4e_dequant with the decoders of ggml on real tensor data, bit for bit
// usage: test-quant MODEL.gguf [ENGRAM.gguf]
#include "ggml.h"
#include "q4e_gguf.h"
#include "q4e_quant.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

#define N_ELEMS (256 * 64)
#define N_SPOTS 8

int main(int argc, char ** argv) {
    int  n_fail = 0;
    bool seen[64] = { false };
    for (int a = 1; a < argc; a++) {
        char       err[256];
        q4e_gguf * g = q4e_gguf_open(argv[a], err, sizeof(err));
        if (!g) {
            fprintf(stderr, "%s\n", err);
            return 1;
        }
        for (uint64_t i = 0; i < g->n_tensors; i++) {
            const q4e_tensor * t = &g->tensors[i];
            const uint64_t     nb = q4e_type_bytes(t->type, N_ELEMS);
            if (t->type >= 64 || seen[t->type] || t->size < nb) {
                continue;
            }
            seen[t->type] = true;
            const struct ggml_type_traits * tr = ggml_get_type_traits((enum ggml_type) t->type);
            uint8_t * src = malloc(nb);
            float *   ref = malloc(N_ELEMS * sizeof(float));
            float *   out = malloc(N_ELEMS * sizeof(float));
            int       bad = 0;
            // spots spread over the tensor, each at a block boundary
            for (int s = 0; s < N_SPOTS; s++) {
                uint64_t off = (t->size - nb) / N_SPOTS * (uint64_t) s / nb * nb;
                if (pread(g->fd, src, nb, (off_t) (t->offset + off)) != (ssize_t) nb) {
                    bad = -1;
                    break;
                }
                if (t->type == GGML_TYPE_F32) {
                    memcpy(ref, src, nb);
                } else {
                    tr->to_float(src, ref, N_ELEMS);
                }
                if (!q4e_dequant(t->type, src, out, N_ELEMS) || memcmp(ref, out, N_ELEMS * sizeof(float)) != 0) {
                    bad++;
                }
            }
            printf("%-8s %-36s %s\n", q4e_type_name(t->type), t->name, bad == 0 ? "ok" : bad < 0 ? "READ ERROR" : "MISMATCH");
            n_fail += bad != 0;
            free(src);
            free(ref);
            free(out);
        }
        q4e_gguf_close(g);
    }
    printf("%s\n", n_fail == 0 ? "all types match ggml" : "FAILED");
    return n_fail != 0;
}

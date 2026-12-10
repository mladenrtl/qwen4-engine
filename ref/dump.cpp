// reference dumps from llama.cpp: runs a prompt one token at a time and writes named graph tensors of chosen tokens
// usage: dump MODEL.gguf OUT.bin (-p TEXT | -f FILE | -i TOKENS) [-ngl N] [-t TOKENS] [-n NAMES] [-o NAMES] [-c N_CTX]
//   -i  token ids as int32 in a file, instead of text; -t "from:P:N" is every Nth position from P
//   -t  token positions to dump, comma separated, negative counts from the end (default: -1); "every:N" is every Nth position
//   -n  extra tensor names (without the "-layer" suffix), comma separated
//   -o  dump only these tensor names
// file: "Q4D1", i32 n_tokens, the token ids, then records until the end of the file:
//   i32 token position, char name[64], i32 layer, i32 n_dims, i64 ne[4], f32 data
#include "ggml-backend.h"
#include "ggml.h"
#include "llama.h"

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <set>
#include <sstream>
#include <string>
#include <vector>

struct dump_state {
    FILE *                fout    = nullptr;
    bool                  active  = false;
    int32_t               pos     = 0;
    std::set<std::string> names;
    std::vector<uint8_t>  buf;
    std::vector<float>    f32;
    size_t                n_records = 0;
};

static const char * DEFAULT_NAMES[] = {
    "model.input_embed", "ple_embd", "hc_init", "hc_norm", "hc_inject", "hc_gate", "hc_mixed", "hc_combine",
    "linear_attn_qkv_mixed", "z", "conv_output_silu", "q_conv_predelta", "k_conv_predelta", "v_conv_predelta", "beta_sigmoid", "gate",
    "final_output", "linear_attn_out", "new_state",
    "Qcur", "Kcur", "Vcur", "attn_pregate", "attn_gated", "attn_output", "indexer_k_raw", "indexer_q", "indexer_score",
    "ple_gate", "ple_gated_value", "ple_conv_out",
    "ffn_moe_out", "ffn_shexp_gated", "ffn_out", "l_last", "result_norm", "result_output",
};

// "name-12" -> name, 12; no suffix -> layer -1
static bool split_name(const char * full, std::string & name, int32_t & layer) {
    const char * dash = strrchr(full, '-');
    layer = -1;
    if (dash && dash[1] != 0) {
        char * end = nullptr;
        long   v   = strtol(dash + 1, &end, 10);
        if (*end == 0) {
            name.assign(full, dash - full);
            layer = (int32_t) v;
            return true;
        }
    }
    name = full;
    return true;
}

static bool cb_eval(struct ggml_tensor * t, bool ask, void * user_data) {
    auto * st = (dump_state *) user_data;
    if (!st->active) {
        return !ask;
    }
    std::string name;
    int32_t     layer;
    split_name(t->name, name, layer);
    if (st->names.count(name) == 0 || (t->type != GGML_TYPE_F32 && t->type != GGML_TYPE_F16)) {
        return !ask;
    }
    if (ask) {
        return true;
    }
    const size_t n_bytes = ggml_nbytes(t);
    const size_t n       = (size_t) ggml_nelements(t);
    st->buf.resize(n_bytes);
    ggml_backend_tensor_get(t, st->buf.data(), 0, n_bytes);
    st->f32.resize(n);
    if (t->type == GGML_TYPE_F32) {
        memcpy(st->f32.data(), st->buf.data(), n * sizeof(float));
    } else {
        ggml_fp16_to_fp32_row((const ggml_fp16_t *) st->buf.data(), st->f32.data(), (int64_t) n);
    }
    char name_buf[64] = { 0 };
    snprintf(name_buf, sizeof(name_buf), "%s", name.c_str());
    int32_t n_dims = ggml_n_dims(t);
    int64_t ne[4]  = { t->ne[0], t->ne[1], t->ne[2], t->ne[3] };
    fwrite(&st->pos, sizeof(int32_t), 1, st->fout);
    fwrite(name_buf, 1, sizeof(name_buf), st->fout);
    fwrite(&layer, sizeof(int32_t), 1, st->fout);
    fwrite(&n_dims, sizeof(int32_t), 1, st->fout);
    fwrite(ne, sizeof(int64_t), 4, st->fout);
    fwrite(st->f32.data(), sizeof(float), n, st->fout);
    st->n_records++;
    return true;
}

static std::vector<std::string> split_csv(const std::string & s) {
    std::vector<std::string> out;
    std::stringstream        ss(s);
    std::string              item;
    while (std::getline(ss, item, ',')) {
        if (!item.empty()) {
            out.push_back(item);
        }
    }
    return out;
}

int main(int argc, char ** argv) {
    if (argc < 4) {
        fprintf(stderr, "usage: %s MODEL.gguf OUT.bin (-p TEXT | -f FILE) [-ngl N] [-t TOKENS] [-n NAMES] [-c N_CTX]\n", argv[0]);
        return 1;
    }
    std::string prompt, ids_path, tokens_arg = "-1";
    int         ngl = 0, n_ctx = 4096;
    dump_state  st;
    for (const char * n : DEFAULT_NAMES) {
        st.names.insert(n);
    }
    for (int i = 3; i + 1 < argc; i += 2) {
        std::string a = argv[i], v = argv[i + 1];
        if (a == "-p") {
            prompt = v;
        } else if (a == "-f") {
            std::ifstream     f(v);
            std::stringstream ss;
            ss << f.rdbuf();
            prompt = ss.str();
        } else if (a == "-i") {
            ids_path = v;
        } else if (a == "-ngl") {
            ngl = atoi(v.c_str());
        } else if (a == "-t") {
            tokens_arg = v;
        } else if (a == "-c") {
            n_ctx = atoi(v.c_str());
        } else if (a == "-o") {
            st.names.clear();
            for (const auto & n : split_csv(v)) {
                st.names.insert(n);
            }
        } else if (a == "-n") {
            for (const auto & n : split_csv(v)) {
                st.names.insert(n);
            }
        } else {
            fprintf(stderr, "unknown argument %s\n", a.c_str());
            return 1;
        }
    }

    llama_backend_init();
    llama_model_params mparams = llama_model_default_params();
    mparams.n_gpu_layers = ngl;
    mparams.load_mode    = LLAMA_LOAD_MODE_MMAP;
    mparams.lazy_mode    = LLAMA_LAZY_MODE_ON;
    llama_model * model  = llama_model_load_from_file(argv[1], mparams);
    if (!model) {
        fprintf(stderr, "cannot load %s\n", argv[1]);
        return 1;
    }
    const llama_vocab * vocab = llama_model_get_vocab(model);

    std::vector<llama_token> tokens(prompt.size() + 16);
    int32_t n = 0;
    if (!ids_path.empty()) {
        std::ifstream f(ids_path, std::ios::binary);
        std::string   raw((std::istreambuf_iterator<char>(f)), std::istreambuf_iterator<char>());
        n = (int32_t) (raw.size() / sizeof(llama_token));
        tokens.resize(n);
        memcpy(tokens.data(), raw.data(), (size_t) n * sizeof(llama_token));
    } else {
        n = llama_tokenize(vocab, prompt.c_str(), (int32_t) prompt.size(), tokens.data(), (int32_t) tokens.size(), true, true);
    }
    if (n <= 0) {
        fprintf(stderr, "no tokens\n");
        return 1;
    }
    tokens.resize(n);

    std::set<int32_t> dump_pos;
    for (const auto & s : split_csv(tokens_arg)) {
        if (s.rfind("from:", 0) == 0) {
            int32_t from = 0, step = 1;
            sscanf(s.c_str(), "from:%d:%d", &from, &step);
            for (int32_t p = from; step > 0 && p < n; p += step) {
                dump_pos.insert(p);
            }
            continue;
        }
        if (s.rfind("every:", 0) == 0) {
            const int32_t step = atoi(s.c_str() + 6);
            for (int32_t p = step - 1; step > 0 && p < n; p += step) {
                dump_pos.insert(p);
            }
            continue;
        }
        int32_t p = atoi(s.c_str());
        dump_pos.insert(p < 0 ? n + p : p);
    }

    llama_context_params cparams = llama_context_default_params();
    cparams.n_ctx             = (uint32_t) (n_ctx > n + 8 ? n_ctx : n + 8);
    cparams.n_batch           = 1;
    cparams.n_ubatch          = 1;
    cparams.cb_eval           = cb_eval;
    cparams.cb_eval_user_data = &st;
    llama_context * ctx = llama_init_from_model(model, cparams);
    if (!ctx) {
        fprintf(stderr, "cannot create the context\n");
        return 1;
    }

    st.fout = fopen(argv[2], "wb");
    if (!st.fout) {
        fprintf(stderr, "cannot write %s\n", argv[2]);
        return 1;
    }
    fwrite("Q4D1", 1, 4, st.fout);
    fwrite(&n, sizeof(int32_t), 1, st.fout);
    fwrite(tokens.data(), sizeof(llama_token), (size_t) n, st.fout);

    const int n_vocab = llama_vocab_n_tokens(vocab);
    // nothing is dumped after the last position, so stop there
    const int32_t n_run = dump_pos.empty() ? n : *dump_pos.rbegin() + 1;
    for (int32_t i = 0; i < n_run && i < n; i++) {
        st.active = dump_pos.count(i) > 0;
        st.pos    = i;
#pragma GCC diagnostic push
#pragma GCC diagnostic ignored "-Wdeprecated-declarations"
        if (llama_decode(ctx, llama_batch_get_one(&tokens[i], 1)) != 0) {
#pragma GCC diagnostic pop
            fprintf(stderr, "decode failed at token %d\n", i);
            return 1;
        }
        if (st.active) {
            const float * logits = llama_get_logits_ith(ctx, -1);
            int           best   = 0;
            for (int v = 1; v < n_vocab; v++) {
                if (logits[v] > logits[best]) {
                    best = v;
                }
            }
            if (dump_pos.size() <= 16) {
                fprintf(stderr, "token %d (id %d): next token id %d, logit %.4f\n", i, tokens[i], best, logits[best]);
            }
        }
    }
    fclose(st.fout);
    llama_free(ctx);
    llama_model_free(model);
    fprintf(stderr, "%d tokens, %zu records written to %s\n", n, st.n_records, argv[2]);
    fprintf(stderr, "token ids:");
    for (int32_t i = 0; i < n && i < 64; i++) {
        fprintf(stderr, " %d", tokens[i]);
    }
    fprintf(stderr, "\n");
    return 0;
}

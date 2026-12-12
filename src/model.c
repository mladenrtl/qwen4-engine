#include "q4e_model.h"

#include "q4e_quant.h"

#include <fcntl.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <unistd.h>

#define PAGE        16384
#define MAX_ROW_BUF 8192
// the larger prompt chunks of the GPU path and the Metal runtime: 320 MiB for 512-token chunks (TASKS.md 4.2), in proportion
#define GPU_RESERVE_PER_TOKEN (640ull << 10)

static const char * EXPERT_PARTS[Q4E_EXPERT_PARTS] = { "ffn_gate_exps", "ffn_up_exps", "ffn_down_exps" };

// about 24 KB of attention cache per token, the fixed state of the layers and the scratch, and room for the rest of the process
uint64_t q4e_reserve_for_ctx(int n_ctx) {
    return (uint64_t) n_ctx * 24576 + (200ull << 20);
}

q4e_params q4e_params_default(void) {
    return (q4e_params) {
        .mem_limit       = 10ull << 30,
        .runtime_reserve = 1ull << 30,
        .n_io_threads    = 8,
        .wire            = true,
        .gpu             = true,
        .gpu_chunk       = Q4E_GPU_CHUNK_DEFAULT,
        .trace_path      = NULL,
    };
}

static bool is_expert(const char * name) {
    return strstr(name, "_exps.") != NULL;
}

static int open_dio(const char * path) {
    int fd = open(path, O_RDONLY);
    if (fd >= 0 && fcntl(fd, F_NOCACHE, 1) != 0) {
        close(fd);
        fd = -1;
    }
    return fd;
}

static bool get_u32(const q4e_gguf * g, const char * arch, const char * key, uint32_t * out) {
    char     name[128];
    uint64_t v;
    snprintf(name, sizeof(name), "%s.%s", arch, key);
    if (!q4e_kv_u64(q4e_gguf_find_kv(g, name), &v)) {
        return false;
    }
    *out = (uint32_t) v;
    return true;
}

// "-00001-of-00002.gguf" -> "-00002-of-00002.gguf"
static bool second_split(const char * path, char * out, size_t out_size) {
    const char * p = strstr(path, "-00001-of-00002");
    if (!p || strlen(path) + 1 > out_size) {
        return false;
    }
    strcpy(out, path);
    out[p - path + 5] = '2';
    return true;
}

q4e_model * q4e_model_open(const char * path, const char * ple_path, const q4e_params * params, char * err, size_t err_size) {
    q4e_model * m = calloc(1, sizeof(*m));
    if (!m) {
        return NULL;
    }
    m->fd_dio = m->fd_ple_dio = -1;
    m->runtime_reserve = params->runtime_reserve;
    q4e_cache_layer * layers = NULL;

    char ple_buf[1024];
    if (!ple_path) {
        if (!second_split(path, ple_buf, sizeof(ple_buf))) {
            snprintf(err, err_size, "cannot derive the Engram file name from %s", path);
            goto fail;
        }
        ple_path = ple_buf;
    }
    m->gguf = q4e_gguf_open(path, err, err_size);
    if (!m->gguf) {
        goto fail;
    }
    m->gguf_ple = q4e_gguf_open(ple_path, err, err_size);
    if (!m->gguf_ple) {
        goto fail;
    }
    m->fd_dio     = open_dio(path);
    m->fd_ple_dio = open_dio(ple_path);
    if (m->fd_dio < 0 || m->fd_ple_dio < 0) {
        snprintf(err, err_size, "cannot open the model files for direct I/O");
        goto fail;
    }

    uint64_t     arch_len = 0;
    const char * arch_str = q4e_kv_str(q4e_gguf_find_kv(m->gguf, "general.architecture"), &arch_len);
    char         arch[64];
    if (!arch_str || arch_len >= sizeof(arch)) {
        snprintf(err, err_size, "no architecture in %s", path);
        goto fail;
    }
    memcpy(arch, arch_str, arch_len);
    arch[arch_len] = 0;
    if (!get_u32(m->gguf, arch, "block_count", &m->n_layer) || !get_u32(m->gguf, arch, "embedding_length", &m->n_embd) ||
        !get_u32(m->gguf, arch, "expert_count", &m->n_expert) || !get_u32(m->gguf, arch, "expert_used_count", &m->n_expert_used) ||
        m->n_layer == 0 || m->n_layer > 4096 || m->n_expert == 0) {
        snprintf(err, err_size, "missing model parameters in %s", path);
        goto fail;
    }

    m->token_embd = q4e_gguf_find_tensor(m->gguf, "token_embd.weight");
    m->ple        = q4e_gguf_find_tensor(m->gguf_ple, "per_layer_token_embd.weight");
    if (!m->token_embd || !m->ple) {
        snprintf(err, err_size, "missing embedding tensors");
        goto fail;
    }

    // the experts of each layer; the MTP block at the end is not run, so its experts get no cache slots
    uint32_t n_mtp = 0;
    get_u32(m->gguf, arch, "nextn_predict_layers", &n_mtp);
    const uint32_t n_cached = n_mtp < m->n_layer ? m->n_layer - n_mtp : m->n_layer;
    layers = calloc(m->n_layer, sizeof(*layers));
    if (!layers) {
        goto fail;
    }
    for (uint32_t il = 0; il < n_cached; il++) {
        q4e_cache_layer * l = &layers[il];
        l->fd       = m->fd_dio;
        l->n_expert = (int32_t) m->n_expert;
        for (int p = 0; p < Q4E_EXPERT_PARTS; p++) {
            char name[128];
            snprintf(name, sizeof(name), "blk.%u.%s.weight", il, EXPERT_PARTS[p]);
            const q4e_tensor * t = q4e_gguf_find_tensor(m->gguf, name);
            if (!t || t->n_dims != 3 || t->dims[2] != m->n_expert || t->size % m->n_expert != 0) {
                snprintf(err, err_size, "bad expert tensor %s", name);
                goto fail;
            }
            l->type[p]     = t->type;
            l->file_off[p] = t->offset;
            l->bytes[p]    = (size_t) (t->size / m->n_expert);
        }
    }

    // dense weights: the whole file is mapped, only the dense tensors are wired
    m->map_size = (size_t) m->gguf->file_size;
    m->map      = mmap(NULL, m->map_size, PROT_READ, MAP_PRIVATE, m->gguf->fd, 0);
    if (m->map == MAP_FAILED) {
        m->map = NULL;
        snprintf(err, err_size, "cannot map %s", path);
        goto fail;
    }
    bool wire_failed = false;
    for (uint64_t i = 0; i < m->gguf->n_tensors; i++) {
        const q4e_tensor * t = &m->gguf->tensors[i];
        if (is_expert(t->name) || t == m->token_embd) {
            continue;
        }
        uint64_t begin = t->offset / PAGE * PAGE;
        uint64_t end   = (t->offset + t->size + PAGE - 1) / PAGE * PAGE;
        if (end > m->map_size) {
            end = m->map_size;
        }
        m->dense_bytes += t->size;
        if (params->wire && mlock(m->map + begin, (size_t) (end - begin)) != 0) {
            wire_failed = true;
        }
    }
    if (wire_failed) {
        fprintf(stderr, "q4e: cannot wire the dense weights, they stay pageable\n");
    }

    // the GPU reads the dense weights in place
    if (params->gpu) {
        char gerr[256] = "";
        m->gpu         = q4e_metal_create(gerr, sizeof(gerr));
        for (uint64_t i = 0; m->gpu && i < m->gguf->n_tensors; i++) {
            const q4e_tensor * t = &m->gguf->tensors[i];
            if (!is_expert(t->name) && t != m->token_embd && q4e_metal_supports(t->type) && !q4e_metal_register(m->gpu, m->map + t->offset, (size_t) t->size)) {
                snprintf(gerr, sizeof(gerr), "cannot share %s with the GPU", t->name);
                q4e_metal_free(m->gpu);
                m->gpu = NULL;
            }
        }
        if (!m->gpu) {
            fprintf(stderr, "q4e: no GPU, prompts run on the CPU: %s\n", gerr);
        } else {
            m->gpu_chunk = params->gpu_chunk < 64 ? 64 : params->gpu_chunk > Q4E_GPU_CHUNK_MAX ? Q4E_GPU_CHUNK_MAX : params->gpu_chunk;
            m->runtime_reserve += (uint64_t) m->gpu_chunk * GPU_RESERVE_PER_TOKEN;
        }
    }

    if (m->dense_bytes + m->runtime_reserve >= params->mem_limit) {
        snprintf(err, err_size, "memory limit too small: the dense weights need %.1f GiB and the reserve %.1f GiB",
                 m->dense_bytes / 1073741824.0, m->runtime_reserve / 1073741824.0);
        goto fail;
    }
    size_t cache_bytes = (size_t) (params->mem_limit - m->dense_bytes - m->runtime_reserve);
    m->cache = q4e_cache_create(layers, (int) n_cached, cache_bytes, params->n_io_threads, params->wire, params->trace_path);
    if (!m->cache) {
        snprintf(err, err_size, "cannot create the expert cache of %.1f GiB", cache_bytes / 1073741824.0);
        goto fail;
    }
    // the GPU computes long chunks' experts straight from the cache slots
    m->gpu_experts = m->gpu && q4e_metal_register(m->gpu, q4e_cache_slab(m->cache), q4e_cache_bytes(m->cache));
    if (m->gpu && !m->gpu_experts) {
        fprintf(stderr, "q4e: cannot share the expert cache with the GPU, experts run on the CPU\n");
    }
    free(layers);
    return m;

fail:
    free(layers);
    q4e_model_close(m);
    return NULL;
}

void q4e_model_close(q4e_model * m) {
    if (!m) {
        return;
    }
    // the GPU first: it holds the expert slab, which q4e_cache_free unmaps
    q4e_metal_free(m->gpu);
    q4e_cache_free(m->cache);
    if (m->map) {
        munmap((void *) m->map, m->map_size);
    }
    if (m->fd_dio >= 0) {
        close(m->fd_dio);
    }
    if (m->fd_ple_dio >= 0) {
        close(m->fd_ple_dio);
    }
    q4e_gguf_close(m->gguf);
    q4e_gguf_close(m->gguf_ple);
    free(m);
}

const q4e_tensor * q4e_model_tensor(const q4e_model * m, const char * name) {
    return q4e_gguf_find_tensor(m->gguf, name);
}

const void * q4e_model_data(const q4e_model * m, const q4e_tensor * t) {
    return m->map + t->offset;
}

bool q4e_model_read_row(const q4e_model * m, const q4e_tensor * t, uint64_t row, float * dst) {
    uint8_t  buf[MAX_ROW_BUF];
    uint64_t nb = q4e_type_bytes(t->type, t->dims[0]);
    int      fd = t == m->ple ? m->fd_ple_dio : m->fd_dio;
    if (nb == 0 || nb > sizeof(buf) || row >= t->dims[1]) {
        return false;
    }
    if (pread(fd, buf, nb, (off_t) (t->offset + row * nb)) != (ssize_t) nb) {
        return false;
    }
    return q4e_dequant(t->type, buf, dst, t->dims[0]);
}

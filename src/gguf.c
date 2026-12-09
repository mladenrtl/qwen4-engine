#include "q4e_gguf.h"

#include <fcntl.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

typedef struct {
    const char * name;
    uint32_t     block_bytes;
    uint32_t     block_elems;
} type_info;

static const type_info TYPES[] = {
    [0]  = { "F32", 4, 1 },       [1]  = { "F16", 2, 1 },       [2]  = { "Q4_0", 18, 32 },
    [3]  = { "Q4_1", 20, 32 },    [6]  = { "Q5_0", 22, 32 },    [7]  = { "Q5_1", 24, 32 },
    [8]  = { "Q8_0", 34, 32 },    [9]  = { "Q8_1", 36, 32 },    [10] = { "Q2_K", 84, 256 },
    [11] = { "Q3_K", 110, 256 },  [12] = { "Q4_K", 144, 256 },  [13] = { "Q5_K", 176, 256 },
    [14] = { "Q6_K", 210, 256 },  [15] = { "Q8_K", 292, 256 },  [16] = { "IQ2_XXS", 66, 256 },
    [17] = { "IQ2_XS", 74, 256 }, [18] = { "IQ3_XXS", 98, 256 }, [19] = { "IQ1_S", 50, 256 },
    [20] = { "IQ4_NL", 18, 32 },  [21] = { "IQ3_S", 110, 256 }, [22] = { "IQ2_S", 82, 256 },
    [23] = { "IQ4_XS", 136, 256 }, [24] = { "I8", 1, 1 },       [25] = { "I16", 2, 1 },
    [26] = { "I32", 4, 1 },       [27] = { "I64", 8, 1 },       [28] = { "F64", 8, 1 },
    [29] = { "IQ1_M", 56, 256 },  [30] = { "BF16", 2, 1 },
};
#define N_TYPES (sizeof(TYPES) / sizeof(TYPES[0]))

static const uint8_t KV_SIZE[Q4E_KV_COUNT] = { 1, 1, 2, 2, 4, 4, 4, 1, 0, 0, 8, 8, 8 };

const char * q4e_type_name(uint32_t type) {
    return type < N_TYPES && TYPES[type].name ? TYPES[type].name : "?";
}

uint64_t q4e_type_bytes(uint32_t type, uint64_t n_elements) {
    if (type >= N_TYPES || !TYPES[type].name || n_elements % TYPES[type].block_elems != 0) {
        return 0;
    }
    return n_elements / TYPES[type].block_elems * TYPES[type].block_bytes;
}

// bounds-checked cursor over the mapped header
typedef struct {
    const uint8_t * p;
    const uint8_t * end;
    bool            ok;
} cursor;

static const uint8_t * take(cursor * c, uint64_t n) {
    if (!c->ok || n > (uint64_t) (c->end - c->p)) {
        c->ok = false;
        return NULL;
    }
    const uint8_t * r = c->p;
    c->p += n;
    return r;
}

static uint32_t take_u32(cursor * c) {
    uint32_t        v = 0;
    const uint8_t * p = take(c, 4);
    if (p) {
        memcpy(&v, p, 4);
    }
    return v;
}

static uint64_t take_u64(cursor * c) {
    uint64_t        v = 0;
    const uint8_t * p = take(c, 8);
    if (p) {
        memcpy(&v, p, 8);
    }
    return v;
}

static char * take_str(cursor * c) {
    uint64_t        len = take_u64(c);
    const uint8_t * p   = take(c, len);
    if (!p) {
        return NULL;
    }
    char * s = malloc(len + 1);
    if (s) {
        memcpy(s, p, len);
        s[len] = 0;
    }
    return s;
}

static void skip_value(cursor * c, uint32_t type, uint64_t count) {
    if (type >= Q4E_KV_COUNT || type == Q4E_KV_ARR) {
        c->ok = false;
    } else if (type == Q4E_KV_STR) {
        for (uint64_t i = 0; i < count && c->ok; i++) {
            take(c, take_u64(c));
        }
    } else if (count > (uint64_t) (c->end - c->p)) {
        c->ok = false;
    } else {
        take(c, count * KV_SIZE[type]);
    }
}

static bool parse(q4e_gguf * g, cursor * c) {
    const uint8_t * magic = take(c, 4);
    if (!magic || memcmp(magic, "GGUF", 4) != 0 || take_u32(c) != 3) {
        return false;
    }
    g->n_tensors = take_u64(c);
    g->n_kv      = take_u64(c);
    // every entry takes at least 12 bytes, so this also bounds the allocations
    if (!c->ok || g->n_tensors > g->map_size / 12 || g->n_kv > g->map_size / 12) {
        return false;
    }
    g->kv      = calloc(g->n_kv ? g->n_kv : 1, sizeof(q4e_kv));
    g->tensors = calloc(g->n_tensors ? g->n_tensors : 1, sizeof(q4e_tensor));
    if (!g->kv || !g->tensors) {
        return false;
    }

    uint64_t alignment = 32;
    for (uint64_t i = 0; i < g->n_kv; i++) {
        q4e_kv * kv = &g->kv[i];
        kv->key  = take_str(c);
        kv->type = take_u32(c);
        if (!kv->key) {
            return false;
        }
        if (kv->type == Q4E_KV_ARR) {
            kv->arr_type  = take_u32(c);
            kv->arr_count = take_u64(c);
            kv->data      = c->p;
            skip_value(c, kv->arr_type, kv->arr_count);
        } else {
            kv->data = c->p;
            skip_value(c, kv->type, 1);
        }
        if (!c->ok) {
            return false;
        }
        if (strcmp(kv->key, "general.alignment") == 0) {
            q4e_kv_u64(kv, &alignment);
        }
    }
    if (alignment == 0 || (alignment & (alignment - 1)) != 0) {
        return false;
    }

    for (uint64_t i = 0; i < g->n_tensors; i++) {
        q4e_tensor * t = &g->tensors[i];
        t->name   = take_str(c);
        t->n_dims = take_u32(c);
        if (!t->name || t->n_dims < 1 || t->n_dims > 4) {
            return false;
        }
        uint64_t n = 1;
        for (uint32_t d = 0; d < 4; d++) {
            t->dims[d] = d < t->n_dims ? take_u64(c) : 1;
            if (t->dims[d] == 0 || n > UINT64_MAX / 8 / t->dims[d]) {
                return false;
            }
            n *= t->dims[d];
        }
        t->type   = take_u32(c);
        t->offset = take_u64(c);
        t->size   = q4e_type_bytes(t->type, n);
        if (!c->ok || t->size == 0) {
            return false;
        }
    }

    g->data_offset = ((uint64_t) (c->p - g->map) + alignment - 1) & ~(alignment - 1);
    for (uint64_t i = 0; i < g->n_tensors; i++) {
        q4e_tensor * t = &g->tensors[i];
        if (t->offset > g->file_size || g->data_offset > g->file_size - t->offset ||
            t->size > g->file_size - t->offset - g->data_offset) {
            return false;
        }
        t->offset += g->data_offset;
    }
    return true;
}

q4e_gguf * q4e_gguf_open(const char * path, char * err, size_t err_size) {
    q4e_gguf * g = calloc(1, sizeof(*g));
    if (!g) {
        return NULL;
    }
    struct stat st;
    g->fd = open(path, O_RDONLY);
    if (g->fd < 0 || fstat(g->fd, &st) != 0) {
        snprintf(err, err_size, "cannot open %s", path);
        q4e_gguf_close(g);
        return NULL;
    }
    g->file_size = (uint64_t) st.st_size;

    // the header size is unknown before parsing: grow the mapping until the parse fits
    for (size_t size = 16u << 20;; size *= 4) {
        g->map_size = size < g->file_size ? size : (size_t) g->file_size;
        g->map      = mmap(NULL, g->map_size, PROT_READ, MAP_PRIVATE, g->fd, 0);
        if (g->map == MAP_FAILED) {
            g->map = NULL;
            snprintf(err, err_size, "cannot map %s", path);
            break;
        }
        cursor c = { g->map, g->map + g->map_size, true };
        if (parse(g, &c)) {
            return g;
        }
        bool truncated = !c.ok && g->map_size < g->file_size;
        if (!truncated) {
            snprintf(err, err_size, "%s is not a valid GGUF v3 file", path);
            break;
        }
        // drop the partial parse and retry with a larger mapping
        int fd = g->fd;
        uint64_t file_size = g->file_size;
        g->fd = -1;
        q4e_gguf_close(g);
        g = calloc(1, sizeof(*g));
        if (!g) {
            close(fd);
            return NULL;
        }
        g->fd        = fd;
        g->file_size = file_size;
    }
    q4e_gguf_close(g);
    return NULL;
}

void q4e_gguf_close(q4e_gguf * g) {
    if (!g) {
        return;
    }
    if (g->kv) {
        for (uint64_t i = 0; i < g->n_kv; i++) {
            free(g->kv[i].key);
        }
    }
    if (g->tensors) {
        for (uint64_t i = 0; i < g->n_tensors; i++) {
            free(g->tensors[i].name);
        }
    }
    free(g->kv);
    free(g->tensors);
    if (g->map) {
        munmap((void *) g->map, g->map_size);
    }
    if (g->fd >= 0) {
        close(g->fd);
    }
    free(g);
}

const q4e_kv * q4e_gguf_find_kv(const q4e_gguf * g, const char * key) {
    for (uint64_t i = 0; i < g->n_kv; i++) {
        if (strcmp(g->kv[i].key, key) == 0) {
            return &g->kv[i];
        }
    }
    return NULL;
}

const q4e_tensor * q4e_gguf_find_tensor(const q4e_gguf * g, const char * name) {
    for (uint64_t i = 0; i < g->n_tensors; i++) {
        if (strcmp(g->tensors[i].name, name) == 0) {
            return &g->tensors[i];
        }
    }
    return NULL;
}

static bool read_num(uint32_t type, const uint8_t * p, uint64_t * u, double * f) {
    uint64_t uv = 0;
    double   fv = 0;
    switch (type) {
        case Q4E_KV_U8:
        case Q4E_KV_BOOL: uv = *p; fv = (double) uv; break;
        case Q4E_KV_I8:   { int8_t v;   memcpy(&v, p, 1); uv = (uint64_t) v; fv = v; } break;
        case Q4E_KV_U16:  { uint16_t v; memcpy(&v, p, 2); uv = v; fv = v; } break;
        case Q4E_KV_I16:  { int16_t v;  memcpy(&v, p, 2); uv = (uint64_t) v; fv = v; } break;
        case Q4E_KV_U32:  { uint32_t v; memcpy(&v, p, 4); uv = v; fv = v; } break;
        case Q4E_KV_I32:  { int32_t v;  memcpy(&v, p, 4); uv = (uint64_t) v; fv = v; } break;
        case Q4E_KV_U64:  { memcpy(&uv, p, 8); fv = (double) uv; } break;
        case Q4E_KV_I64:  { int64_t v;  memcpy(&v, p, 8); uv = (uint64_t) v; fv = (double) v; } break;
        case Q4E_KV_F32:  { float v;    memcpy(&v, p, 4); fv = v; uv = (uint64_t) v; } break;
        case Q4E_KV_F64:  { memcpy(&fv, p, 8); uv = (uint64_t) fv; } break;
        default: return false;
    }
    if (u) {
        *u = uv;
    }
    if (f) {
        *f = fv;
    }
    return true;
}

bool q4e_kv_u64(const q4e_kv * kv, uint64_t * out) {
    return kv && read_num(kv->type, kv->data, out, NULL);
}

bool q4e_kv_f64(const q4e_kv * kv, double * out) {
    return kv && read_num(kv->type, kv->data, NULL, out);
}

bool q4e_kv_arr_u64(const q4e_kv * kv, uint64_t i, uint64_t * out) {
    if (!kv || kv->type != Q4E_KV_ARR || i >= kv->arr_count || kv->arr_type >= Q4E_KV_COUNT || KV_SIZE[kv->arr_type] == 0) {
        return false;
    }
    return read_num(kv->arr_type, kv->data + i * KV_SIZE[kv->arr_type], out, NULL);
}

const char * q4e_kv_str(const q4e_kv * kv, uint64_t * len) {
    if (!kv || kv->type != Q4E_KV_STR) {
        return NULL;
    }
    memcpy(len, kv->data, 8);
    return (const char *) kv->data + 8;
}

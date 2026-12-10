#include "q4e_tokenizer.h"

#include "unicode_data.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>

// token types in the GGUF
enum { TT_NORMAL = 1, TT_UNKNOWN = 2, TT_CONTROL = 3, TT_USER_DEFINED = 4 };

#define UC_IN 16 // inside the text; the Unicode flags of a position outside are all zero

typedef struct {
    const uint8_t * s;
    uint32_t        len;
} str;

// open addressing, keys are strings in the GGUF
typedef struct {
    uint32_t  cap; // power of two
    str *     keys;
    int32_t * vals;
} map_t;

struct q4e_tokenizer {
    int       n_vocab;
    str *     tokens;
    uint8_t * types;
    map_t     vocab;  // token text -> id
    map_t     merges; // "left right" -> rank

    // special tokens, longest first
    int32_t * special;
    int       n_special;

    // byte -> its 1 or 2 bytes in the vocabulary
    uint8_t byte_map[256][2];
    uint8_t byte_len[256];
};

static uint32_t hash(const uint8_t * s, uint32_t len) {
    uint32_t h = 2166136261u;
    for (uint32_t i = 0; i < len; i++) {
        h = (h ^ s[i]) * 16777619u;
    }
    return h;
}

static bool map_init(map_t * m, uint64_t n) {
    m->cap = 16;
    while (m->cap < n * 2) {
        m->cap *= 2;
    }
    m->keys = calloc(m->cap, sizeof(str));
    m->vals = malloc(sizeof(int32_t) * m->cap);
    return m->keys && m->vals;
}

// keeps the first value of a key
static void map_put(map_t * m, str key, int32_t val) {
    for (uint32_t i = hash(key.s, key.len) & (m->cap - 1);; i = (i + 1) & (m->cap - 1)) {
        if (!m->keys[i].s) {
            m->keys[i] = key;
            m->vals[i] = val;
            return;
        }
        if (m->keys[i].len == key.len && memcmp(m->keys[i].s, key.s, key.len) == 0) {
            return;
        }
    }
}

static int32_t map_get(const map_t * m, const uint8_t * s, uint32_t len) {
    for (uint32_t i = hash(s, len) & (m->cap - 1);; i = (i + 1) & (m->cap - 1)) {
        if (!m->keys[i].s) {
            return -1;
        }
        if (m->keys[i].len == len && memcmp(m->keys[i].s, s, len) == 0) {
            return m->vals[i];
        }
    }
}

// the strings of a GGUF string array
static str * string_array(const q4e_kv * kv, uint64_t * n) {
    if (!kv || kv->type != Q4E_KV_ARR || kv->arr_type != Q4E_KV_STR) {
        return NULL;
    }
    str *           out = malloc(sizeof(str) * (size_t) (kv->arr_count ? kv->arr_count : 1));
    const uint8_t * p   = kv->data;
    for (uint64_t i = 0; out && i < kv->arr_count; i++) {
        uint64_t len;
        memcpy(&len, p, 8);
        out[i] = (str) { p + 8, (uint32_t) len };
        p     += 8 + len;
    }
    *n = kv->arr_count;
    return out;
}

static const q4e_tokenizer * sort_tok;
static int by_length_desc(const void * a, const void * b) {
    const uint32_t la = sort_tok->tokens[*(const int32_t *) a].len, lb = sort_tok->tokens[*(const int32_t *) b].len;
    return la > lb ? -1 : la < lb ? 1 : (*(const int32_t *) a > *(const int32_t *) b) - (*(const int32_t *) a < *(const int32_t *) b);
}

q4e_tokenizer * q4e_tokenizer_create(const q4e_gguf * g, char * err, size_t err_size) {
    q4e_tokenizer * t = calloc(1, sizeof(*t));
    if (!t) {
        return NULL;
    }
    uint64_t       n_tok = 0, n_merges = 0;
    str *          merges = NULL;
    const q4e_kv * kv_type = q4e_gguf_find_kv(g, "tokenizer.ggml.token_type");
    t->tokens = string_array(q4e_gguf_find_kv(g, "tokenizer.ggml.tokens"), &n_tok);
    merges    = string_array(q4e_gguf_find_kv(g, "tokenizer.ggml.merges"), &n_merges);
    if (!t->tokens || !merges || !kv_type || kv_type->arr_count != n_tok || n_tok > INT32_MAX) {
        snprintf(err, err_size, "the model file has no BPE vocabulary");
        free(merges);
        q4e_tokenizer_free(t);
        return NULL;
    }
    t->n_vocab = (int) n_tok;
    t->types   = malloc(n_tok);
    t->special = malloc(sizeof(int32_t) * n_tok);
    if (!t->types || !t->special || !map_init(&t->vocab, n_tok) || !map_init(&t->merges, n_merges)) {
        free(merges);
        q4e_tokenizer_free(t);
        return NULL;
    }
    for (uint64_t i = 0; i < n_tok; i++) {
        uint64_t type = TT_NORMAL;
        q4e_kv_arr_u64(kv_type, i, &type);
        t->types[i] = (uint8_t) type;
        map_put(&t->vocab, t->tokens[i], (int32_t) i);
        if ((type == TT_CONTROL || type == TT_USER_DEFINED || type == TT_UNKNOWN) && t->tokens[i].len > 0) {
            t->special[t->n_special++] = (int32_t) i;
        }
    }
    sort_tok = t;
    qsort(t->special, (size_t) t->n_special, sizeof(int32_t), by_length_desc);
    // the rank of a merge is its position
    for (uint64_t i = 0; i < n_merges; i++) {
        map_put(&t->merges, merges[i], (int32_t) i);
    }
    free(merges);

    // GPT-2 byte mapping: printable bytes stand for themselves, the others are U+0100 and up, in order
    int n = 0;
    for (int b = 0; b < 256; b++) {
        const bool printable = (b >= 0x21 && b <= 0x7E) || (b >= 0xA1 && b <= 0xAC) || (b >= 0xAE);
        const int  cp        = printable ? b : 256 + n++;
        if (cp < 0x80) {
            t->byte_map[b][0] = (uint8_t) cp;
            t->byte_len[b]    = 1;
        } else {
            t->byte_map[b][0] = (uint8_t) (0xC0 | (cp >> 6));
            t->byte_map[b][1] = (uint8_t) (0x80 | (cp & 0x3F));
            t->byte_len[b]    = 2;
        }
    }
    return t;
}

void q4e_tokenizer_free(q4e_tokenizer * t) {
    if (!t) {
        return;
    }
    free(t->tokens);
    free(t->types);
    free(t->special);
    free(t->vocab.keys);
    free(t->vocab.vals);
    free(t->merges.keys);
    free(t->merges.vals);
    free(t);
}

static uint8_t uc_flags(uint32_t cp) {
    if (cp >= 0x110000) {
        return UC_IN;
    }
    int lo = 0, hi = q4e_unicode_n_ranges - 1;
    while (lo < hi) {
        const int mid = (lo + hi + 1) / 2;
        if (q4e_unicode_ranges[mid].start <= cp) {
            lo = mid;
        } else {
            hi = mid - 1;
        }
    }
    return q4e_unicode_ranges[lo].flags | UC_IN;
}

// growing token output
typedef struct {
    int32_t * out;
    int       max;
    int       n;
} sink;

static void emit(sink * s, int32_t id) {
    if (s->n < s->max) {
        s->out[s->n] = id;
    }
    s->n++;
}

typedef struct {
    uint32_t off;
    uint32_t len;
} sym;

typedef struct {
    uint8_t *  mapped;
    sym *      syms;
    uint8_t *  pair;
    size_t     cap;
    uint32_t * cpts;
    uint32_t * offs;
    uint8_t *  flags;
    size_t     cap_cp;
} scratch;

// one pre-token: map the bytes, then merge the pair of the lowest rank until none is left
static void bpe_word(const q4e_tokenizer * t, const uint8_t * w, size_t len, scratch * sc, sink * s) {
    if (len * 2 + 2 > sc->cap) {
        sc->cap    = len * 4 + 64;
        sc->mapped = realloc(sc->mapped, sc->cap);
        sc->syms   = realloc(sc->syms, sc->cap * sizeof(sym));
        sc->pair   = realloc(sc->pair, sc->cap + 1);
    }
    uint32_t n = 0, ns = 0;
    for (size_t i = 0; i < len; i++) {
        // one symbol per character of the mapped text
        sc->syms[ns++] = (sym) { n, t->byte_len[w[i]] };
        memcpy(sc->mapped + n, t->byte_map[w[i]], t->byte_len[w[i]]);
        n += t->byte_len[w[i]];
    }
    // a pre-token that is a vocabulary entry is one token
    const int32_t whole = map_get(&t->vocab, sc->mapped, n);
    if (whole >= 0) {
        emit(s, whole);
        return;
    }
    while (ns > 1) {
        int32_t  best_rank = -1;
        uint32_t best      = 0;
        for (uint32_t i = 0; i + 1 < ns; i++) {
            const sym a = sc->syms[i], b = sc->syms[i + 1];
            memcpy(sc->pair, sc->mapped + a.off, a.len);
            sc->pair[a.len] = ' ';
            memcpy(sc->pair + a.len + 1, sc->mapped + b.off, b.len);
            const int32_t rank = map_get(&t->merges, sc->pair, a.len + 1 + b.len);
            if (rank >= 0 && (best_rank < 0 || rank < best_rank)) {
                best_rank = rank;
                best      = i;
            }
        }
        if (best_rank < 0) {
            break;
        }
        sc->syms[best].len += sc->syms[best + 1].len;
        memmove(sc->syms + best + 1, sc->syms + best + 2, sizeof(sym) * (ns - best - 2));
        ns--;
    }
    for (uint32_t i = 0; i < ns; i++) {
        const int32_t id = map_get(&t->vocab, sc->mapped + sc->syms[i].off, sc->syms[i].len);
        if (id >= 0) {
            emit(s, id);
            continue;
        }
        // not in the vocabulary: its bytes, one by one
        for (uint32_t j = 0; j < sc->syms[i].len; j++) {
            const int32_t b = map_get(&t->vocab, sc->mapped + sc->syms[i].off + j, 1);
            if (b >= 0) {
                emit(s, b);
            }
        }
    }
}

// splits plain text into pre-tokens, as the regex of the tokenizer does:
// (?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?[\p{L}\p{M}]+|\p{N}| ?[^\s\p{L}\p{M}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+
static void tokenize_text(const q4e_tokenizer * t, const uint8_t * text, size_t len, scratch * sc, sink * s) {
    if (len + 2 > sc->cap_cp) {
        sc->cap_cp = len * 2 + 64;
        sc->cpts   = realloc(sc->cpts, sc->cap_cp * sizeof(uint32_t));
        sc->offs   = realloc(sc->offs, sc->cap_cp * sizeof(uint32_t));
        sc->flags  = realloc(sc->flags, sc->cap_cp);
    }
    size_t n = 0;
    for (size_t i = 0; i < len;) {
        const uint8_t c  = text[i];
        uint32_t      cp = 0xFFFD;
        size_t        k  = 1;
        if (c < 0x80) {
            cp = c;
        } else if ((c & 0xE0) == 0xC0 && i + 1 < len && (text[i + 1] & 0xC0) == 0x80) {
            cp = (uint32_t) (c & 0x1F) << 6 | (text[i + 1] & 0x3F);
            k  = 2;
        } else if ((c & 0xF0) == 0xE0 && i + 2 < len && (text[i + 1] & 0xC0) == 0x80 && (text[i + 2] & 0xC0) == 0x80) {
            cp = (uint32_t) (c & 0x0F) << 12 | (uint32_t) (text[i + 1] & 0x3F) << 6 | (text[i + 2] & 0x3F);
            k  = 3;
        } else if ((c & 0xF8) == 0xF0 && i + 3 < len && (text[i + 1] & 0xC0) == 0x80 && (text[i + 2] & 0xC0) == 0x80 && (text[i + 3] & 0xC0) == 0x80) {
            cp = (uint32_t) (c & 0x07) << 18 | (uint32_t) (text[i + 1] & 0x3F) << 12 | (uint32_t) (text[i + 2] & 0x3F) << 6 | (text[i + 3] & 0x3F);
            k  = 4;
        }
        sc->cpts[n]  = cp;
        sc->offs[n]  = (uint32_t) i;
        sc->flags[n] = uc_flags(cp);
        n++;
        i += k;
    }
    sc->offs[n] = (uint32_t) len;

#define CPT(p) ((p) < n ? sc->cpts[p] : 0xFFFFFFFFu)
#define FL(p)  ((p) < n ? sc->flags[p] : 0)
#define LOWER(x) ((x) >= 'A' && (x) <= 'Z' ? (x) + 32 : (x))
#define ADD(end) \
    do { \
        if ((end) > prev) { \
            bpe_word(t, text + sc->offs[prev], sc->offs[end] - sc->offs[prev], sc, s); \
        } \
        prev = (end); \
    } while (0)
    const uint8_t LMN = Q4E_UC_LETTER | Q4E_UC_MARK | Q4E_UC_NUMBER, WLMN = LMN | Q4E_UC_WHITESPACE;

    size_t prev = 0;
    for (size_t pos = 0; pos < n;) {
        const uint32_t cpt = sc->cpts[pos];
        const uint8_t  fl  = sc->flags[pos];

        if (cpt == '\'' && pos + 1 < n) {
            const uint32_t c1 = LOWER(CPT(pos + 1));
            if (c1 == 's' || c1 == 't' || c1 == 'm' || c1 == 'd') {
                pos += 2;
                ADD(pos);
                continue;
            }
            if (pos + 2 < n) {
                const uint32_t c2 = LOWER(CPT(pos + 2));
                if ((c1 == 'r' && c2 == 'e') || (c1 == 'v' && c2 == 'e') || (c1 == 'l' && c2 == 'l')) {
                    pos += 3;
                    ADD(pos);
                    continue;
                }
            }
        }

        // [^\r\n\p{L}\p{N}]?[\p{L}\p{M}]+
        if (!(cpt == '\r' || cpt == '\n' || (fl & Q4E_UC_NUMBER))) {
            if ((fl & (Q4E_UC_LETTER | Q4E_UC_MARK)) || (FL(pos + 1) & (Q4E_UC_LETTER | Q4E_UC_MARK))) {
                pos++;
                while (FL(pos) & (Q4E_UC_LETTER | Q4E_UC_MARK)) {
                    pos++;
                }
                ADD(pos);
                continue;
            }
        }

        // \p{N}
        if (fl & Q4E_UC_NUMBER) {
            pos++;
            ADD(pos);
            continue;
        }

        // <space>?[^\s\p{L}\p{M}\p{N}]+[\r\n]*
        uint8_t f2 = cpt == ' ' ? FL(pos + 1) : fl;
        if (!(f2 & WLMN)) {
            pos += cpt == ' ';
            // the macros read their argument twice: no side effects inside
            while (!(f2 & WLMN) && f2) {
                pos++;
                f2 = FL(pos);
            }
            while (CPT(pos) == '\r' || CPT(pos) == '\n') {
                pos++;
            }
            ADD(pos);
            continue;
        }

        size_t n_ws = 0, last_rn = 0;
        while (FL(pos + n_ws) & Q4E_UC_WHITESPACE) {
            const uint32_t c2 = CPT(pos + n_ws);
            if (c2 == '\r' || c2 == '\n') {
                last_rn = pos + n_ws + 1;
            }
            n_ws++;
        }

        // \s*[\r\n]+
        if (last_rn > 0) {
            pos = last_rn;
            ADD(pos);
            continue;
        }
        // \s+(?!\S)
        if (n_ws > 1 && pos + n_ws < n) {
            pos += n_ws - 1;
            ADD(pos);
            continue;
        }
        // \s+
        if (n_ws > 0) {
            pos += n_ws;
            ADD(pos);
            continue;
        }
        pos++;
        ADD(pos);
    }
#undef CPT
#undef FL
#undef LOWER
#undef ADD
}

static int tokenize_impl(const q4e_tokenizer * t, const char * text, size_t len, bool parse_special, const size_t * plain, int n_plain, int32_t * out,
                         int max) {
    const uint8_t * p  = (const uint8_t *) text;
    scratch         sc = { 0 };
    sink            s  = { out, max, 0 };

    // special tokens split the text first; the longest match at the leftmost position wins
    size_t start = 0;
    int    ir    = 0;
    for (size_t i = 0; i < len;) {
        while (ir < n_plain && i >= plain[2 * ir + 1]) {
            ir++;
        }
        // inside a plain range, and for a match that would reach into one, only user-defined tokens count
        const bool   in_plain = !parse_special || (ir < n_plain && i >= plain[2 * ir]);
        const size_t limit    = ir < n_plain && i < plain[2 * ir] ? plain[2 * ir] : len;
        int32_t      found    = -1;
        for (int k = 0; k < t->n_special; k++) {
            const int32_t id = t->special[k];
            const str     tk = t->tokens[id];
            if (t->types[id] != TT_USER_DEFINED && (in_plain || tk.len > limit - i)) {
                continue;
            }
            if (tk.s[0] == p[i] && tk.len <= len - i && memcmp(tk.s, p + i, tk.len) == 0) {
                found = id;
                break;
            }
        }
        if (found < 0) {
            i++;
            continue;
        }
        if (i > start) {
            tokenize_text(t, p + start, i - start, &sc, &s);
        }
        emit(&s, found);
        i    += t->tokens[found].len;
        start = i;
    }
    if (len > start) {
        tokenize_text(t, p + start, len - start, &sc, &s);
    }
    free(sc.mapped);
    free(sc.syms);
    free(sc.pair);
    free(sc.cpts);
    free(sc.offs);
    free(sc.flags);
    return s.n;
}

int q4e_tokenize(const q4e_tokenizer * t, const char * text, size_t len, bool parse_special, int32_t * out, int max) {
    return tokenize_impl(t, text, len, parse_special, NULL, 0, out, max);
}

int q4e_tokenize_ranges(const q4e_tokenizer * t, const char * text, size_t len, const size_t * plain, int n_plain, int32_t * out, int max) {
    return tokenize_impl(t, text, len, true, plain, n_plain, out, max);
}

int q4e_token_bytes(const q4e_tokenizer * t, int32_t id, char * buf, int cap) {
    if (id < 0 || id >= t->n_vocab) {
        return 0;
    }
    const str tk = t->tokens[id];
    if (t->types[id] != TT_NORMAL) {
        if ((int) tk.len <= cap) {
            memcpy(buf, tk.s, tk.len);
        }
        return (int) tk.len;
    }
    // undo the byte mapping
    int n = 0;
    for (uint32_t i = 0; i < tk.len;) {
        uint32_t cp = tk.s[i];
        if (cp < 0x80) {
            i++;
        } else if ((cp & 0xE0) == 0xC0 && i + 1 < tk.len) {
            cp = (cp & 0x1F) << 6 | (tk.s[i + 1] & 0x3F);
            i += 2;
        } else {
            i++;
        }
        if (cp >= 0x100) {
            cp = cp <= 0x120 ? cp - 0x100 : cp <= 0x142 ? cp - 0x121 + 0x7F : 0xAD;
        }
        if (n < cap) {
            buf[n] = (char) cp;
        }
        n++;
    }
    return n;
}

bool q4e_token_is_special(const q4e_tokenizer * t, int32_t id) {
    return id >= 0 && id < t->n_vocab && t->types[id] != TT_NORMAL;
}

int32_t q4e_token_find(const q4e_tokenizer * t, const char * text) {
    return map_get(&t->vocab, (const uint8_t *) text, (uint32_t) strlen(text));
}

int q4e_tokenizer_n_vocab(const q4e_tokenizer * t) {
    return t->n_vocab;
}

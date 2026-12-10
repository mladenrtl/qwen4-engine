#include "q4e_json.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define MAX_DEPTH 64

void q4e_buf_add(q4e_buf * b, const char * s, size_t n) {
    if (b->n + n + 1 > b->cap) {
        b->cap = (b->n + n + 1) * 2;
        b->s   = realloc(b->s, b->cap);
        if (!b->s) {
            abort();
        }
    }
    memcpy(b->s + b->n, s, n);
    b->n      += n;
    b->s[b->n] = 0;
}

void q4e_buf_str(q4e_buf * b, const char * s) {
    q4e_buf_add(b, s, strlen(s));
}

void q4e_buf_free(q4e_buf * b) {
    free(b->s);
    memset(b, 0, sizeof(*b));
}

void q4e_buf_json_str(q4e_buf * b, const char * s, size_t n) {
    q4e_buf_add(b, "\"", 1);
    for (size_t i = 0; i < n; i++) {
        const unsigned char c = (unsigned char) s[i];
        if (c == '"' || c == '\\') {
            const char e[2] = { '\\', (char) c };
            q4e_buf_add(b, e, 2);
        } else if (c == '\n') {
            q4e_buf_add(b, "\\n", 2);
        } else if (c == '\r') {
            q4e_buf_add(b, "\\r", 2);
        } else if (c == '\t') {
            q4e_buf_add(b, "\\t", 2);
        } else if (c < 0x20) {
            char u[8];
            snprintf(u, sizeof(u), "\\u%04x", c);
            q4e_buf_add(b, u, 6);
        } else {
            q4e_buf_add(b, s + i, 1);
        }
    }
    q4e_buf_add(b, "\"", 1);
}

typedef struct {
    const char * p;
    const char * end;
    const char * err;
} parser;

static void skip_ws(parser * ps) {
    while (ps->p < ps->end && (*ps->p == ' ' || *ps->p == '\n' || *ps->p == '\r' || *ps->p == '\t')) {
        ps->p++;
    }
}

static int hex4(const char * p) {
    int v = 0;
    for (int i = 0; i < 4; i++) {
        const char c = p[i];
        v = v * 16 + (c >= '0' && c <= '9' ? c - '0' : c >= 'a' && c <= 'f' ? c - 'a' + 10 : c >= 'A' && c <= 'F' ? c - 'A' + 10 : -65536);
    }
    return v;
}

static void utf8(q4e_buf * b, unsigned cp) {
    char u[4];
    if (cp < 0x80) {
        u[0] = (char) cp;
        q4e_buf_add(b, u, 1);
    } else if (cp < 0x800) {
        u[0] = (char) (0xC0 | (cp >> 6));
        u[1] = (char) (0x80 | (cp & 0x3F));
        q4e_buf_add(b, u, 2);
    } else if (cp < 0x10000) {
        u[0] = (char) (0xE0 | (cp >> 12));
        u[1] = (char) (0x80 | ((cp >> 6) & 0x3F));
        u[2] = (char) (0x80 | (cp & 0x3F));
        q4e_buf_add(b, u, 3);
    } else {
        u[0] = (char) (0xF0 | (cp >> 18));
        u[1] = (char) (0x80 | ((cp >> 12) & 0x3F));
        u[2] = (char) (0x80 | ((cp >> 6) & 0x3F));
        u[3] = (char) (0x80 | (cp & 0x3F));
        q4e_buf_add(b, u, 4);
    }
}

// the text after the opening quote; returns a new string
static char * parse_string(parser * ps, size_t * len) {
    q4e_buf b = { 0 };
    q4e_buf_add(&b, "", 0);
    for (;;) {
        if (ps->p >= ps->end) {
            ps->err = "unterminated string";
            break;
        }
        const char c = *ps->p++;
        if (c == '"') {
            *len = b.n;
            return b.s;
        }
        if (c != '\\') {
            q4e_buf_add(&b, &c, 1);
            continue;
        }
        if (ps->p >= ps->end) {
            ps->err = "bad escape";
            break;
        }
        const char e = *ps->p++;
        if (e == 'u') {
            if (ps->end - ps->p < 4 || hex4(ps->p) < 0) {
                ps->err = "bad \\u escape";
                break;
            }
            unsigned cp = (unsigned) hex4(ps->p);
            ps->p += 4;
            // a surrogate pair is one code point
            if (cp >= 0xD800 && cp < 0xDC00 && ps->end - ps->p >= 6 && ps->p[0] == '\\' && ps->p[1] == 'u' && hex4(ps->p + 2) >= 0xDC00 && hex4(ps->p + 2) < 0xE000) {
                cp = 0x10000 + ((cp - 0xD800) << 10) + ((unsigned) hex4(ps->p + 2) - 0xDC00);
                ps->p += 6;
            }
            utf8(&b, cp);
        } else {
            const char * from = "\"\\/bfnrt";
            const char * to   = "\"\\/\b\f\n\r\t";
            const char * at   = strchr(from, e);
            if (!at || e == 0) {
                ps->err = "bad escape";
                break;
            }
            q4e_buf_add(&b, to + (at - from), 1);
        }
    }
    free(b.s);
    return NULL;
}

static bool parse_value(parser * ps, q4e_json * j, int depth) {
    memset(j, 0, sizeof(*j));
    skip_ws(ps);
    if (ps->p >= ps->end || depth > MAX_DEPTH) {
        ps->err = depth > MAX_DEPTH ? "nested too deep" : "unexpected end";
        return false;
    }
    const char c = *ps->p;
    if (c == '{' || c == '[') {
        const bool obj = c == '{';
        int        cap = 0;
        j->type = obj ? Q4E_J_OBJ : Q4E_J_ARR;
        ps->p++;
        skip_ws(ps);
        if (ps->p < ps->end && *ps->p == (obj ? '}' : ']')) {
            ps->p++;
            return true;
        }
        for (;;) {
            if (j->n == cap) {
                cap      = cap ? cap * 2 : 4;
                j->items = realloc(j->items, sizeof(q4e_json) * (size_t) cap);
                if (obj) {
                    j->keys = realloc(j->keys, sizeof(char *) * (size_t) cap);
                }
                if (!j->items || (obj && !j->keys)) {
                    abort();
                }
            }
            memset(&j->items[j->n], 0, sizeof(q4e_json));
            if (obj) {
                size_t len;
                skip_ws(ps);
                if (ps->p >= ps->end || *ps->p != '"') {
                    ps->err = "expected a key";
                    return false;
                }
                ps->p++;
                j->keys[j->n] = parse_string(ps, &len);
                if (!j->keys[j->n]) {
                    return false;
                }
                j->n++; // the key is owned from here on
                skip_ws(ps);
                if (ps->p >= ps->end || *ps->p != ':') {
                    ps->err = "expected ':'";
                    return false;
                }
                ps->p++;
                if (!parse_value(ps, &j->items[j->n - 1], depth + 1)) {
                    return false;
                }
            } else {
                j->n++;
                if (!parse_value(ps, &j->items[j->n - 1], depth + 1)) {
                    return false;
                }
            }
            skip_ws(ps);
            if (ps->p < ps->end && *ps->p == ',') {
                ps->p++;
                continue;
            }
            if (ps->p < ps->end && *ps->p == (obj ? '}' : ']')) {
                ps->p++;
                return true;
            }
            ps->err = "expected ',' or the end of the list";
            return false;
        }
    }
    if (c == '"') {
        ps->p++;
        j->type = Q4E_J_STR;
        j->str  = parse_string(ps, &j->len);
        return j->str != NULL;
    }
    if ((size_t) (ps->end - ps->p) >= 4 && memcmp(ps->p, "true", 4) == 0) {
        j->type = Q4E_J_BOOL;
        j->b    = true;
        ps->p  += 4;
        return true;
    }
    if ((size_t) (ps->end - ps->p) >= 5 && memcmp(ps->p, "false", 5) == 0) {
        j->type = Q4E_J_BOOL;
        ps->p  += 5;
        return true;
    }
    if ((size_t) (ps->end - ps->p) >= 4 && memcmp(ps->p, "null", 4) == 0) {
        ps->p += 4;
        return true;
    }
    // -?(0|[1-9][0-9]*)(.[0-9]+)?([eE][+-]?[0-9]+)?  and nothing else, so that the text can be written back as it is
    const char * start = ps->p;
    const char * q     = start;
#define DIGIT(x) ((x) < ps->end && *(x) >= '0' && *(x) <= '9')
    bool ok = true;
    if (q < ps->end && *q == '-') {
        q++;
    }
    if (DIGIT(q) && *q == '0') {
        q++;
    } else if (DIGIT(q)) {
        while (DIGIT(q)) {
            q++;
        }
    } else {
        ok = false;
    }
    if (ok && q < ps->end && *q == '.') {
        q++;
        ok = DIGIT(q);
        while (DIGIT(q)) {
            q++;
        }
    }
    if (ok && q < ps->end && (*q == 'e' || *q == 'E')) {
        q++;
        if (q < ps->end && (*q == '+' || *q == '-')) {
            q++;
        }
        ok = DIGIT(q);
        while (DIGIT(q)) {
            q++;
        }
    }
#undef DIGIT
    if (!ok || q - start > 63) {
        ps->err = "unexpected character";
        return false;
    }
    ps->p = q;
    j->type = Q4E_J_NUM;
    j->len  = (size_t) (ps->p - start);
    j->str  = malloc(j->len + 1);
    memcpy(j->str, start, j->len);
    j->str[j->len] = 0;
    char * end;
    j->num = strtod(j->str, &end);
    if (*end != 0) {
        ps->err = "bad number";
        return false;
    }
    return true;
}

static void free_value(q4e_json * j) {
    for (int i = 0; i < j->n; i++) {
        free_value(&j->items[i]);
        if (j->keys) {
            free(j->keys[i]);
        }
    }
    free(j->items);
    free(j->keys);
    free(j->str);
}

q4e_json * q4e_json_parse(const char * text, size_t len, char * err, size_t err_size) {
    parser     ps = { text, text + len, NULL };
    q4e_json * j  = calloc(1, sizeof(*j));
    if (!j) {
        return NULL;
    }
    bool ok = parse_value(&ps, j, 0);
    skip_ws(&ps);
    if (ok && ps.p != ps.end) {
        ps.err = "text after the value";
        ok     = false;
    }
    if (!ok) {
        snprintf(err, err_size, "JSON: %s at byte %ld", ps.err ? ps.err : "error", (long) (ps.p - text));
        q4e_json_free(j);
        return NULL;
    }
    return j;
}

void q4e_json_free(q4e_json * j) {
    if (j) {
        free_value(j);
        free(j);
    }
}

const q4e_json * q4e_json_get(const q4e_json * obj, const char * key) {
    if (!obj || obj->type != Q4E_J_OBJ) {
        return NULL;
    }
    for (int i = 0; i < obj->n; i++) {
        if (strcmp(obj->keys[i], key) == 0) {
            return &obj->items[i];
        }
    }
    return NULL;
}

const char * q4e_json_get_str(const q4e_json * obj, const char * key) {
    const q4e_json * v = q4e_json_get(obj, key);
    return v && v->type == Q4E_J_STR ? v->str : NULL;
}

void q4e_json_write(q4e_buf * b, const q4e_json * j, bool spaced) {
    switch (j->type) {
        case Q4E_J_NULL: q4e_buf_str(b, "null"); break;
        case Q4E_J_BOOL: q4e_buf_str(b, j->b ? "true" : "false"); break;
        case Q4E_J_NUM:  q4e_buf_add(b, j->str, j->len); break;
        case Q4E_J_STR:  q4e_buf_json_str(b, j->str, j->len); break;
        case Q4E_J_ARR:
        case Q4E_J_OBJ:
            q4e_buf_str(b, j->type == Q4E_J_OBJ ? "{" : "[");
            for (int i = 0; i < j->n; i++) {
                if (i > 0) {
                    q4e_buf_str(b, spaced ? ", " : ",");
                }
                if (j->type == Q4E_J_OBJ) {
                    q4e_buf_json_str(b, j->keys[i], strlen(j->keys[i]));
                    q4e_buf_str(b, spaced ? ": " : ":");
                }
                q4e_json_write(b, &j->items[i], spaced);
            }
            q4e_buf_str(b, j->type == Q4E_J_OBJ ? "}" : "]");
            break;
    }
}

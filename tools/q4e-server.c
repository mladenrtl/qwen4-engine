// HTTP server with the OpenAI-style chat API for the engine: one model, one request at a time
// usage: q4e-server MODEL.gguf [--host 127.0.0.1] [--port 8080] [--ctx N] [--limit GIB] [--think] [--api-key KEY] [--cors ORIGIN] [--coarse] [--no-gpu] [--chunk N] [--snapshots DIR] [--snapshot-gb N]
//   GET  /health, GET /v1/models, POST /v1/chat/completions (messages, tools, stream, max_tokens, temperature, top_p, top_k,
//   min_p, presence_penalty, seed, stop, reasoning_effort or enable_thinking, tool_choice "auto" or "none")
// --ctx N  the context in tokens, default 40960 (reported by /v1/models as context_length and max_model_len)
// --think  answers reason first unless the request says otherwise; --cors allows one browser origin ("*" for any)
// the context of the last conversation is kept: a request that continues it only evaluates the new messages
// --snapshots DIR (default ~/.cache/q4e-engine/snapshots) and --snapshot-gb N (default 4, 0 turns them off): the state
// at message boundaries of long prompts is saved there, and a new request that starts with the same tokens resumes from it
#include "q4e_chat.h"
#include "q4e_ctx.h"
#include "q4e_sample.h"

#include <arpa/inet.h>
#include <errno.h>
#include <netinet/in.h>
#include <netinet/tcp.h>
#include <signal.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <strings.h>
#include <dirent.h>
#include <fcntl.h>
#include <sys/socket.h>
#include <sys/stat.h>
#include <sys/time.h>
#include <time.h>
#include <unistd.h>

#define MODEL_ID    "qwen4-35b-a3b"
#define MAX_HEADER  (64 << 10)
#define MAX_BODY    (64 << 20)
#define MAX_CALLS   32
#define MAX_STOPS   8
#define PROMPT_SLICE 256 // fewest prompt tokens per progress line; with the GPU a slice is one 512-token chunk (q4e_ctx_chunk)
#define SNAP_MAGIC   0x50453451u // "Q4EP"
#define SNAP_GAP     512  // fewest tokens between two snapshots of one prompt
#define SNAP_EVERY   2048 // a snapshot at least this often inside one long message
#define MAX_SNAPS    256
#define SNAPS_PER_REQUEST 3 // early save points per prompt, plus the start of its final message, which is always saved

typedef struct {
    char *    path;
    int       n;
    int32_t * tokens;
    uint64_t  bytes;
    time_t    used;
} snapshot;

typedef struct {
    q4e_model *     m;
    q4e_tokenizer * tok;
    q4e_ctx *       c;
    int             n_ctx;
    bool            think_default;
    const char *    api_key;
    const char *    cors;

    int32_t * hist; // every token in the context
    int32_t   im_end, eos, end_think, tool_call;

    // the last answer, to continue its conversation without evaluating it again
    int           n_prompt_last; // tokens in the context before the answer
    bool          have_last;
    q4e_buf       last_content;
    q4e_tool_call last_calls[MAX_CALLS];
    int           n_last_calls;
    uint64_t      n_requests;

    // saved states, newest use last
    char *   snap_dir;
    uint64_t snap_max; // bytes on disk, 0 when off
    uint64_t model_id;
    int32_t  im_start;
    snapshot snaps[MAX_SNAPS];
    int      n_snaps;
} server;

static volatile sig_atomic_t quit = 0;

static void on_signal(int sig) {
    (void) sig;
    quit = 1;
}

static double now_s(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return ts.tv_sec + ts.tv_nsec / 1e9;
}

static bool send_all(int fd, const char * s, size_t n) {
    while (n > 0) {
        const ssize_t w = send(fd, s, n, 0);
        if (w <= 0) {
            if (w < 0 && errno == EINTR) {
                continue;
            }
            return false;
        }
        s += w;
        n -= (size_t) w;
    }
    return true;
}

// true if the client closed the connection
static bool client_gone(int fd) {
    char          b;
    const ssize_t r = recv(fd, &b, 1, MSG_PEEK | MSG_DONTWAIT);
    return r == 0 || (r < 0 && errno != EAGAIN && errno != EWOULDBLOCK && errno != EINTR);
}

static void cors_headers(const server * s, q4e_buf * h) {
    if (s->cors) {
        q4e_buf_str(h, "Access-Control-Allow-Origin: ");
        q4e_buf_str(h, s->cors);
        q4e_buf_str(h, "\r\nAccess-Control-Allow-Headers: Content-Type, Authorization\r\nAccess-Control-Allow-Methods: GET, POST, OPTIONS\r\n");
    }
}

static bool respond(const server * s, int fd, int status, const char * reason, const char * body) {
    q4e_buf h = { 0 };
    char    line[128];
    snprintf(line, sizeof(line), "HTTP/1.1 %d %s\r\nContent-Type: application/json\r\nContent-Length: %zu\r\nConnection: close\r\n", status, reason,
             strlen(body));
    q4e_buf_str(&h, line);
    cors_headers(s, &h);
    q4e_buf_str(&h, "\r\n");
    q4e_buf_str(&h, body);
    const bool ok = send_all(fd, h.s, h.n);
    q4e_buf_free(&h);
    return ok;
}

static bool respond_error(const server * s, int fd, int status, const char * reason, const char * type, const char * code, const char * message) {
    q4e_buf b = { 0 };
    q4e_buf_str(&b, "{\"error\":{\"message\":");
    q4e_buf_json_str(&b, message, strlen(message));
    q4e_buf_str(&b, ",\"type\":");
    q4e_buf_json_str(&b, type, strlen(type));
    q4e_buf_str(&b, ",\"code\":");
    q4e_buf_json_str(&b, code, strlen(code));
    q4e_buf_str(&b, "}}");
    const bool ok = respond(s, fd, status, reason, b.s);
    q4e_buf_free(&b);
    return ok;
}

// the start of a streamed reply; sent before the prompt is evaluated, so clients that time out
// waiting for headers (the OpenAI SDKs) see the request as started
static bool send_stream_headers(const server * s, int fd) {
    q4e_buf h = { 0 };
    q4e_buf_str(&h, "HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nCache-Control: no-cache\r\nConnection: close\r\n");
    cors_headers(s, &h);
    q4e_buf_str(&h, "\r\n");
    const bool ok = send_all(fd, h.s, h.n);
    q4e_buf_free(&h);
    return ok;
}

// an error after the stream has started, as an event the OpenAI SDKs raise as an error
static void stream_error(int fd, const char * type, const char * code, const char * message) {
    q4e_buf b = { 0 };
    q4e_buf_str(&b, "data: {\"error\":{\"message\":");
    q4e_buf_json_str(&b, message, strlen(message));
    q4e_buf_str(&b, ",\"type\":");
    q4e_buf_json_str(&b, type, strlen(type));
    q4e_buf_str(&b, ",\"code\":");
    q4e_buf_json_str(&b, code, strlen(code));
    q4e_buf_str(&b, "}}\n\n");
    send_all(fd, b.s, b.n);
    q4e_buf_free(&b);
}

// the length of the longest prefix of s[0..n) that does not end inside a UTF-8 character
static size_t utf8_whole(const char * s, size_t n) {
    size_t i = n;
    while (i > 0 && n - i < 4 && ((unsigned char) s[i - 1] & 0xC0) == 0x80) {
        i--;
    }
    if (i == 0) {
        return n;
    }
    const unsigned char lead = (unsigned char) s[i - 1];
    const size_t        need = lead >= 0xF0 ? 4 : lead >= 0xE0 ? 3 : lead >= 0xC0 ? 2 : 1;
    return n - (i - 1) >= need ? n : i - 1;
}

static bool num_field(const q4e_json * obj, const char * key, double * out) {
    const q4e_json * v = q4e_json_get(obj, key);
    if (!v || v->type != Q4E_J_NUM) {
        return false;
    }
    *out = v->num;
    return true;
}

static void trimmed(const char * s, size_t * a, size_t * e) {
    *a = 0;
    *e = s ? strlen(s) : 0;
    while (*a < *e && strchr(" \n\r\t", s[*a])) {
        (*a)++;
    }
    while (*e > *a && strchr(" \n\r\t", s[*e - 1])) {
        (*e)--;
    }
}

// compact JSON of a tool call's arguments, from a string or an object; empty for none
static void args_text(q4e_buf * b, const q4e_json * args) {
    char err[64];
    q4e_buf_add(b, "", 0);
    if (args && args->type == Q4E_J_OBJ) {
        q4e_json_write(b, args, false);
    } else if (args && args->type == Q4E_J_STR) {
        q4e_json * parsed = q4e_json_parse(args->str, args->len, err, sizeof(err));
        if (parsed) {
            q4e_json_write(b, parsed, false);
        } else {
            q4e_buf_add(b, args->str, args->len);
        }
        q4e_json_free(parsed);
    }
}

// true if an assistant message of a request is the answer that this server gave last
static bool is_last_answer(const server * s, const q4e_json * msg) {
    q4e_buf text = { 0 };
    q4e_buf_add(&text, "", 0);
    const q4e_json * content = q4e_json_get(msg, "content");
    if (content && content->type == Q4E_J_STR) {
        q4e_buf_add(&text, content->str, content->len);
    } else if (content && content->type == Q4E_J_ARR) {
        for (int i = 0; i < content->n; i++) {
            const char * part = q4e_json_get_str(&content->items[i], "text");
            if (part) {
                q4e_buf_str(&text, part);
            }
        }
    }
    size_t a, e, la, le;
    trimmed(text.s, &a, &e);
    trimmed(s->last_content.s, &la, &le);
    bool same = e - a == le - la && memcmp(text.s + a, s->last_content.s ? s->last_content.s + la : "", e - a) == 0;
    q4e_buf_free(&text);

    const q4e_json * calls = q4e_json_get(msg, "tool_calls");
    const int        n     = calls && calls->type == Q4E_J_ARR ? calls->n : 0;
    same = same && n == s->n_last_calls;
    for (int i = 0; same && i < n; i++) {
        const q4e_json * fn   = q4e_json_get(&calls->items[i], "function");
        const char *     name = q4e_json_get_str(fn ? fn : &calls->items[i], "name");
        q4e_buf          args = { 0 };
        args_text(&args, q4e_json_get(fn ? fn : &calls->items[i], "arguments"));
        same = name && strcmp(name, s->last_calls[i].name) == 0 && strcmp(args.s, s->last_calls[i].args) == 0;
        q4e_buf_free(&args);
    }
    return same;
}

// what has to be evaluated for a request: the tokens after the part of the conversation that is already in the context
// returns false with a message in err; n_cached is the number of context tokens that are kept
//
// snapshots: [magic, model id, n, tokens] then the engine state
//

static uint64_t fnv64(const void * p, size_t n, uint64_t h) {
    const uint8_t * b = p;
    for (size_t i = 0; i < n; i++) {
        h = (h ^ b[i]) * 0x100000001b3ull;
    }
    return h;
}

static uint64_t snap_bytes(const server * s) {
    uint64_t t = 0;
    for (int i = 0; i < s->n_snaps; i++) {
        t += s->snaps[i].bytes;
    }
    return t;
}

static void snap_drop(server * s, int i, bool remove_file) {
    if (remove_file) {
        unlink(s->snaps[i].path);
    }
    free(s->snaps[i].path);
    free(s->snaps[i].tokens);
    s->snaps[i] = s->snaps[--s->n_snaps];
}

// the least recently used files go until the total fits; the entry with the tokens `keep` stays
static void snap_trim(server * s, uint64_t max, const int32_t * keep) {
    while (snap_bytes(s) > max) {
        int old = -1;
        for (int i = 0; i < s->n_snaps; i++) {
            if (s->snaps[i].tokens != keep || !keep) {
                old = old < 0 || s->snaps[i].used < s->snaps[old].used ? i : old;
            }
        }
        if (old < 0) {
            return;
        }
        snap_drop(s, old, true);
    }
}

// reads the header; the tokens are returned in *tokens when asked
static bool snap_header(const server * s, FILE * f, int * n, int32_t ** tokens) {
    uint32_t magic = 0;
    uint64_t model = 0;
    if (fread(&magic, 4, 1, f) != 1 || fread(&model, 8, 1, f) != 1 || fread(n, 4, 1, f) != 1 || magic != SNAP_MAGIC || model != s->model_id || *n <= 0 ||
        *n > s->n_ctx) {
        return false;
    }
    if (!tokens) {
        return fseek(f, (long) sizeof(int32_t) * *n, SEEK_CUR) == 0;
    }
    *tokens = malloc(sizeof(int32_t) * (size_t) *n);
    if (*tokens && fread(*tokens, sizeof(int32_t), (size_t) *n, f) == (size_t) *n) {
        return true;
    }
    free(*tokens);
    *tokens = NULL;
    return false;
}

// every snapshot file in the folder: usable ones with their tokens, the others (another model or input mode, a larger
// context) only with their size, so they count against the limit and are the first to go; half-written files are removed
static void snap_index(server * s) {
    DIR * d = opendir(s->snap_dir);
    for (struct dirent * e; d && (e = readdir(d));) {
        const size_t len = strlen(e->d_name);
        const bool   tmp = len > 9 && strcmp(e->d_name + len - 9, ".q4es.tmp") == 0;
        if (!tmp && (len < 6 || strcmp(e->d_name + len - 5, ".q4es") != 0)) {
            continue;
        }
        char * path = malloc(strlen(s->snap_dir) + len + 2);
        sprintf(path, "%s/%s", s->snap_dir, e->d_name);
        if (tmp || s->n_snaps == MAX_SNAPS) {
            unlink(path);
            free(path);
            continue;
        }
        FILE *      f = fopen(path, "rb");
        struct stat st;
        snapshot    sn = { path, 0, NULL, 0, 0 };
        if (!f || fstat(fileno(f), &st) != 0) {
            free(path);
        } else {
            if (!snap_header(s, f, &sn.n, &sn.tokens)) {
                sn.n    = 0;
                st.st_mtime = 0; // unusable here: gone first
            }
            sn.bytes = (uint64_t) st.st_size;
            sn.used  = st.st_mtime;
            s->snaps[s->n_snaps++] = sn;
        }
        if (f) {
            fclose(f);
        }
    }
    if (d) {
        closedir(d);
    }
    snap_trim(s, s->snap_max, NULL);
}

// the longest snapshot that is a beginning of the prompt, shorter than it, or -1
static int snap_find(const server * s, const int32_t * ids, int n) {
    int best = -1;
    for (int i = 0; i < s->n_snaps; i++) {
        const snapshot * sn = &s->snaps[i];
        if (sn->tokens && sn->n < n && (best < 0 || sn->n > s->snaps[best].n) && memcmp(sn->tokens, ids, sizeof(int32_t) * (size_t) sn->n) == 0) {
            best = i;
        }
    }
    return best;
}

static void snap_save(server * s) {
    const int       n   = q4e_n_past(s->c);
    const int32_t * ids = q4e_ctx_tokens(s->c);
    for (int i = 0; i < s->n_snaps; i++) {
        if (s->snaps[i].tokens && s->snaps[i].n == n && memcmp(s->snaps[i].tokens, ids, sizeof(int32_t) * (size_t) n) == 0) {
            return;
        }
    }
    const double t0 = now_s();
    char *       path = malloc(strlen(s->snap_dir) + 64), *tmp = malloc(strlen(s->snap_dir) + 72);
    sprintf(path, "%s/%016llx-%d.q4es", s->snap_dir, (unsigned long long) fnv64(ids, sizeof(int32_t) * (size_t) n, 0xcbf29ce484222325ull), n);
    sprintf(tmp, "%s.tmp", path);
    FILE *         f     = fopen(tmp, "wb");
    const uint32_t magic = SNAP_MAGIC;
    if (f) {
        fcntl(fileno(f), F_NOCACHE, 1); // the file must not take memory from the experts
    }
    bool ok = f && fwrite(&magic, 4, 1, f) == 1 && fwrite(&s->model_id, 8, 1, f) == 1 && fwrite(&n, 4, 1, f) == 1 &&
              fwrite(ids, sizeof(int32_t), (size_t) n, f) == (size_t) n && q4e_ctx_write(s->c, f);
    struct stat st = { 0 };
    ok = ok && fstat(fileno(f), &st) == 0;
    ok = (f ? fclose(f) == 0 : false) && ok && rename(tmp, path) == 0;
    if (!ok) {
        unlink(tmp);
        fprintf(stderr, "snapshot: cannot write %s\n", path);
        free(path);
        free(tmp);
        return;
    }
    free(tmp);
    // another prompt whose tokens hash to the same name: its file was just replaced
    for (int i = 0; i < s->n_snaps; i++) {
        if (strcmp(s->snaps[i].path, path) == 0) {
            snap_drop(s, i, false);
            break;
        }
    }
    if (s->n_snaps == MAX_SNAPS) {
        int old = 0;
        for (int i = 1; i < s->n_snaps; i++) {
            old = s->snaps[i].used < s->snaps[old].used ? i : old;
        }
        snap_drop(s, old, true);
    }
    snapshot sn = { path, n, malloc(sizeof(int32_t) * (size_t) n), (uint64_t) st.st_size, time(NULL) };
    memcpy(sn.tokens, ids, sizeof(int32_t) * (size_t) n);
    s->snaps[s->n_snaps++] = sn;
    snap_trim(s, s->snap_max, sn.tokens);
    fprintf(stderr, "snapshot: saved %d tokens (%.0f MiB) in %.1f s\n", n, st.st_size / 1048576.0, now_s() - t0);
}

static bool snap_restore(server * s, int i) {
    snapshot *   sn = &s->snaps[i];
    const double t0 = now_s();
    FILE *       f  = fopen(sn->path, "rb");
    int          n  = 0;
    if (f) {
        fcntl(fileno(f), F_NOCACHE, 1);
    }
    const bool ok = f && snap_header(s, f, &n, NULL) && n == sn->n && q4e_ctx_read(s->c, f) && q4e_n_past(s->c) == n &&
                    memcmp(q4e_ctx_tokens(s->c), sn->tokens, sizeof(int32_t) * (size_t) n) == 0;
    if (f) {
        fclose(f);
    }
    if (!ok) {
        fprintf(stderr, "snapshot: cannot read %s, removed\n", sn->path);
        q4e_ctx_reset(s->c);
        snap_drop(s, i, true);
        return false;
    }
    memcpy(s->hist, sn->tokens, sizeof(int32_t) * (size_t) n);
    sn->used = time(NULL);
    utimes(sn->path, NULL);
    fprintf(stderr, "snapshot: resumed %d tokens in %.1f s\n", n, now_s() - t0);
    return true;
}

static bool plan_prompt(server * s, const q4e_json * messages, const q4e_json * tools, const char * effort, q4e_tokens * todo, int * n_cached, int * snap,
                        bool * whole, char * err, size_t err_size) {
    const int n_past = q4e_n_past(s->c);
    todo->n = 0;
    *snap   = -1;
    *whole  = false; // true when the prompt was rendered whole, so its beginning can be shared with other requests

    // the conversation of the last answer, continued: the answer is in the context exactly as it was generated
    int k = -1;
    for (int i = messages->n - 1; i >= 0 && k < 0; i--) {
        const char * role = q4e_json_get_str(&messages->items[i], "role");
        if (role && strcmp(role, "assistant") == 0) {
            k = i;
        }
    }
    if (s->have_last && k >= 0 && k + 1 < messages->n && is_last_answer(s, &messages->items[k])) {
        q4e_json   head   = *messages;
        q4e_tokens before = { 0 };
        head.n = k;
        const bool same = q4e_chat_render(&before, s->tok, &head, tools, effort, err, err_size) && before.n == s->n_prompt_last &&
                          memcmp(before.ids, s->hist, sizeof(int32_t) * (size_t) before.n) == 0;
        q4e_tokens_free(&before);
        err[0] = 0;
        if (same) {
            *n_cached = n_past;
            return q4e_chat_end(todo, s->tok) && q4e_chat_render_tail(todo, s->tok, messages, k + 1, err, err_size) &&
                   q4e_chat_generation(todo, s->tok, strcmp(effort, "off") != 0);
        }
    }

    // otherwise the whole prompt: kept if the context is its beginning, else the context starts again
    *whole         = true;
    q4e_tokens all = { 0 };
    if (!q4e_chat_render(&all, s->tok, messages, tools, effort, err, err_size)) {
        q4e_tokens_free(&all);
        return false;
    }
    const bool prefix = n_past > 0 && n_past < all.n && memcmp(all.ids, s->hist, sizeof(int32_t) * (size_t) n_past) == 0;
    *n_cached = prefix ? n_past : 0;
    // a saved state that covers more of the prompt than the context does
    const int j = snap_find(s, all.ids, all.n);
    if (j >= 0 && s->snaps[j].n > *n_cached) {
        *snap     = j;
        *n_cached = s->snaps[j].n;
    }
    todo->cap = all.n - *n_cached;
    todo->ids = malloc(sizeof(int32_t) * (size_t) (todo->cap > 0 ? todo->cap : 1));
    todo->n   = todo->cap;
    memcpy(todo->ids, all.ids + *n_cached, sizeof(int32_t) * (size_t) todo->n);
    q4e_tokens_free(&all);
    return true;
}

typedef struct {
    const server * s;
    int            fd;
    bool           stream;
    bool           alive;
    char           id[48];
    long           created;
} reply;

// one streamed event: a chunk with a delta, or the final ones
static void send_chunk(reply * r, const char * delta, const char * finish) {
    if (!r->alive) {
        return;
    }
    q4e_buf b = { 0 };
    char    head[256];
    snprintf(head, sizeof(head), "data: {\"id\":\"%s\",\"object\":\"chat.completion.chunk\",\"created\":%ld,\"model\":\"" MODEL_ID "\",\"choices\":[{\"index\":0,\"delta\":",
             r->id, r->created);
    q4e_buf_str(&b, head);
    q4e_buf_str(&b, delta);
    q4e_buf_str(&b, ",\"finish_reason\":");
    if (finish) {
        q4e_buf_json_str(&b, finish, strlen(finish));
    } else {
        q4e_buf_str(&b, "null");
    }
    q4e_buf_str(&b, "}]}\n\n");
    r->alive = send_all(r->fd, b.s, b.n);
    q4e_buf_free(&b);
}

// streams the new whole characters of a text; sent is how far it got, hold is kept back for a stop text that may still come
static void stream_text(reply * r, const char * field, const q4e_buf * text, size_t * sent, size_t hold) {
    if (!r->stream || !text->s) {
        return;
    }
    const size_t limit = text->n > hold ? text->n - hold : 0;
    const size_t upto  = limit > *sent ? *sent + utf8_whole(text->s + *sent, limit - *sent) : *sent;
    if (upto <= *sent) {
        return;
    }
    q4e_buf d = { 0 };
    q4e_buf_str(&d, "{\"");
    q4e_buf_str(&d, field);
    q4e_buf_str(&d, "\":");
    q4e_buf_json_str(&d, text->s + *sent, upto - *sent);
    q4e_buf_str(&d, "}");
    send_chunk(r, d.s, NULL);
    q4e_buf_free(&d);
    *sent = upto;
}

static void write_calls(q4e_buf * b, const q4e_tool_call * calls, int n, const char * id, bool with_index) {
    q4e_buf_str(b, "[");
    for (int i = 0; i < n; i++) {
        char head[96];
        if (with_index) {
            snprintf(head, sizeof(head), "%s{\"index\":%d,\"id\":\"call_%s_%d\",\"type\":\"function\",\"function\":{\"name\":", i ? "," : "", i, id + 9, i);
        } else {
            snprintf(head, sizeof(head), "%s{\"id\":\"call_%s_%d\",\"type\":\"function\",\"function\":{\"name\":", i ? "," : "", id + 9, i);
        }
        q4e_buf_str(b, head);
        q4e_buf_json_str(b, calls[i].name, strlen(calls[i].name));
        q4e_buf_str(b, ",\"arguments\":");
        q4e_buf_json_str(b, calls[i].args, strlen(calls[i].args));
        q4e_buf_str(b, "}}");
    }
    q4e_buf_str(b, "]");
}

static void chat_completions(server * s, int fd, const char * body, size_t body_len) {
    char       err[256] = { 0 };
    q4e_json * req = q4e_json_parse(body, body_len, err, sizeof(err));
    if (!req || req->type != Q4E_J_OBJ) {
        respond_error(s, fd, 400, "Bad Request", "invalid_request_error", "invalid_json", req ? "the body must be a JSON object" : err);
        q4e_json_free(req);
        return;
    }
    const q4e_json * messages = q4e_json_get(req, "messages");
    const q4e_json * tools    = q4e_json_get(req, "tools");
    const q4e_json * choice   = q4e_json_get(req, "tool_choice");
    const q4e_json * kwargs   = q4e_json_get(req, "chat_template_kwargs");
    const q4e_json * stop     = q4e_json_get(req, "stop");
    const q4e_json * v;
    double           x;
    const char *     bad = NULL;

    if (!messages || messages->type != Q4E_J_ARR || messages->n == 0) {
        bad = "messages must be a list with at least one message";
    } else if (tools && tools->type != Q4E_J_ARR && tools->type != Q4E_J_NULL) {
        bad = "tools must be a list";
    } else if (num_field(req, "n", &x) && x != 1) {
        bad = "only n = 1 is supported";
    } else if (choice && choice->type == Q4E_J_STR && strcmp(choice->str, "none") == 0) {
        tools = NULL;
    } else if (choice && !(choice->type == Q4E_J_STR && strcmp(choice->str, "auto") == 0) && choice->type != Q4E_J_NULL) {
        bad = "tool_choice supports only \"auto\" and \"none\"";
    }
    if (tools && (tools->type != Q4E_J_ARR || tools->n == 0)) {
        tools = NULL;
    }

    // reasoning: off unless the request, or the server default, asks for it
    const char * effort = s->think_default ? "high" : "off";
    for (int pass = 0; pass < 2; pass++) {
        const q4e_json * src = pass == 0 ? kwargs : req;
        if ((v = q4e_json_get(src, "enable_thinking")) && v->type == Q4E_J_BOOL) {
            effort = v->b ? "high" : "off";
        }
        const char * e = q4e_json_get_str(src, "reasoning_effort");
        if (e) {
            effort = strcmp(e, "xhigh") == 0 ? "xhigh" : strcmp(e, "low") == 0 ? "low" : strcmp(e, "high") == 0 || strcmp(e, "medium") == 0 ? "high" :
                     strcmp(e, "off") == 0 || strcmp(e, "none") == 0 || strcmp(e, "minimal") == 0 ? "off" : NULL;
            if (!effort) {
                bad    = "reasoning_effort must be one of off, none, minimal, low, medium, high, xhigh";
                effort = "off";
            }
        }
    }
    const bool thinking = strcmp(effort, "off") != 0;

    // sampling: the settings recommended for the model, changed by what the request gives
    q4e_sample_params sp = q4e_sample_params_default();
    if (thinking) {
        sp.temp             = 1.0f;
        sp.top_p            = 0.95f;
        sp.presence_penalty = 0.0f;
    }
    if (num_field(req, "temperature", &x)) {
        sp.temp = (float) x;
    }
    if (num_field(req, "top_p", &x)) {
        sp.top_p = (float) x;
    }
    if (num_field(req, "top_k", &x)) {
        sp.top_k = (int) x;
    }
    if (num_field(req, "min_p", &x)) {
        sp.min_p = (float) x;
    }
    if (num_field(req, "presence_penalty", &x)) {
        sp.presence_penalty = (float) x;
    }
    uint64_t rng = ((uint64_t) time(NULL) << 20) ^ (s->n_requests * 0x9E3779B97F4A7C15ull);
    if (num_field(req, "seed", &x)) {
        rng = (uint64_t) (int64_t) x * 0x9E3779B97F4A7C15ull + 1;
    }
    int max_tokens = -1;
    if (num_field(req, "max_completion_tokens", &x) || num_field(req, "max_tokens", &x)) {
        max_tokens = (int) x;
    }
    const char * stops[MAX_STOPS];
    int          n_stops = 0;
    size_t       hold    = 0;
    if (stop && stop->type == Q4E_J_STR && stop->len > 0) {
        stops[n_stops++] = stop->str;
    } else if (stop && stop->type == Q4E_J_ARR) {
        for (int i = 0; i < stop->n && n_stops < MAX_STOPS; i++) {
            if (stop->items[i].type == Q4E_J_STR && stop->items[i].len > 0) {
                stops[n_stops++] = stop->items[i].str;
            }
        }
    }
    for (int i = 0; i < n_stops; i++) {
        hold = strlen(stops[i]) - 1 > hold ? strlen(stops[i]) - 1 : hold;
    }
    const bool stream = (v = q4e_json_get(req, "stream")) && v->type == Q4E_J_BOOL && v->b;
    const bool usage_chunk = (v = q4e_json_get(q4e_json_get(req, "stream_options"), "include_usage")) && v->type == Q4E_J_BOOL && v->b;

    q4e_tokens todo = { 0 };
    int        n_cached = 0, snap = -1;
    bool       whole    = false;
    if (!bad && !plan_prompt(s, messages, tools, effort, &todo, &n_cached, &snap, &whole, err, sizeof(err))) {
        bad = err;
    }
    if (bad) {
        respond_error(s, fd, 400, "Bad Request", "invalid_request_error", "invalid_request", bad);
        q4e_tokens_free(&todo);
        q4e_json_free(req);
        return;
    }
    const int n_prompt = n_cached + todo.n;
    if (n_prompt + 8 > s->n_ctx) {
        snprintf(err, sizeof(err), "the prompt has %d tokens, the context holds %d", n_prompt, s->n_ctx);
        respond_error(s, fd, 400, "Bad Request", "invalid_request_error", "context_length_exceeded", err);
        q4e_tokens_free(&todo);
        q4e_json_free(req);
        return;
    }

    // from here on the context changes; the last answer is no longer what it holds
    s->have_last = false;
    // a snapshot that cannot be read is removed; then the prompt is planned again without it
    while (snap >= 0 && !snap_restore(s, snap)) {
        q4e_tokens_free(&todo);
        if (!plan_prompt(s, messages, tools, effort, &todo, &n_cached, &snap, &whole, err, sizeof(err))) {
            respond_error(s, fd, 400, "Bad Request", "invalid_request_error", "invalid_request", err);
            q4e_tokens_free(&todo);
            q4e_json_free(req);
            return;
        }
    }
    if (snap < 0 && n_cached == 0) {
        q4e_ctx_reset(s->c);
    }
    fprintf(stderr, "request: %d messages, %d tools, prompt %d tokens (%d reused, %d to evaluate)\n", messages->n,
            tools && tools->type == Q4E_J_ARR ? tools->n : 0, n_prompt, n_cached, todo.n);
    if (stream && !send_stream_headers(s, fd)) {
        // the client is gone already; the context is the planned beginning (maybe resumed from a snapshot), and hist matches it
        q4e_tokens_free(&todo);
        q4e_json_free(req);
        return;
    }
    const double t0 = now_s();
    memcpy(s->hist + q4e_n_past(s->c), todo.ids, sizeof(int32_t) * (size_t) todo.n);
    // evaluated in slices, so a long prompt reports progress and stops when the client leaves; a slice also ends
    // where a message starts, to save the state there for later requests with the same beginning
    // snapshots only of a prompt rendered whole: the tail of a continued conversation, rendered from the answer as it was
    // generated, is a beginning no new request repeats
    // the save points are chosen up front: the start of the final message (the end of what a new conversation with
    // the same beginning repeats) always, and before it the first few message starts or SNAP_EVERY points
    int cut[SNAPS_PER_REQUEST + 1], n_cut = 0, ci = 0;
    if (s->snap_max && whole) {
        // the last message start is the header of the answer to generate; the one before it starts the final message
        int last = 0, seen = 0;
        for (int k = todo.n - 1; k >= SNAP_GAP; k--) {
            if (todo.ids[k] == s->im_start && ++seen == 2) {
                last = k;
                break;
            }
        }
        for (int k = 1, prev = 0; last && k <= last - SNAP_GAP && n_cut < SNAPS_PER_REQUEST; k++) {
            if ((todo.ids[k] == s->im_start && k - prev >= SNAP_GAP) || k - prev >= SNAP_EVERY) {
                cut[n_cut++] = prev = k;
            }
        }
        if (last) {
            cut[n_cut++] = last;
        }
    }
    const int chunk = q4e_ctx_chunk(s->c), slice = chunk > PROMPT_SLICE ? chunk : PROMPT_SLICE;
    for (int done = 0; done < todo.n;) {
        int n = todo.n - done < slice ? todo.n - done : slice;
        if (ci < n_cut && cut[ci] - done < n) {
            n = cut[ci] - done;
        }
        if (!q4e_eval_batch(s->c, todo.ids + done, n)) {
            // a failed evaluation leaves the context unknown
            q4e_ctx_reset(s->c);
            if (stream) {
                stream_error(fd, "server_error", "eval_failed", "the model could not evaluate the prompt");
            } else {
                respond_error(s, fd, 500, "Internal Server Error", "server_error", "eval_failed", "the model could not evaluate the prompt");
            }
            q4e_tokens_free(&todo);
            q4e_json_free(req);
            return;
        }
        done += n;
        // an SSE comment keeps the connection busy while the prompt is read; clients ignore it
        const bool gone = stream ? !send_all(fd, ": keepalive\n\n", 13) || client_gone(fd) : client_gone(fd);
        if (done < todo.n && (quit || gone)) {
            // the context now holds part of a prompt; the next request starts again
            q4e_ctx_reset(s->c);
            fprintf(stderr, "prompt stopped at %d/%d tokens: %s\n", done, todo.n, quit ? "server stopping" : "client left");
            if (quit && stream) {
                stream_error(fd, "server_error", "shutting_down", "the server is stopping");
            } else if (quit) {
                respond_error(s, fd, 503, "Service Unavailable", "server_error", "shutting_down", "the server is stopping");
            }
            q4e_tokens_free(&todo);
            q4e_json_free(req);
            return;
        }
        if (ci < n_cut && done == cut[ci]) {
            snap_save(s);
            ci++;
        }
        if (todo.n > slice) {
            const double dt = now_s() - t0, rate = done / (dt > 1e-9 ? dt : 1e-9);
            const int    left = (int) ((todo.n - done) / rate + 0.5);
            fprintf(stderr, "prompt %d/%d (%d%%), %.1f tok/s", done, todo.n, 100 * done / todo.n, rate);
            if (done < todo.n) {
                fprintf(stderr, ", about %dm%02ds left", left / 60, left % 60);
            }
            fprintf(stderr, "\n");
        }
    }
    const double t1 = now_s();
    const int    n_evaluated = todo.n;
    q4e_tokens_free(&todo);
    s->n_prompt_last = q4e_n_past(s->c);

    reply r = { s, fd, stream, true, { 0 }, (long) time(NULL) };
    snprintf(r.id, sizeof(r.id), "chatcmpl-%lx%04llx", r.created, (unsigned long long) (s->n_requests & 0xFFFF));
    if (stream) {
        // the headers went out before the prompt was evaluated
        send_chunk(&r, "{\"role\":\"assistant\",\"content\":\"\"}", NULL);
    }

    // the answer: reasoning until its end token, then content, then tool calls from their first token on
    q4e_buf      reasoning = { 0 }, content = { 0 }, calls_text = { 0 };
    size_t       sent_reasoning = 0, sent_content = 0;
    bool         in_reasoning = thinking, in_calls = false, failed = false, cut_short = false;
    const char * finish = "length";
    char         piece[512];
    int          n_gen = 0;
    q4e_buf_add(&reasoning, "", 0);
    q4e_buf_add(&content, "", 0);
    q4e_buf_add(&calls_text, "", 0);
    while ((max_tokens < 0 || n_gen < max_tokens) && q4e_n_past(s->c) < s->n_ctx) {
        const int32_t id = q4e_sample(q4e_logits(s->c), q4e_n_vocab(s->c), &sp, s->hist, q4e_n_past(s->c), &rng);
        if (id == s->im_end || id == s->eos) {
            finish = "stop";
            break;
        }
        n_gen++;
        if (in_reasoning && id == s->end_think) {
            in_reasoning = false;
        } else {
            in_calls = in_calls || (!in_reasoning && id == s->tool_call);
            int n = q4e_token_bytes(s->tok, id, piece, (int) sizeof(piece));
            n = n < (int) sizeof(piece) ? n : (int) sizeof(piece);
            q4e_buf_add(in_reasoning ? &reasoning : in_calls ? &calls_text : &content, piece, (size_t) n);
        }
        s->hist[q4e_n_past(s->c)] = id;
        if (!q4e_eval(s->c, id)) {
            failed = true;
            break;
        }
        // a stop text ends the answer before it
        const char * cut = NULL;
        for (int i = 0; i < n_stops && !in_calls; i++) {
            const size_t from = content.n > strlen(stops[i]) + sizeof(piece) ? content.n - strlen(stops[i]) - sizeof(piece) : 0;
            const char * at   = strstr(content.s + from, stops[i]);
            cut = at && (!cut || at < cut) ? at : cut;
        }
        if (cut) {
            content.n            = (size_t) (cut - content.s);
            content.s[content.n] = 0;
            finish               = "stop";
            cut_short            = true; // the context holds more than the answer that is returned
            break;
        }
        stream_text(&r, "reasoning_content", &reasoning, &sent_reasoning, 0);
        stream_text(&r, "content", &content, &sent_content, hold);
        if (!r.alive || quit || client_gone(fd)) {
            // on Ctrl-C the partial answer is still sent, then the server stops
            r.alive = r.alive && !client_gone(fd);
            break;
        }
    }
    const double t2 = now_s();

    // complete tool calls of a finished answer; anything else in that part is shown as text
    q4e_tool_call calls[MAX_CALLS];
    int           n_calls = 0;
    if (strcmp(finish, "stop") == 0 && tools && calls_text.n > 0) {
        n_calls = q4e_chat_parse_calls(calls_text.s, tools, calls, MAX_CALLS, NULL);
    }
    if (n_calls == 0 && calls_text.n > 0) {
        q4e_buf_add(&content, calls_text.s, calls_text.n);
    } else if (n_calls > 0) {
        finish = "tool_calls";
    }

    // remember the answer, so that the next request of this conversation can go on from here
    if (!failed && r.alive && !cut_short) {
        for (int i = 0; i < s->n_last_calls; i++) {
            q4e_tool_call_free(&s->last_calls[i]);
        }
        s->last_content.n = 0;
        q4e_buf_add(&s->last_content, content.s, content.n);
        s->n_last_calls = n_calls;
        for (int i = 0; i < n_calls; i++) {
            s->last_calls[i].name = strdup(calls[i].name);
            s->last_calls[i].args = strdup(calls[i].args);
        }
        s->have_last = true;
    }

    char usage[256];
    snprintf(usage, sizeof(usage),
             "{\"prompt_tokens\":%d,\"completion_tokens\":%d,\"total_tokens\":%d,\"prompt_tokens_details\":{\"cached_tokens\":%d}}", n_prompt, n_gen,
             n_prompt + n_gen, n_cached);
    if (failed) {
        if (!stream) {
            respond_error(s, fd, 500, "Internal Server Error", "server_error", "eval_failed", "the model stopped with an error");
        }
        q4e_ctx_reset(s->c);
    } else if (stream) {
        stream_text(&r, "reasoning_content", &reasoning, &sent_reasoning, 0);
        stream_text(&r, "content", &content, &sent_content, 0);
        if (n_calls > 0) {
            q4e_buf d = { 0 };
            q4e_buf_str(&d, "{\"tool_calls\":");
            write_calls(&d, calls, n_calls, r.id, true);
            q4e_buf_str(&d, "}");
            send_chunk(&r, d.s, NULL);
            q4e_buf_free(&d);
        }
        send_chunk(&r, "{}", finish);
        if (r.alive && usage_chunk) {
            q4e_buf u = { 0 };
            char    head[200];
            snprintf(head, sizeof(head), "data: {\"id\":\"%s\",\"object\":\"chat.completion.chunk\",\"created\":%ld,\"model\":\"" MODEL_ID "\",\"choices\":[],\"usage\":",
                     r.id, r.created);
            q4e_buf_str(&u, head);
            q4e_buf_str(&u, usage);
            q4e_buf_str(&u, "}\n\n");
            r.alive = send_all(fd, u.s, u.n);
            q4e_buf_free(&u);
        }
        if (r.alive) {
            send_all(fd, "data: [DONE]\n\n", 14);
        }
    } else {
        q4e_buf b = { 0 };
        char    head[200];
        snprintf(head, sizeof(head), "{\"id\":\"%s\",\"object\":\"chat.completion\",\"created\":%ld,\"model\":\"" MODEL_ID "\",\"choices\":[{\"index\":0,\"message\":{\"role\":\"assistant\",\"content\":",
                 r.id, r.created);
        q4e_buf_str(&b, head);
        q4e_buf_json_str(&b, content.s, content.n);
        if (reasoning.n > 0) {
            q4e_buf_str(&b, ",\"reasoning_content\":");
            q4e_buf_json_str(&b, reasoning.s, reasoning.n);
        }
        if (n_calls > 0) {
            q4e_buf_str(&b, ",\"tool_calls\":");
            write_calls(&b, calls, n_calls, r.id, false);
        }
        q4e_buf_str(&b, "},\"finish_reason\":");
        q4e_buf_json_str(&b, finish, strlen(finish));
        q4e_buf_str(&b, "}],\"usage\":");
        q4e_buf_str(&b, usage);
        char timings[200];
        snprintf(timings, sizeof(timings), ",\"timings\":{\"prompt_n\":%d,\"prompt_per_second\":%.2f,\"predicted_n\":%d,\"predicted_per_second\":%.2f}}", n_evaluated,
                 n_evaluated / (t1 - t0 > 1e-9 ? t1 - t0 : 1e-9), n_gen, n_gen / (t2 - t1 > 1e-9 ? t2 - t1 : 1e-9));
        q4e_buf_str(&b, timings);
        respond(s, fd, 200, "OK", b.s);
        q4e_buf_free(&b);
    }
    // a "length" answer says which limit stopped it: the client's max_tokens or the full context
    char limit[64] = "";
    if (max_tokens >= 0) {
        snprintf(limit, sizeof(limit), ", max_tokens %d", max_tokens);
    }
    const bool ctx_full = !failed && strcmp(finish, "length") == 0 && q4e_n_past(s->c) >= s->n_ctx;
    fprintf(stderr, "chat: prompt %d tokens (%d from the context, %d evaluated at %.1f tok/s), answer %d tokens at %.1f tok/s%s, %s%s%s\n", n_prompt,
            n_cached, n_evaluated, n_evaluated / (t1 - t0 > 1e-9 ? t1 - t0 : 1e-9), n_gen, n_gen / (t2 - t1 > 1e-9 ? t2 - t1 : 1e-9), limit,
            failed ? "failed" : finish, ctx_full ? " (context full)" : "", r.alive ? "" : ", client left");
    for (int i = 0; i < n_calls; i++) {
        q4e_tool_call_free(&calls[i]);
    }
    q4e_buf_free(&reasoning);
    q4e_buf_free(&content);
    q4e_buf_free(&calls_text);
    q4e_json_free(req);
}

// value of a header in the head of a request, or NULL; the name ends with ':'
static const char * header(const char * head, const char * name) {
    const size_t n = strlen(name);
    for (const char * p = strstr(head, "\r\n"); p; p = strstr(p + 2, "\r\n")) {
        if (strncasecmp(p + 2, name, n) == 0) {
            p += 2 + n;
            while (*p == ' ') {
                p++;
            }
            return p;
        }
    }
    return NULL;
}

static void handle(server * s, int fd) {
    // the head, then the body by its length
    char * buf = malloc(MAX_HEADER + 1);
    size_t n   = 0;
    char * end = NULL;
    while (buf && !end && n < MAX_HEADER) {
        const ssize_t r = recv(fd, buf + n, MAX_HEADER - n, 0);
        if (r <= 0) {
            free(buf);
            return;
        }
        n     += (size_t) r;
        buf[n] = 0;
        end    = strstr(buf, "\r\n\r\n");
    }
    if (!end) {
        respond_error(s, fd, 431, "Request Header Fields Too Large", "invalid_request_error", "header_too_large", "the request head is too large");
        free(buf);
        return;
    }
    const size_t head_len = (size_t) (end - buf) + 4;
    end[2] = 0;
    char method[8] = { 0 }, path[256] = { 0 };
    if (sscanf(buf, "%7s %255s", method, path) != 2) {
        respond_error(s, fd, 400, "Bad Request", "invalid_request_error", "bad_request", "cannot read the request line");
        free(buf);
        return;
    }
    path[strcspn(path, "?")] = 0;
    const char * len_text = header(buf, "Content-Length:");
    const size_t body_len = len_text ? (size_t) strtoull(len_text, NULL, 10) : 0;
    const char * auth     = header(buf, "Authorization:");
    const char * expect   = header(buf, "Expect:");
    if (body_len > MAX_BODY) {
        respond_error(s, fd, 413, "Payload Too Large", "invalid_request_error", "body_too_large", "the request body is too large");
        free(buf);
        return;
    }
    char * body = malloc(body_len + 1);
    size_t have = n - head_len < body_len ? n - head_len : body_len;
    if (!body) {
        free(buf);
        return;
    }
    memcpy(body, buf + head_len, have);
    if (have < body_len && expect && strncasecmp(expect, "100-continue", 12) == 0) {
        send_all(fd, "HTTP/1.1 100 Continue\r\n\r\n", 25);
    }
    while (have < body_len) {
        const ssize_t r = recv(fd, body + have, body_len - have, 0);
        if (r <= 0) {
            free(buf);
            free(body);
            return;
        }
        have += (size_t) r;
    }
    body[body_len] = 0;

    s->n_requests++;
    const bool key_ok = !s->api_key || (auth && strncasecmp(auth, "Bearer ", 7) == 0 && strncmp(auth + 7, s->api_key, strlen(s->api_key)) == 0 &&
                                       (auth[7 + strlen(s->api_key)] == '\r' || auth[7 + strlen(s->api_key)] == 0));
    if (strcmp(method, "OPTIONS") == 0) {
        q4e_buf h = { 0 };
        q4e_buf_str(&h, "HTTP/1.1 204 No Content\r\nConnection: close\r\n");
        cors_headers(s, &h);
        q4e_buf_str(&h, "\r\n");
        send_all(fd, h.s, h.n);
        q4e_buf_free(&h);
    } else if (strcmp(method, "GET") == 0 && strcmp(path, "/health") == 0) {
        respond(s, fd, 200, "OK", "{\"status\":\"ok\"}");
    } else if (!key_ok) {
        respond_error(s, fd, 401, "Unauthorized", "invalid_request_error", "invalid_api_key", "missing or wrong API key");
    } else if (strcmp(method, "GET") == 0 && (strcmp(path, "/v1/models") == 0 || strcmp(path, "/models") == 0)) {
        // the context size under the names clients look for: context_length (OpenRouter style), max_model_len (vLLM)
        char models[256];
        snprintf(models, sizeof(models),
                 "{\"object\":\"list\",\"data\":[{\"id\":\"" MODEL_ID "\",\"object\":\"model\",\"created\":0,\"owned_by\":\"local\",\"context_length\":%d,\"max_model_len\":%d}]}",
                 s->n_ctx, s->n_ctx);
        respond(s, fd, 200, "OK", models);
    } else if (strcmp(method, "POST") == 0 && (strcmp(path, "/v1/chat/completions") == 0 || strcmp(path, "/chat/completions") == 0)) {
        chat_completions(s, fd, body, body_len);
    } else {
        respond_error(s, fd, 404, "Not Found", "invalid_request_error", "not_found", "no such endpoint");
    }
    free(buf);
    free(body);
}

int main(int argc, char ** argv) {
    if (argc < 2) {
        fprintf(stderr, "usage: %s MODEL.gguf [--host 127.0.0.1] [--port 8080] [--ctx N] [--limit GIB] [--think] [--api-key KEY] [--cors ORIGIN] [--coarse] [--no-gpu] [--chunk N] [--snapshots DIR] [--snapshot-gb N]\n",
                argv[0]);
        return 1;
    }
    q4e_params     mp = q4e_params_default();
    q4e_ctx_params cp = q4e_ctx_params_default();
    server         s  = { 0 };
    const char *   host = "127.0.0.1";
    int            port = 8080;
    double         snap_gb = 4;
    cp.n_ctx = 40960;
    for (int i = 2; i < argc; i++) {
        const char * a = argv[i];
        const char * v = i + 1 < argc ? argv[i + 1] : NULL;
        if (strcmp(a, "--think") == 0) {
            s.think_default = true;
            continue;
        } else if (strcmp(a, "--coarse") == 0) {
            cp.fine = false;
            continue;
        } else if (strcmp(a, "--no-gpu") == 0) {
            mp.gpu = false;
            continue;
        } else if (!v) {
            fprintf(stderr, "unknown or incomplete argument %s\n", a);
            return 1;
        } else if (strcmp(a, "--host") == 0) {
            host = v;
        } else if (strcmp(a, "--port") == 0) {
            port = atoi(v);
        } else if (strcmp(a, "--ctx") == 0) {
            cp.n_ctx = atoi(v);
        } else if (strcmp(a, "--limit") == 0) {
            mp.mem_limit = (uint64_t) (atof(v) * 1073741824.0);
        } else if (strcmp(a, "--chunk") == 0) {
            mp.gpu_chunk = atoi(v);
        } else if (strcmp(a, "--api-key") == 0) {
            s.api_key = v;
        } else if (strcmp(a, "--cors") == 0) {
            s.cors = v;
        } else if (strcmp(a, "--snapshots") == 0) {
            s.snap_dir = strdup(v);
        } else if (strcmp(a, "--snapshot-gb") == 0) {
            snap_gb = atof(v);
        } else {
            fprintf(stderr, "unknown argument %s\n", a);
            return 1;
        }
        i++;
    }

    char err[256] = { 0 };
    mp.runtime_reserve = q4e_reserve_for_ctx(cp.n_ctx);
    s.m     = q4e_model_open(argv[1], NULL, &mp, err, sizeof(err));
    s.tok   = s.m ? q4e_tokenizer_create(s.m->gguf, err, sizeof(err)) : NULL;
    s.c     = s.tok ? q4e_ctx_create(s.m, &cp, err, sizeof(err)) : NULL;
    s.n_ctx = cp.n_ctx;
    s.hist  = malloc(sizeof(int32_t) * (size_t) cp.n_ctx);
    if (!s.c || !s.hist) {
        fprintf(stderr, "%s\n", err[0] ? err : "out of memory");
        return 1;
    }
    uint64_t eos = 0;
    q4e_kv_u64(q4e_gguf_find_kv(s.m->gguf, "tokenizer.ggml.eos_token_id"), &eos);
    s.eos       = (int32_t) eos;
    s.im_end    = q4e_token_find(s.tok, "<|im_end|>");
    s.end_think = q4e_token_find(s.tok, "</think>");
    s.tool_call = q4e_token_find(s.tok, "<tool_call>");
    s.im_start  = q4e_token_find(s.tok, "<|im_start|>");

    // snapshots belong to one model: the name, size and modification time of both files (a file replaced by another one
    // with the same name and size has a new time), and the input mode
    char second[4096];
    snprintf(second, sizeof(second), "%s", argv[1]);
    char * split = strstr(second, "-00001-of-00002");
    if (split) {
        split[5] = '2';
    }
    uint64_t id = 0xcbf29ce484222325ull;
    for (int k = 0; k < (split ? 2 : 1); k++) {
        const char * path = k ? second : argv[1];
        struct stat  mst  = { 0 };
        stat(path, &mst);
        const char * base = strrchr(path, '/') ? strrchr(path, '/') + 1 : path;
        id                = fnv64(base, strlen(base), id);
        id                = fnv64(&mst.st_size, sizeof(mst.st_size), id);
        id                = fnv64(&mst.st_mtimespec.tv_sec, sizeof(mst.st_mtimespec.tv_sec), id);
    }
    s.model_id = id ^ (cp.fine ? 0 : 1);
    s.snap_max = snap_gb > 0 ? (uint64_t) (snap_gb * 1073741824.0) : 0;
    if (s.snap_max && !s.snap_dir) {
        const char * home = getenv("HOME");
        s.snap_dir = malloc(strlen(home ? home : ".") + 40);
        sprintf(s.snap_dir, "%s/.cache", home ? home : ".");
        mkdir(s.snap_dir, 0755);
        strcat(s.snap_dir, "/q4e-engine");
        mkdir(s.snap_dir, 0755);
        strcat(s.snap_dir, "/snapshots");
    }
    if (s.snap_max) {
        mkdir(s.snap_dir, 0755);
        snap_index(&s);
    }

    // a client that goes away must not stop the server; an interrupt ends it after the request in work
    struct sigaction sa = { 0 };
    signal(SIGPIPE, SIG_IGN);
    sa.sa_handler = on_signal;
    sigaction(SIGINT, &sa, NULL);
    sigaction(SIGTERM, &sa, NULL);

    const int          ls  = socket(AF_INET, SOCK_STREAM, 0);
    int                one = 1;
    struct sockaddr_in addr = { 0 };
    addr.sin_family = AF_INET;
    addr.sin_port   = htons((uint16_t) port);
    setsockopt(ls, SOL_SOCKET, SO_REUSEADDR, &one, sizeof(one));
    if (ls < 0 || inet_pton(AF_INET, host, &addr.sin_addr) != 1 || bind(ls, (struct sockaddr *) &addr, sizeof(addr)) != 0 || listen(ls, 16) != 0) {
        fprintf(stderr, "cannot listen on %s:%d: %s\n", host, port, strerror(errno));
        return 1;
    }
    fprintf(stderr, "q4e-server: http://%s:%d/v1/chat/completions, context %d tokens, expert cache %.2f GiB, prompts on the %s in chunks of %d tokens%s\n",
            host, port, cp.n_ctx, q4e_cache_bytes(s.m->cache) / 1073741824.0, q4e_ctx_gpu(s.c) ? "GPU" : "CPU", q4e_ctx_chunk(s.c),
            s.api_key ? ", API key required" : "");
    if (s.snap_max) {
        fprintf(stderr, "q4e-server: snapshots in %s, %d saved (%.2f of %.1f GiB)\n", s.snap_dir, s.n_snaps, snap_bytes(&s) / 1073741824.0,
                s.snap_max / 1073741824.0);
    }
    if (strcmp(host, "127.0.0.1") != 0 && !s.api_key) {
        fprintf(stderr, "q4e-server: warning: reachable from other machines without an API key\n");
    }

    while (!quit) {
        const int fd = accept(ls, NULL, NULL);
        if (fd < 0) {
            if (errno == EINTR) {
                continue;
            }
            break;
        }
        // a silent client must not hold the server
        struct timeval tv = { 30, 0 };
        setsockopt(fd, SOL_SOCKET, SO_RCVTIMEO, &tv, sizeof(tv));
        setsockopt(fd, SOL_SOCKET, SO_SNDTIMEO, &tv, sizeof(tv));
        setsockopt(fd, IPPROTO_TCP, TCP_NODELAY, &one, sizeof(one));
        handle(&s, fd);
        close(fd);
    }
    fprintf(stderr, "q4e-server: stopping\n");
    close(ls);
    free(s.hist);
    q4e_buf_free(&s.last_content);
    for (int i = 0; i < s.n_last_calls; i++) {
        q4e_tool_call_free(&s.last_calls[i]);
    }
    q4e_ctx_free(s.c);
    q4e_tokenizer_free(s.tok);
    q4e_model_close(s.m);
    return 0;
}

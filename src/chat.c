#include "q4e_chat.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>

void q4e_tokens_free(q4e_tokens * t) {
    free(t->ids);
    memset(t, 0, sizeof(*t));
}

bool q4e_tokens_add(q4e_tokens * t, const q4e_tokenizer * tok, const char * text, bool special) {
    const size_t len = strlen(text);
    for (;;) {
        const int n = q4e_tokenize(tok, text, len, special, t->ids ? t->ids + t->n : NULL, t->cap - t->n);
        if (n < 0) {
            return false;
        }
        if (n <= t->cap - t->n) {
            t->n += n;
            return true;
        }
        t->cap = (t->n + n) * 2;
        t->ids = realloc(t->ids, sizeof(int32_t) * (size_t) t->cap);
        if (!t->ids) {
            return false;
        }
    }
}

void q4e_tool_call_free(q4e_tool_call * call) {
    free(call->name);
    free(call->args);
    call->name = call->args = NULL;
}

// a prompt text in work: template text, and plain ranges that hold text from outside (users, tools, files)
// the whole text goes to the tokenizer at once, as the rendered template would, but control tokens inside a plain
// range stay plain text, so that such text cannot forge a turn or a tool call
typedef struct {
    q4e_buf  b;
    size_t * plain;
    int      n_plain;
    int      cap;
} prompt;

static void markup(prompt * p, const char * s) {
    q4e_buf_str(&p->b, s);
}

static void plain(prompt * p, const char * s, size_t n) {
    if (n == 0) {
        return;
    }
    if (p->n_plain == p->cap) {
        p->cap   = p->cap ? p->cap * 2 : 16;
        p->plain = realloc(p->plain, sizeof(size_t) * 2 * (size_t) p->cap);
        if (!p->plain) {
            abort();
        }
    }
    p->plain[2 * p->n_plain]     = p->b.n;
    p->plain[2 * p->n_plain + 1] = p->b.n + n;
    p->n_plain++;
    q4e_buf_add(&p->b, s, n);
}

static void plain_trimmed(prompt * p, const char * s) {
    size_t a = 0, e = s ? strlen(s) : 0;
    while (a < e && (s[a] == ' ' || s[a] == '\n' || s[a] == '\r' || s[a] == '\t')) {
        a++;
    }
    while (e > a && (s[e - 1] == ' ' || s[e - 1] == '\n' || s[e - 1] == '\r' || s[e - 1] == '\t')) {
        e--;
    }
    plain(p, s ? s + a : "", e - a);
}

// tokenizes the prompt into t and frees it
static bool finish(prompt * p, q4e_tokens * t, const q4e_tokenizer * tok) {
    bool ok = false;
    for (;;) {
        const int n = q4e_tokenize_ranges(tok, p->b.s ? p->b.s : "", p->b.n, p->plain, p->n_plain, t->ids ? t->ids + t->n : NULL, t->cap - t->n);
        if (n < 0) {
            break;
        }
        if (n <= t->cap - t->n) {
            t->n += n;
            ok    = true;
            break;
        }
        t->cap = (t->n + n) * 2;
        t->ids = realloc(t->ids, sizeof(int32_t) * (size_t) t->cap);
        if (!t->ids) {
            break;
        }
    }
    q4e_buf_free(&p->b);
    free(p->plain);
    memset(p, 0, sizeof(*p));
    return ok;
}

// the function object of a tool, in any of the accepted forms
static const q4e_json * tool_function(const q4e_json * tool) {
    const q4e_json * fn = q4e_json_get(tool, "function");
    return fn ? fn : tool;
}

bool q4e_chat_begin(q4e_tokens * t, const q4e_tokenizer * tok, const char * effort, const q4e_json * tools) {
    prompt p = { 0 };
    markup(&p, "<|im_start|>system\nReasoning effort is set to ");
    markup(&p, effort);
    markup(&p, ".");
    if (tools && tools->type == Q4E_J_ARR && tools->n > 0) {
        markup(&p, "\n\n# Tools\n\nYou may call one or more functions to assist with the user query.\n\n"
                   "You are provided with function signatures within <tools></tools> XML tags:\n<tools>\n");
        for (int i = 0; i < tools->n; i++) {
            const q4e_json * tool = &tools->items[i];
            const char *     type = q4e_json_get_str(tool, "type");
            q4e_buf          j    = { 0 };
            if (type && strcmp(type, "function") == 0 && q4e_json_get(tool, "function")) {
                q4e_json_write(&j, tool, true);
            } else {
                q4e_buf_str(&j, "{\"type\": \"function\", \"function\": ");
                q4e_json_write(&j, tool_function(tool), true);
                q4e_buf_str(&j, "}");
            }
            plain(&p, j.s, j.n);
            q4e_buf_free(&j);
            markup(&p, "\n");
        }
        markup(&p, "</tools>\n\nIf you choose to call a function, use exactly this format:\n"
                   "<tool_call>\n<function={function-name}>\n<parameter={parameter-name}>\n{parameter-value}\n</parameter>\n</function>\n</tool_call>");
    }
    markup(&p, "<|im_end|>\n");
    return finish(&p, t, tok);
}

bool q4e_chat_message(q4e_tokens * t, const q4e_tokenizer * tok, const char * role, const char * content) {
    prompt p = { 0 };
    markup(&p, "<|im_start|>");
    markup(&p, strcmp(role, "developer") == 0 ? "system" : role);
    markup(&p, "\n");
    plain(&p, content, strlen(content));
    // a tool result ends with a newline before the end marker
    markup(&p, strcmp(role, "tool") == 0 ? "\n<|im_end|>\n" : "<|im_end|>\n");
    return finish(&p, t, tok);
}

bool q4e_chat_assistant(q4e_tokens * t, const q4e_tokenizer * tok, const char * reasoning, const char * content, const q4e_tool_call * calls, int n_calls) {
    prompt p  = { 0 };
    bool   ok = true;
    markup(&p, "<|im_start|>assistant\n<think>");
    plain_trimmed(&p, reasoning);
    markup(&p, "</think>");
    plain_trimmed(&p, content);
    for (int i = 0; i < n_calls && ok; i++) {
        char       err[64];
        q4e_json * args = calls[i].args ? q4e_json_parse(calls[i].args, strlen(calls[i].args), err, sizeof(err)) : NULL;
        // arguments are an object, or absent
        ok = !calls[i].args || (args && args->type == Q4E_J_OBJ);
        markup(&p, "<tool_call>\n<function=");
        plain(&p, calls[i].name, strlen(calls[i].name));
        markup(&p, ">\n");
        for (int a = 0; ok && args && a < args->n; a++) {
            markup(&p, "<parameter=");
            plain(&p, args->keys[a], strlen(args->keys[a]));
            markup(&p, ">\n");
            // strings as they are, other values as JSON
            if (args->items[a].type == Q4E_J_STR) {
                plain(&p, args->items[a].str, args->items[a].len);
            } else {
                q4e_buf j = { 0 };
                q4e_json_write(&j, &args->items[a], true);
                plain(&p, j.s, j.n);
                q4e_buf_free(&j);
            }
            markup(&p, "\n</parameter>\n");
        }
        markup(&p, "</function>\n</tool_call>");
        q4e_json_free(args);
    }
    markup(&p, "<|im_end|>\n");
    return finish(&p, t, tok) && ok;
}

bool q4e_chat_generation(q4e_tokens * t, const q4e_tokenizer * tok, bool thinking) {
    return q4e_tokens_add(t, tok, thinking ? "<|im_start|>assistant\n<think>" : "<|im_start|>assistant\n<think></think>", true);
}

bool q4e_chat_end(q4e_tokens * t, const q4e_tokenizer * tok) {
    return q4e_tokens_add(t, tok, "<|im_end|>\n", true);
}

// the declared type of a parameter of a tool, or NULL
static const char * param_type(const q4e_json * tools, const char * name, const char * param) {
    for (int i = 0; tools && tools->type == Q4E_J_ARR && i < tools->n; i++) {
        const q4e_json * fn = tool_function(&tools->items[i]);
        const char *     fn_name = q4e_json_get_str(fn, "name");
        if (fn_name && strcmp(fn_name, name) == 0) {
            return q4e_json_get_str(q4e_json_get(q4e_json_get(q4e_json_get(fn, "parameters"), "properties"), param), "type");
        }
    }
    return NULL;
}

static char * copy(const char * s, size_t n) {
    char * out = malloc(n + 1);
    if (out) {
        memcpy(out, s, n);
        out[n] = 0;
    }
    return out;
}

static const char * skip_space(const char * p) {
    while (*p == ' ' || *p == '\n' || *p == '\r' || *p == '\t') {
        p++;
    }
    return p;
}

static bool starts(const char * p, const char * s) {
    return strncmp(p, s, strlen(s)) == 0;
}

// one call from just after its <tool_call> tag: the function, its parameters in order, and the closing </function>
// returns the position after the call, or NULL if the call is not complete or not well formed; then nothing is returned
// text inside a parameter value is never read as structure: a value ends at the first </parameter>
static const char * parse_call(const char * p, const q4e_json * tools, q4e_tool_call * out) {
    p = skip_space(p);
    if (!starts(p, "<function=")) {
        return NULL;
    }
    const char * name_end = strchr(p, '>');
    if (!name_end || memchr(p, '\n', (size_t) (name_end - p)) || name_end == p + 10) {
        return NULL;
    }
    char *  name = copy(p + 10, (size_t) (name_end - p - 10));
    q4e_buf args = { 0 };
    int     n    = 0;
    q4e_buf_str(&args, "{");
    for (p = name_end + 1;;) {
        p = skip_space(p);
        if (starts(p, "</function>")) {
            p = skip_space(p + strlen("</function>"));
            if (starts(p, "</tool_call>")) {
                p += strlen("</tool_call>");
            }
            q4e_buf_str(&args, "}");
            out->name = name;
            out->args = args.s;
            return p;
        }
        const char * key_end = starts(p, "<parameter=") ? strchr(p, '>') : NULL;
        const char * val_end = key_end ? strstr(key_end, "</parameter>") : NULL;
        if (!val_end || memchr(p, '\n', (size_t) (key_end - p)) || key_end == p + 11) {
            break;
        }
        char *       key = copy(p + 11, (size_t) (key_end - p - 11));
        const char * vs  = key_end + 1;
        const char * ve  = val_end;
        // one newline after the tag and one before the closing tag belong to the format
        if (vs < ve && *vs == '\n') {
            vs++;
        }
        if (ve > vs && ve[-1] == '\n') {
            ve--;
        }
        if (n++ > 0) {
            q4e_buf_str(&args, ",");
        }
        q4e_buf_json_str(&args, key, strlen(key));
        q4e_buf_str(&args, ":");
        // a value that is JSON stays JSON, unless the tool declares the parameter as a string
        const char * type = param_type(tools, name, key);
        char         err[64];
        q4e_json *   v = type && strcmp(type, "string") == 0 ? NULL : q4e_json_parse(vs, (size_t) (ve - vs), err, sizeof(err));
        if (v && (v->type != Q4E_J_STR || type)) {
            q4e_json_write(&args, v, false);
        } else {
            q4e_buf_json_str(&args, vs, (size_t) (ve - vs));
        }
        q4e_json_free(v);
        free(key);
        p = val_end + strlen("</parameter>");
    }
    free(name);
    q4e_buf_free(&args);
    return NULL;
}

int q4e_chat_parse_calls(const char * text, const q4e_json * tools, q4e_tool_call * out, int max, size_t * content_len) {
    const char * first = strstr(text, "<tool_call>");
    size_t       clen  = first ? (size_t) (first - text) : strlen(text);
    while (clen > 0 && (text[clen - 1] == ' ' || text[clen - 1] == '\n' || text[clen - 1] == '\r' || text[clen - 1] == '\t')) {
        clen--;
    }
    if (content_len) {
        *content_len = clen;
    }
    int n = 0;
    for (const char * p = first; p && n < max;) {
        const char * end = parse_call(p + strlen("<tool_call>"), tools, &out[n]);
        if (!end) {
            // a call that is cut off or malformed, and everything after it, is not acted on
            break;
        }
        n++;
        p = strstr(end, "<tool_call>");
    }
    return n;
}

// the text of a message: a string, or the text parts of a list
static void content_text(q4e_buf * b, const q4e_json * content) {
    q4e_buf_add(b, "", 0);
    if (content && content->type == Q4E_J_STR) {
        q4e_buf_add(b, content->str, content->len);
    } else if (content && content->type == Q4E_J_ARR) {
        for (int i = 0; i < content->n; i++) {
            const q4e_json * part = &content->items[i];
            const char *     text = part->type == Q4E_J_STR ? part->str : q4e_json_get_str(part, "text");
            if (text) {
                q4e_buf_str(b, text);
            }
        }
    }
}

// the messages from index first on
static bool render_range(q4e_tokens * t, const q4e_tokenizer * tok, const q4e_json * messages, int first, char * err, size_t err_size) {
    bool ok = true;
    // the ids of the tool calls of the last answer: a run of tool results is put in the order of its calls
    const q4e_json * last_calls = NULL;
    if (first > 0 && first <= messages->n) {
        const char * role = q4e_json_get_str(&messages->items[first - 1], "role");
        if (role && strcmp(role, "assistant") == 0) {
            last_calls = q4e_json_get(&messages->items[first - 1], "tool_calls");
        }
    }
    for (int i = first; ok && i < messages->n; i++) {
        const q4e_json * msg  = &messages->items[i];
        const char *     role = q4e_json_get_str(msg, "role");
        if (!role) {
            snprintf(err, err_size, "message %d has no role", i);
            return false;
        }
        q4e_buf text = { 0 };
        if (strcmp(role, "tool") == 0) {
            int run = 1;
            while (i + run < messages->n && q4e_json_get_str(&messages->items[i + run], "role") &&
                   strcmp(q4e_json_get_str(&messages->items[i + run], "role"), "tool") == 0) {
                run++;
            }
            // position of every result among the calls; any result without a known id keeps the given order
            int  pos[64];
            bool sorted = run <= 64 && last_calls && last_calls->type == Q4E_J_ARR;
            for (int r = 0; sorted && r < run; r++) {
                const char * id = q4e_json_get_str(&messages->items[i + r], "tool_call_id");
                pos[r] = -1;
                for (int k = 0; id && k < last_calls->n && pos[r] < 0; k++) {
                    const char * call_id = q4e_json_get_str(&last_calls->items[k], "id");
                    if (call_id && strcmp(call_id, id) == 0) {
                        pos[r] = k;
                    }
                }
                sorted = pos[r] >= 0;
            }
            for (int done = 0; ok && done < run; done++) {
                int pick = done;
                if (sorted) {
                    pick = -1;
                    for (int r = 0; r < run; r++) {
                        if (pos[r] >= 0 && (pick < 0 || pos[r] < pos[pick])) {
                            pick = r;
                        }
                    }
                    pos[pick] = -1 - pos[pick] - 1000000; // taken
                }
                text.n = 0;
                content_text(&text, q4e_json_get(&messages->items[i + pick], "content"));
                ok = q4e_chat_message(t, tok, "tool", text.s);
            }
            i += run - 1;
        } else if (strcmp(role, "assistant") == 0) {
            const q4e_json * calls = q4e_json_get(msg, "tool_calls");
            const char *     reasoning = q4e_json_get_str(msg, "reasoning_content");
            q4e_tool_call    list[32];
            int              n = 0;
            if (calls && calls->type == Q4E_J_ARR && calls->n > 32) {
                snprintf(err, err_size, "message %d has more than 32 tool calls", i);
                return false;
            }
            for (int k = 0; calls && calls->type == Q4E_J_ARR && k < calls->n && n < 32; k++) {
                const q4e_json * fn   = q4e_json_get(&calls->items[k], "function");
                const q4e_json * args = q4e_json_get(fn ? fn : &calls->items[k], "arguments");
                const char *     name = q4e_json_get_str(fn ? fn : &calls->items[k], "name");
                q4e_buf          a    = { 0 };
                q4e_buf_add(&a, "", 0);
                if (args && args->type == Q4E_J_STR) {
                    q4e_buf_add(&a, args->str, args->len);
                } else if (args && args->type == Q4E_J_OBJ) {
                    q4e_json_write(&a, args, false);
                }
                list[n].name = strdup(name ? name : "");
                list[n].args = a.n > 0 ? a.s : NULL;
                if (a.n == 0) {
                    q4e_buf_free(&a);
                }
                n++;
            }
            content_text(&text, q4e_json_get(msg, "content"));
            ok = q4e_chat_assistant(t, tok, reasoning ? reasoning : q4e_json_get_str(msg, "reasoning"), text.s, list, n);
            for (int k = 0; k < n; k++) {
                q4e_tool_call_free(&list[k]);
            }
            if (!ok) {
                snprintf(err, err_size, "message %d: the arguments of a tool call must be a JSON object", i);
            }
            last_calls = calls;
        } else if (strcmp(role, "system") == 0 || strcmp(role, "developer") == 0 || strcmp(role, "user") == 0) {
            content_text(&text, q4e_json_get(msg, "content"));
            ok = q4e_chat_message(t, tok, role, text.s);
        } else {
            snprintf(err, err_size, "message %d has the unknown role %s", i, role);
            q4e_buf_free(&text);
            return false;
        }
        q4e_buf_free(&text);
    }
    if (!ok && err[0] == 0) {
        snprintf(err, err_size, "cannot build the prompt");
    }
    return ok;
}

bool q4e_chat_render_tail(q4e_tokens * t, const q4e_tokenizer * tok, const q4e_json * messages, int first, char * err, size_t err_size) {
    if (!messages || messages->type != Q4E_J_ARR || first < 0) {
        snprintf(err, err_size, "messages must be a list");
        return false;
    }
    return render_range(t, tok, messages, first, err, err_size);
}

bool q4e_chat_render(q4e_tokens * t, const q4e_tokenizer * tok, const q4e_json * messages, const q4e_json * tools, const char * effort, char * err,
                     size_t err_size) {
    if (!messages || messages->type != Q4E_J_ARR) {
        snprintf(err, err_size, "messages must be a list");
        return false;
    }
    if (!q4e_chat_begin(t, tok, effort, tools) || !render_range(t, tok, messages, 0, err, err_size) ||
        !q4e_chat_generation(t, tok, strcmp(effort, "off") != 0)) {
        if (err[0] == 0) {
            snprintf(err, err_size, "cannot build the prompt");
        }
        return false;
    }
    return true;
}

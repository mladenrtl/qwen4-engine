// chat with the model in the terminal
// usage: q4e-chat MODEL.gguf [-p PROMPT] [-s SYSTEM] [-n MAX_TOKENS] [--temp T] [--top-k K] [--top-p P] [--min-p P]
//                 [--presence X] [--seed N] [--greedy] [--think] [--limit GIB] [--ctx N] [--coarse] [--no-gpu] [--chunk N] [--trace FILE]
//                 [--tools FILE] [--tool-cmd CMD]
// with -p it answers once and exits; without it, it reads one message per line until an empty line
// --tools: a JSON array of tool definitions (OpenAI form); when the model calls a tool, the call is printed
// --tool-cmd: runs CMD through the shell for every call, with the tool name in Q4E_TOOL_NAME and the arguments as JSON on its
//             standard input; its output is the tool result. Without it, the result is read from the terminal (not with -p)
#include "q4e_chat.h"
#include "q4e_ctx.h"
#include "q4e_sample.h"
#include "q4e_tokenizer.h"

#include <signal.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/resource.h>
#include <sys/wait.h>
#include <unistd.h>
#include <time.h>

static double now_s(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return ts.tv_sec + ts.tv_nsec / 1e9;
}

#define MAX_TOOL_ROUNDS 16

// runs the tool command with the arguments on its input; returns its output, an error text for the model if it failed, or NULL
static char * run_tool(const char * cmd, const char * name, const char * args) {
    // the arguments go through a file, not a pipe: a command that does not read them cannot block or break the writer
    FILE * in = tmpfile();
    int    out[2];
    if (!in || fwrite(args, 1, strlen(args), in) != strlen(args) || fflush(in) != 0 || pipe(out) != 0) {
        if (in) {
            fclose(in);
        }
        return NULL;
    }
    rewind(in);
    const pid_t pid = fork();
    if (pid < 0) {
        fclose(in);
        close(out[0]);
        close(out[1]);
        return NULL;
    }
    if (pid == 0) {
        lseek(fileno(in), 0, SEEK_SET);
        dup2(fileno(in), 0);
        dup2(out[1], 1);
        close(out[0]);
        setenv("Q4E_TOOL_NAME", name, 1);
        execl("/bin/sh", "sh", "-c", cmd, (char *) NULL);
        _exit(127);
    }
    fclose(in);
    close(out[1]);
    q4e_buf b = { 0 };
    char    chunk[4096];
    ssize_t r;
    q4e_buf_add(&b, "", 0);
    // read to the end even past the cap, so that the command is never blocked on a full pipe
    while ((r = read(out[0], chunk, sizeof(chunk))) > 0) {
        if (b.n < (256u << 10)) {
            q4e_buf_add(&b, chunk, (size_t) r);
        }
    }
    close(out[0]);
    int status = 0;
    waitpid(pid, &status, 0);
    while (b.n > 0 && (b.s[b.n - 1] == '\n' || b.s[b.n - 1] == '\r')) {
        b.s[--b.n] = 0;
    }
    if (!WIFEXITED(status) || WEXITSTATUS(status) != 0) {
        // the model must see that the tool failed, not an empty result
        q4e_buf e = { 0 };
        char    head[96];
        snprintf(head, sizeof(head), "error: the tool command %s%d", WIFEXITED(status) ? "exited with status " : "was stopped by signal ",
                 WIFEXITED(status) ? WEXITSTATUS(status) : WTERMSIG(status));
        q4e_buf_str(&e, head);
        if (b.n > 0) {
            q4e_buf_str(&e, "\n");
            q4e_buf_add(&e, b.s, b.n);
        }
        q4e_buf_free(&b);
        return e.s;
    }
    return b.s;
}

static char * read_file(const char * path, size_t * len) {
    FILE * f = fopen(path, "rb");
    if (!f) {
        return NULL;
    }
    fseek(f, 0, SEEK_END);
    const long size = ftell(f);
    fseek(f, 0, SEEK_SET);
    char * s = malloc((size_t) size + 1);
    if (!s || fread(s, 1, (size_t) size, f) != (size_t) size) {
        fclose(f);
        free(s);
        return NULL;
    }
    fclose(f);
    s[size] = 0;
    *len    = (size_t) size;
    return s;
}

int main(int argc, char ** argv) {
    if (argc < 2) {
        fprintf(stderr,
                "usage: %s MODEL.gguf [-p PROMPT] [-s SYSTEM] [-n MAX_TOKENS] [--temp T] [--top-k K] [--top-p P] [--min-p P]\n"
                "       [--presence X] [--seed N] [--greedy] [--think] [--limit GIB] [--ctx N] [--coarse] [--no-gpu] [--chunk N] [--trace FILE]\n"
                "       [--tools FILE] [--tool-cmd CMD]\n",
                argv[0]);
        return 1;
    }
    // a closed pipe is an error to handle, not a reason to die
    signal(SIGPIPE, SIG_IGN);
    q4e_params        mp = q4e_params_default();
    q4e_ctx_params    cp = q4e_ctx_params_default();
    q4e_sample_params sp = q4e_sample_params_default();
    const char *      prompt = NULL, * system = NULL, * tools_path = NULL, * tool_cmd = NULL;
    int               n_predict = 1024;
    bool              think = false;
    cp.n_ctx = 8192;
    sp.seed  = (uint64_t) time(NULL);
    for (int i = 2; i < argc; i++) {
        const char * a    = argv[i];
        const char * v    = i + 1 < argc ? argv[i + 1] : NULL;
        bool         used = true;
        if (strcmp(a, "--greedy") == 0) {
            sp.temp = 0;
            continue;
        } else if (strcmp(a, "--think") == 0) {
            think = true;
            continue;
        } else if (strcmp(a, "--coarse") == 0) {
            cp.fine = false;
            continue;
        } else if (strcmp(a, "--no-gpu") == 0) {
            mp.gpu = false;
            continue;
        } else if (!v) {
            used = false;
        } else if (strcmp(a, "-p") == 0) {
            prompt = v;
        } else if (strcmp(a, "-s") == 0) {
            system = v;
        } else if (strcmp(a, "-n") == 0) {
            n_predict = atoi(v);
        } else if (strcmp(a, "--temp") == 0) {
            sp.temp = (float) atof(v);
        } else if (strcmp(a, "--top-k") == 0) {
            sp.top_k = atoi(v);
        } else if (strcmp(a, "--top-p") == 0) {
            sp.top_p = (float) atof(v);
        } else if (strcmp(a, "--min-p") == 0) {
            sp.min_p = (float) atof(v);
        } else if (strcmp(a, "--presence") == 0) {
            sp.presence_penalty = (float) atof(v);
        } else if (strcmp(a, "--seed") == 0) {
            sp.seed = strtoull(v, NULL, 10);
        } else if (strcmp(a, "--limit") == 0) {
            mp.mem_limit = (uint64_t) (atof(v) * 1073741824.0);
        } else if (strcmp(a, "--chunk") == 0) {
            mp.gpu_chunk = atoi(v);
        } else if (strcmp(a, "--ctx") == 0) {
            cp.n_ctx = atoi(v);
        } else if (strcmp(a, "--trace") == 0) {
            mp.trace_path = v;
        } else if (strcmp(a, "--tools") == 0) {
            tools_path = v;
        } else if (strcmp(a, "--tool-cmd") == 0) {
            tool_cmd = v;
        } else {
            used = false;
        }
        if (!used) {
            fprintf(stderr, "unknown or incomplete argument %s\n", a);
            return 1;
        }
        i++;
    }

    mp.runtime_reserve = q4e_reserve_for_ctx(cp.n_ctx);
    char            err[256] = { 0 };
    q4e_model *     m   = q4e_model_open(argv[1], NULL, &mp, err, sizeof(err));
    q4e_tokenizer * tok = m ? q4e_tokenizer_create(m->gguf, err, sizeof(err)) : NULL;
    q4e_ctx *       c   = tok ? q4e_ctx_create(m, &cp, err, sizeof(err)) : NULL;
    if (!c) {
        fprintf(stderr, "%s\n", err);
        return 1;
    }
    uint64_t      eos = 0;
    const int32_t im_end = q4e_token_find(tok, "<|im_end|>");
    q4e_kv_u64(q4e_gguf_find_kv(m->gguf, "tokenizer.ggml.eos_token_id"), &eos);

    q4e_json * tools = NULL;
    if (tools_path) {
        size_t len  = 0;
        char * text = read_file(tools_path, &len);
        tools = text ? q4e_json_parse(text, len, err, sizeof(err)) : NULL;
        free(text);
        if (!tools || tools->type != Q4E_J_ARR) {
            fprintf(stderr, "%s: %s\n", tools_path, tools ? "expected a JSON array of tools" : err[0] ? err : "cannot read the file");
            return 1;
        }
    }

    q4e_tokens t    = { 0 };
    q4e_buf    answer = { 0 };
    int32_t *  hist = malloc(sizeof(int32_t) * (size_t) cp.n_ctx);
    uint64_t   rng  = sp.seed * 0x9E3779B97F4A7C15ull + 1;
    char       line[16384], piece[512];
    bool       open_turn = false; // the last answer still needs its end marker
    if (!hist) {
        return 1;
    }

    for (int turn = 0;; turn++) {
        const char * user = prompt;
        if (!prompt) {
            fprintf(stderr, "\n> ");
            if (!fgets(line, sizeof(line), stdin)) {
                break;
            }
            line[strcspn(line, "\r\n")] = 0;
            if (line[0] == 0) {
                break;
            }
            user = line;
        }

        // the chat format of the model
        t.n = 0;
        bool ok = true;
        if (turn == 0) {
            ok = q4e_chat_begin(&t, tok, think ? "high" : "off", tools) && (!system || q4e_chat_message(&t, tok, "system", system));
        } else if (open_turn) {
            ok = q4e_chat_end(&t, tok);
        }
        ok = ok && q4e_chat_message(&t, tok, "user", user) && q4e_chat_generation(&t, tok, think);
        if (!ok) {
            fprintf(stderr, "cannot tokenize the message\n");
            return 1;
        }

        // one round per answer; a round that ends in tool calls is followed by another with their results
        bool full = false;
        for (int round = 0; round < MAX_TOOL_ROUNDS; round++) {
            if (q4e_n_past(c) + t.n + 8 > cp.n_ctx) {
                fprintf(stderr, "the context of %d tokens is full\n", cp.n_ctx);
                full = true;
                break;
            }
            const double t0 = now_s();
            memcpy(hist + q4e_n_past(c), t.ids, sizeof(int32_t) * (size_t) t.n);
            if (!q4e_eval_batch(c, t.ids, t.n)) {
                fprintf(stderr, "eval failed\n");
                return 1;
            }
            const double          t1 = now_s();
            const q4e_cache_stats s1 = q4e_cache_get_stats(m->cache);

            int  n_gen   = 0;
            bool stopped = false; // the model ended its answer itself
            answer.n     = 0;
            q4e_buf_add(&answer, "", 0);
            open_turn = true;
            for (; n_gen < n_predict && q4e_n_past(c) < cp.n_ctx; n_gen++) {
                const int32_t id = q4e_sample(q4e_logits(c), q4e_n_vocab(c), &sp, hist, q4e_n_past(c), &rng);
                if (id == im_end || (uint64_t) id == eos) {
                    stopped = true;
                    break;
                }
                int n = q4e_token_bytes(tok, id, piece, (int) sizeof(piece));
                n = n < (int) sizeof(piece) ? n : (int) sizeof(piece);
                fwrite(piece, 1, (size_t) n, stdout);
                fflush(stdout);
                q4e_buf_add(&answer, piece, (size_t) n);
                hist[q4e_n_past(c)] = id;
                if (!q4e_eval(c, id)) {
                    fprintf(stderr, "eval failed\n");
                    return 1;
                }
            }
            const double          t2 = now_s();
            const q4e_cache_stats s2 = q4e_cache_get_stats(m->cache);
            struct rusage         ru;
            getrusage(RUSAGE_SELF, &ru);
            const uint64_t h = s2.hits - s1.hits, mi = s2.misses - s1.misses;
            printf("\n");
            fprintf(stderr, "[prompt %d tokens %.1f tok/s | answer %d tokens %.1f tok/s | expert hits %.1f%% | context %d/%d | peak memory %.2f GiB]\n", t.n,
                    t.n / (t1 - t0), n_gen, n_gen > 0 ? n_gen / (t2 - t1) : 0.0, 100.0 * (double) h / (double) (h + mi + 1), q4e_n_past(c), cp.n_ctx,
                    ru.ru_maxrss / 1073741824.0);

            // tool calls: get every result, then let the model go on
            // only in an answer that the model finished, and only after its reasoning: a call that is cut off, or that the
            // model merely thinks about, is not run
            const char * body = answer.s;
            if (think) {
                const char * end_think = NULL;
                for (const char * q = strstr(answer.s, "</think>"); q; q = strstr(q + 1, "</think>")) {
                    end_think = q;
                }
                body = end_think ? end_think + strlen("</think>") : NULL;
            }
            q4e_tool_call calls[16];
            const int     n_calls = tools && stopped && body ? q4e_chat_parse_calls(body, tools, calls, 16, NULL) : 0;
            if (tools && !stopped && strstr(answer.s, "<tool_call>")) {
                fprintf(stderr, "[the answer was cut off; its tool calls are not run]\n");
            }
            if (n_calls == 0) {
                break;
            }
            if (round + 1 == MAX_TOOL_ROUNDS) {
                // the answer stays open, so the next message closes it as usual
                fprintf(stderr, "[stopped after %d rounds of tool calls; the last calls are not run]\n", MAX_TOOL_ROUNDS);
                for (int i = 0; i < n_calls; i++) {
                    q4e_tool_call_free(&calls[i]);
                }
                break;
            }
            t.n = 0;
            ok  = q4e_chat_end(&t, tok);
            bool have_all = true;
            for (int i = 0; i < n_calls; i++) {
                fprintf(stderr, "[tool call] %s %s\n", calls[i].name, calls[i].args);
                char * result = NULL;
                if (!have_all) {
                    // an earlier call has no result
                } else if (tool_cmd) {
                    result = run_tool(tool_cmd, calls[i].name, calls[i].args);
                } else if (!prompt) {
                    fprintf(stderr, "tool result> ");
                    if (fgets(line, sizeof(line), stdin) && line[0] != '\n') {
                        line[strcspn(line, "\r\n")] = 0;
                        result = strdup(line);
                    }
                }
                if (result) {
                    fprintf(stderr, "[tool result] %.200s%s\n", result, strlen(result) > 200 ? "..." : "");
                    ok = ok && q4e_chat_message(&t, tok, "tool", result);
                    free(result);
                } else {
                    have_all = false;
                }
                q4e_tool_call_free(&calls[i]);
            }
            if (!have_all || !ok) {
                break;
            }
            ok        = q4e_chat_generation(&t, tok, think);
            open_turn = false;
        }
        if (prompt || full) {
            break;
        }
    }
    q4e_json_free(tools);
    q4e_buf_free(&answer);
    free(hist);
    q4e_tokens_free(&t);
    q4e_ctx_free(c);
    q4e_tokenizer_free(tok);
    q4e_model_close(m);
    return 0;
}

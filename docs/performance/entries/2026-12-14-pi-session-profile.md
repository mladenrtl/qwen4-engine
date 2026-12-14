# Where a pi session's time goes

- **Date:** 2026-12-14
- **Commit:** ea5e3f3 (no code change)
- **Task:** 5.8 (serving, measurement)
- **Model:** UD-IQ4_XS, `q4e-server --port 18081` (defaults: `--ctx 40960`, chunks of 1,024, expert cache 6.23 GiB)
- **Client:** pi with the user's own agent folder (system prompt 7,116 tokens, 5 tools), `--thinking off -p --mode json`;
  a separate session folder and a scratch worktree
- **Machine state:** load average 7.4-9.1 (other programs), swap 7.6 of 10 GB used

## Why

All engine numbers so far come from `q4e-gen` with one prompt. This measures what a real agent session waits for.

## How it was measured

Three steps, each line of the server log and of pi's event stream timestamped:

1. "Read src/cache.c. Which functions handle stream mode, and how does q4e_cache_keep decide which experts to move?"
   One `read`, then the answer.
2. Add the missing options to the usage text printed in `tools/q4e-gen.c`, then run `make build/q4e-gen`.
   It took three `read` calls, one `edit`, one `bash` and an answer.
3. In step 2's session: show the git diff and say what it does. One `bash` and an answer.

All three answers were correct. The per-request times come from the server's `chat:` lines: new tokens divided by
their speed, and answer tokens divided by theirs. The rest of the wall time is snapshot loading, pi, and running tools.

## Results

| step | wall | requests | reading new tokens | generating | snapshots, pi, tools |
|---|---|---|---|---|---|
| 1 | 95.0 s | 2 | 79.4 s (12,784 tokens) | 14.0 s (242 tokens) | 1.6 s |
| 2 | 65.1 s | 6 | 34.4 s (4,835 tokens) | 26.6 s (421 tokens) | 4.1 s (mostly `make`) |
| 3 | 10.9 s | 2 | 4.7 s (300 tokens) | 5.7 s (86 tokens) | 0.5 s |
| **all** | **171.0 s** | 10 | **118.5 s (69%)** | **46.2 s (27%)** | **6.2 s (4%)** |

Step 1 read pi's system prompt again: 5,849 tokens, 35 s. The CLAUDE.md edits of 2026-12-13 had invalidated the
snapshot; later sessions resumed 7,072 tokens in 0.1 s. Without that one-time cost, reading takes 83 of 136 s (61%).

Per request:

| new tokens | read speed | answer tokens | generation speed |
|---|---|---|---|
| 5,849 (system prompt) | 166 tok/s | 25 | 10.9 tok/s |
| 6,935 (`cache.c`) | 157 tok/s | 217 | 18.6 tok/s |
| 1,076-1,635 (file parts) | 139-162 tok/s | 55-171 | 16.3-16.8 tok/s |
| 270-649 | 74-133 tok/s | 54-55 | 14.4-14.6 tok/s |
| 28-77 (a tool call's result) | 29-41 tok/s, about 1 s each | 32-44 | 14.7-15.8 tok/s |

## Meaning

- Reading tool output is most of the wait. Mid-size results of 650-7,000 tokens read at 133-166 tok/s, slower than the
  benchmark's 216 tok/s at the start of a context. Results under 100 tokens cost about 1 s each, mostly SSD reads of
  experts for a short chunk.
- Answers are short (25-55 tokens, mostly tool calls) and run at 14-17 tok/s, against 20 tok/s over 200 tokens in the
  benchmark. That is the start-of-answer cost from task 4.6, plus the busy machine.
- pi itself and the tools cost 4%.

# pi against q4e-server: large prompts, the 32K context, cut-off tool calls

- **Date:** 2026-12-12
- **Commit:** server built from the 4d code (ac97e5a), before it was committed
- **Task:** 5 (serving), no code change
- **Model:** UD-IQ4_XS, `q4e-server --port 18081 --ctx 32768` (expert cache 6.42 GiB, chunks of 1,024)
- **Client:** pi 1.9.1, `--provider llama-cpp --model qwen4 --thinking off -p --mode json`; model entry
  `contextWindow` 32768, `maxTokens` 8192; compaction defaults (`reserveTokens` 16384)
- **Machine state:** load average 5-7, swap 6.3 of 7 GB used

## Why

In a pi session an answer ended as raw text `<tool_call><function=bash>...` with "Response was truncated before
completion". The session file showed the context at 29,198 tokens (below 32,768) and an answer of 81 tokens with
stop reason `length`.

## Cause (confirmed)

- pi caps every answer: `max_tokens = min(maxTokens, contextWindow - estimated input - 4096)`
  (`clampMaxTokensToContext` in pi-ai `dist/api/simple-options.js`). At about 28,700 tokens of context nothing is
  left, and pi sends `max_tokens` 1.
- The server stops at that limit with `finish_reason: "length"`; its parser never runs an incomplete tool call, so
  pi shows the call as text. The engine behaves correctly.
- pi compacts above `contextWindow - reserveTokens` (16,384), but only before a new user message or after a failed
  request, never between the steps of one agent run. One `read` of a large file adds 15-22K tokens within a run.
- pi estimates new tool output at about 4 characters per token; on this repo's code and TASKS.md it is about 3. So
  right after a big read pi overestimates the room and the answer gets through; the cap bites one step later, when
  pi counts from the server's exact usage of the previous answer.

## Runs

| run | what | requests (server log) | result |
|---|---|---|---|
| 1 | first message with a 20K-token attachment, no tools needed | compaction request 26,577 tokens cold, then agent 7,104 (1,266 reused) | pi compacted before answering (`overflow`): 2 min 50 s just for the summary; the answer came from the summary; repeated on the second run (no snapshot reuse) |
| 2 | read `TASKS.md` and `src/forward.c` in one step | next request 40,066 tokens | server 400 `context_length_exceeded`; pi compacted after the error; `-p` run ended with no answer |
| 3 | read three files (77 KB) | next request at least 32,768 | same 400 error |
| 4 | read two files (65 KB), then a long answer | 28,719 tokens (21,893 evaluated) | answer 904 tokens, `stop`: pi's estimate left room |
| 5 | read two files, then a `bash` call, then a long answer | 28,748, then 28,937 (149 evaluated) | **answer 1 token, `length`**: the user's case reproduced |

## Performance

| | |
|---|---|
| prompt, cold | 152-159 tok/s at 26,577 tokens; 137 tok/s for 21,893 tokens of tool output; 201 tok/s at 5,838 |
| resume of pi's 6,710-token start | 0.1 s from a snapshot |
| generation | 16.5-18.7 tok/s at 7K context; 17.8 tok/s at 28.7K (904 tokens): no slowdown at long context |
| peak | 10,366,844,928 bytes resident (9.65 GiB), footprint 10,434,584,544 bytes |

## Fix options (none applied)

1. Server `--ctx 40960` with pi `contextWindow` 40960: 8K more room; fits the 10 GB cap, smaller expert cache,
   somewhat slower generation.
2. Read big files in parts (line ranges), or say so in the agent's instructions, so one tool result stays small.
3. Log the request's `max_tokens` in the server's `chat:` line, so the next cut-off is visible in the log.

Lowering `contextWindow` (an earlier suggestion) makes the cap smaller and the problem worse.

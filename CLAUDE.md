# qwen4-engine

A C library and tools that run Qwen4-35B-A3B (GGUF architecture `qwen4exp`) on an M3 Pro MacBook under a hard 10 GB memory cap for the whole process. Dense weights stay in RAM; the 256 experts per layer are read from SSD into a fixed-size cache; Engram and token-embedding rows are read from SSD per token.

`TASKS.md` is the task list and the record of every measurement. Read it before changing anything that affects speed, memory or accuracy.

## Working rules

- Work one task at a time: finish it, write the result into `TASKS.md`, report, and wait for a go-ahead before the next task.
- Every change that moves speed, memory or accuracy gets an entry in `docs/performance/entries/` (copy `TEMPLATE.md`) and a row in the timeline of `docs/performance/README.md`; `docs/performance/tests.md` lists the tests and their latest results.
- Commit only when asked.
- The llama.cpp checkout next to this repo (`../llama.cpp`, where the Makefile looks for it) is the read-only source of truth for the model (`src/models/qwen4exp.cpp`). Never modify it, and do not use its old `build/`; the reference build lives in `ref/llama-build`.
- Do not rebuild a binary in `build/` while a background run is using it.
- The 10 GB cap is a hard limit. Check peak resident memory after any change to the cache, the context or buffers.

## Model files

```
M=<folder with the GGUF files>   # this machine's location is in CLAUDE.local.md
$M/Qwen4-35B-A3B-UD-Q4_K_S-00001-of-00002.gguf   # 21.6 GiB: dense weights and experts
$M/Qwen4-35B-A3B-UD-Q4_K_S-00002-of-00002.gguf   # 11.0 GiB: Engram table
```

Tools take the first file; the second is found next to it. Loading takes a few seconds and wires about 9.9 GiB, so run only one engine process at a time.

## Build and test

```
make                                   # build/libq4e.a and the tools; make METAL=0 builds without the GPU path
make test MODEL="<file1> <file2>"      # decoders, kernels, GPU kernels, expert cache, tokenizer, chat format (plain make does not rebuild build/test-*)
make test-server MODEL=<file1>         # starts the server and runs tests/test-server.py
make test-snapshot MODEL=<file1>       # a resumed sequence gives bit-for-bit the same logits
make build/ref-dump build/ref-render   # llama.cpp reference tools (need ref/llama-build)
```

Forward-pass checks against llama.cpp dumps (the dumps in `ref/runs/*.bin` are not in git; recreate them with `build/ref-dump`):

```
build/test-forward <file1> ref/runs/short-metal.bin [--layers] [--exact|--coarse] [--batch] [--no-gpu]
build/test-forward <file1> ref/runs/long-logits.bin --gap 100 [--no-gpu]   # GPU path: positions 100 tokens apart
```

GPU checks: `build/test-metal <file1>` (every kernel against an exact product, tile edges, large inputs, repeat runs, buffer reuse). Run it, and a long prompt through `build/q4e-gen`, with `MTL_DEBUG_LAYER=1 MTL_SHADER_VALIDATION=1` after any shader change: Metal then checks every GPU memory access.

## Run

```
build/q4e-chat <file1> [-p "..."] [--think] [--ctx N] [--limit GB] [--tools FILE --tool-cmd CMD]
build/q4e-server <file1> [--port 18081] [--ctx N] [--limit GB] [--api-key KEY]   # default port 8080, context 40960 (q4e-chat: 8192)
build/q4e-gen <file1> <dump-or-text-file> <n>      # benchmark generation
```

- `--limit GB` lowers the budget: about 2.3 GiB is fixed (about 2.9 with the GPU) plus 24 KB per token of `--ctx` and 200 MiB, and the rest is expert cache; `--limit 5` gives prompts at 170 tok/s and generation at 9.7 tok/s with the GPU, 15.5 and 12.0 tok/s with `--no-gpu`, at 4.7-4.9 GiB peak (measured 2026-12-13).
- Contexts up to about 40K tokens fit the 10 GB cap. `--ctx 65536` shrinks the expert cache to 6.0 GiB; `--ctx 131072` within 10 GB runs at about 15 tok/s; `--limit 13` restores normal prompt speed and 16 tok/s generation but goes over the 10 GB cap, and a context filled toward 128K has not been tested (task 5.3).
- pi agent: start the server with `--port 18081`, then `pi --provider <name> --model <id> --thinking off`, with the provider name and model id from the user's pi config (CLAUDE.local.md has this machine's). The server ignores the model id.
- `~/.pi/agent/models.json` holds plaintext API keys. Never print it whole; read only ids and base URLs with `jq`.

## Layout

| Path | Contents |
|---|---|
| `include/q4e*.h` | public headers; `q4e.h` includes all |
| `src/gguf.c` | GGUF v3 reader |
| `src/quant.c` | scalar decoders for all tensor types, bit-exact against ggml; the reference for kernels |
| `src/kernels.c` | NEON integer dot-product kernels (`q4e_matvec`, `q4e_matmul`, `dot2_*`) |
| `src/pool.c` | thread pool, 6 P-core threads |
| `src/cache.c` | expert cache: wired slab, clock eviction, stream mode for long chunks (`q4e_cache_keep` keeps the end of a chunk), 8 read threads, request trace |
| `src/model.c` | loader, memory budget (`q4e_reserve_for_ctx`) |
| `src/forward.c` | the forward pass: `q4e_eval`, `q4e_eval_batch`, `q4e_ctx_reset` |
| `src/tokenizer.c`, `src/unicode_data.c` | BPE tokenizer; the data file is generated by `tools/gen-unicode.py` |
| `src/chat.c`, `src/json.c`, `src/sample.c` | chat template, tool-call parser, JSON, sampling |
| `tools/` | `q4e-chat`, `q4e-server`, `q4e-gen`, benchmarks, `trace-replay`, `gguf-info` |
| `ref/` | `dump.cpp` and `render.cpp` (llama.cpp reference tools), prompts in `ref/runs/` |
| `tests/` | unit tests, chat fixtures in `tests/chat/`, server tests in Python |

## Things that are easy to get wrong

- **Inputs are quantized, not only weights.** Kernels take inputs as 15-bit integers split into a value and a rest part. 8-bit inputs (`--coarse`) are faster but give a 7% error on the residual; do not make them the default.
- **Any change to the forward pass must be checked against llama.cpp** with `build/test-forward`. Small differences in the last layers on long prompts are numeric noise between implementations (llama.cpp CPU and Metal differ from each other by more); a difference in early layers is a bug.
- **The engine cannot rewind.** The Gated DeltaNet layers keep recurrent state, so a changed prompt prefix means `q4e_ctx_reset` and a full re-evaluation. The server reuses context when the new request extends its last answer, or resumes from a saved snapshot (`q4e_ctx_write` / `q4e_ctx_read`, task 5.6) that matches the start of the prompt. Any new state in `q4e_ctx` must be added to the snapshot format, or resumed sequences silently differ; `build/test-snapshot` checks that the logits stay bit for bit equal.
- **Tokenize the whole prompt in one pass.** Tokenizing pieces separately changes token boundaries. User text is protected from being read as control tokens with `q4e_tokenize_ranges`.
- **The tool-call parser returns only complete, well-formed calls** and never reads structure inside parameter values. Calls in a cut-off answer or inside reasoning are not run.
- **The GPU path (Metal, `src/metal.m`, `src/metal/kernels.metal`) changes chunking.** With a GPU, prompts run in chunks of 1,024 tokens (`--chunk N`, 64 to 2,048: larger is faster for prompts and takes more of the expert cache) and matrix products with 16 or more inputs go to the GPU, the DeltaNet recurrence and the attention too, the experts too, straight from the cache slots (`q4e_metal_moe`); long chunks put the expert cache in stream mode (`q4e_cache_start(..., stream)`); with `--no-gpu`, `--exact` or `make METAL=0` everything stays on the CPU in chunks of 32. GPU results are close to the CPU path but not bit-identical: weights and inputs pass through half precision (an input row above 2^14 is scaled by a power of two first), so a chunk split that sends a piece of fewer than 16 tokens to the CPU changes the numbers slightly (up to about 0.1 nats of KL, the same noise as between implementations). Memory the GPU uses must be registered with `q4e_metal_register` and unregistered before it is freed.
- **The MTP head (layer 40) is not implemented** and gets no cache slots; it measured break-even and was skipped.
- **Cache size matters, the eviction rule does not.** Clock eviction is about as good as LRU here; see task 1.5 before trying another rule.
- Prompt evaluation runs in chunks, layer by layer: 1,024 tokens with the GPU (`--chunk`), 32 without. A first request from an agent with a long system prompt (pi: about 6,000-7,000 tokens) takes under a minute with the GPU (4–5 minutes with `--no-gpu`); later sessions with the same start resume from a snapshot in a few seconds.

## Numbers to compare against (measured 2026-12-13; `TASKS.md` has the current ones)

`q4e-gen ref/runs/p-long.txt 200` (2,666-token prompt, 200 generated), GPU path, default budget:

- UD-Q4_K_S: prompt 191-203 tok/s, generation 17-18 tok/s (expert hits about 90% at `--ctx 8192`, 88% at 40960), peak resident 9.65-9.68 GiB; `--no-gpu`: prompt 28 tok/s, generation 18 tok/s, 9.9 GiB.
- UD-IQ4_XS: prompt 194-217 tok/s, generation 19.5-20.6 tok/s, peak 9.65-9.68 GiB; `--no-gpu`: 32 and 22 tok/s.
- llama.cpp on the same machine: generation 12.3 tok/s, prompt 143 tok/s at 4,096 tokens, 17.6 GB.

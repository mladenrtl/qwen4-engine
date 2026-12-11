# Tasks

Decisions (2026-12-09): hard cap 10 GB for the whole process, text chat plus the MTP head, llama.cpp baseline before engine code.

## Phase 0 - baseline and measurements
- [x] 0.1 Build current llama.cpp into `ref/llama-build` (does not touch Studio's `build/`)
- [x] 0.2 llama.cpp baseline, Metal, experts on CPU via mmap, 8K context: 12.3 tok/s generation, 9.7 tok/s prompt (25 tokens, cold), 17.6 GB peak footprint. Its MoE cache turned itself off in mmap mode, and the memory cannot be capped on macOS.
- [x] 0.3 Real expert hit rate from this engine: 91.8-93.1% during generation with the 6.69 GiB cache (about 24-26 misses per token); 70% while reading a long prompt in chunks. The curve over cache sizes is task 3.6.
- [x] 0.4 SSD random reads with F_NOCACHE, cold file: one aligned 1.8 MiB read per expert 3,400-3,800 experts/s (4 threads); three unaligned 0.6 MiB reads per expert, as in the GGUF, 3,350-3,550 experts/s (8 threads). 16 KiB reads: 109,000/s. A fully cold token (320 experts) costs about 90 ms.
- [x] 0.5 Reference dumps: done as task 3.0; prompts in `ref/runs/` (short, B-tree question, 2,666-token document)

## Phase 1 - file format and loading
- [x] 1.1 GGUF reader in C (`src/gguf.c`, `tools/gguf-info.c`)
- [x] 1.2 Decided: no repack. Experts are read in place from the GGUF; the aligned layout gains too little for 19 GB of disk.
- [x] 1.3 Loader (`src/model.c`): 2.31 GiB of dense weights mapped and wired, Engram and token embedding rows read from SSD (1.66 ms per token for the 16 Engram rows, read one by one; batch them later)
- [x] 1.4 Expert cache (`src/cache.c`): wired slab, 6.69 GiB = 3,767 slots (36% of experts) at the 10 GB limit, clock eviction with a use counter, 8 read threads, request trace. Verified against the file; peak resident memory 9.0 GiB. A miss costs about 0.5 ms. Synthetic Zipf requests (not real routing): 73% hits -> 41 ms/token of reads, 85% hits -> 26 ms/token.
- [x] 1.5 Cache tuning, with the replay results of 3.6:
  - eviction rule kept: a use-count rule with half-lives of 16-1,024 tokens was tried in `build/trace-replay`; the best setting cut misses 8% on one trace and added 13% on the other
  - the MTP layer no longer gets cache slots (`src/model.c`)
  - the runtime reserve follows the requested context (`q4e_reserve_for_ctx`: 24 KB per token + 200 MiB) instead of a fixed 1 GiB; at the default context the cache grows from 6.69 to 7.40 GiB
  - 400-token generation: hits 94.7% (was 91.9%), 17.1 misses per token (was 25.9), read wait about 10.3 ms (was 13.1), 19.5-20.0 tok/s (was 18.6-19.4); peak resident 9.88-9.91 GiB at contexts of 8,192 to 40,000
  - honest note: at the same cache size (6.69 GiB) the run now also shows 20.3 misses and 20.2 tok/s, so most of the speed is within run-to-run noise; the larger cache mainly lowers read wait
- [x] 1.6 Overlap expert reads with compute (2026-12-10): `q4e_cache_start` queues the missing experts and returns at once, `q4e_cache_finish` waits (`q4e_cache_get` is both); `layer_ffn` computes the cached experts and the shared expert in between, then the experts just read. Results are bit for bit the same (each expert writes its own output and the sums keep their order; `c->xq` is set again after the shared expert used it). `read_ns` now counts only the time spent waiting.
  - `q4e-gen ref/runs/p-long.txt` (2,666-token prompt, cold expert cache), old build vs new, alternating: prompt 23.8 / 23.4 / 21.3 tok/s before, 27.0 / 27.1 / 27.8 after (**+17%**); prompt SSD wait 10.0 -> 2.6 ms/token; generation 19.3-19.4 -> 19.8-20.3 tok/s (300 tokens; read wait 9.4 -> 6.7 ms/token); 100 generated tokens identical
  - `make test`, `make test-server` pass; `test-forward short-metal.bin`: 4 of 4 equal, KL 0; peak resident 9.95 GiB (test-forward), no new buffers

## Phase 2 - kernels (CPU, NEON)
- [x] 2.0 Scalar reference decoders for all 9 tensor types, bit-exact against ggml on the real model (`make test`)
- [x] 2.1 NEON matvec kernels (`src/kernels.c`): Q8_0, Q4_K, Q5_K, Q6_K, IQ4_XS, IQ4_NL with an 8-bit input and integer dot products; F32, BF16, F16 with a float input. All match the reference decoders to 3e-7 (`make test`). One P-core, data in cache: 31-54 G weights/s for the quantized types.
- [x] 2.1b Thread pool (`src/pool.c`, workers spin briefly then sleep, pinned to P-cores by QoS). Out of cache at 6 threads (`build/kernel-bench`): experts 157 G weights/s (89 GB/s of weight data, near the memory limit), output head 5.3 ms per token, qkv 0.33 ms. More than 6 threads does not help. Rough compute estimate: 3.3 G weights per token -> 25-35 ms.
- [x] 2.1c 8-bit input error on real activations: 7% mean on the residual by the last layers, too much; fixed with 15-bit inputs (tasks 3.1 and 3.7b)
- [x] 2.2 RMS norm, RoPE, SiLU, softmax, top-k: done inside `src/forward.c`

## Phase 3 - model (plan: ~/.claude/plans/velvet-hugging-cherny.md)
- [x] 3.0 Reference dumps from llama.cpp (`ref/dump.cpp` -> `build/ref-dump`, Metal, one token at a time) and `tests/test-forward.c`
- [x] 3.1 Forward pass, one token at a time (`src/forward.c`): hyper-connections, MoE with shared expert, Gated DeltaNet, Engram, dense attention, output head
  - exact mode (`--exact`): every tensor within 5e-4 of llama.cpp, same next token on all compared positions
  - fast mode: 8-bit inputs gave 7% mean error on the residual, so inputs now use two 8-bit passes (about 15 bits): 0.1% mean error, same next tokens
- [x] 3.2 First real numbers (`build/q4e-gen`, greedy, 400 tokens, 10 GB limit): 15.3 tok/s generation, expert hit rate 91.8%, read wait 12 ms/token, peak resident 9.23 GiB. llama.cpp: 12.3 tok/s at 17.6 GB.
- [x] 3.3 Sparse attention selection (`qsa_select` in `src/forward.c`): on a 2,666-token prompt the attention output of the early attention layers matches llama.cpp within 2e-3 past 2,048 tokens, and the next token is equal at all 4 compared positions. Chat context default is now 8,192.
- [x] 3.3b Long-prompt accuracy gap explained (plan step 1). At position 2,040 of the 2,666-token prompt, last-layer error against llama.cpp Metal: exact mode 4.8%, fast mode 5.8%, so it is not the input rounding. llama.cpp's own CPU backend differs from its Metal backend by 16% in the last layer and 22% on the logits at the same position. Over 133 positions (every 20th): same next token as llama.cpp Metal on 119 (token by token) and 120 (batched), mean KL 0.096 and 0.119 nats. llama.cpp CPU vs llama.cpp Metal over the same positions: 117 of 133, mean KL 0.387. So the engine is closer to llama.cpp Metal than llama.cpp's own CPU backend is; the gap is numeric noise between implementations.
- [x] 3.3c Attention cache in 16-bit floats (keys, values, indexer keys; llama.cpp's default too): about 24 KB of state per token instead of 47. Context up to about 40,000 tokens fits the 1 GiB reserve (49,152 does not). Accuracy unchanged: 119 of 133 next tokens equal to llama.cpp Metal on the long prompt, mean KL 0.12; short prompt 4 of 4. Not tested: an actual conversation longer than 2,750 tokens.
- [x] 3.4 Tokenizer (`src/tokenizer.c`, Unicode classes generated by `tools/gen-unicode.py`): same tokens as llama.cpp on 7 files, about 150,000 tokens, with and without special-token parsing
- [x] 3.5 Sampling (`src/sample.c`: presence penalty, top-k, top-p, min-p, temperature) and the chat CLI `build/q4e-chat` (one-shot with -p, or multi-turn from stdin; context capped at 2,048 until 3.3)
- [x] 3.5b One public header `include/q4e.h` over model, context, tokenizer and sampler
- [x] 3.6 Trace replay tool (`build/trace-replay TRACE`): hit rate and misses per token for cache sizes 2-14 GiB under the engine's clock rule, LRU and the best possible rule. Two traces (`ref/runs/btree.trace` 448 tokens, `ref/runs/hashmap.trace` 1,002 tokens of C code and German), second half counted:
  - clock and LRU are equal within 1 point at every size, so the eviction rule is not the lever
  - at 6.5 GiB: 91.2-91.5% hits, 27-28.5 misses per token; best possible 95.9-96.4%, 12-13 misses per token
  - size matters most: 4 GiB 83-84%, 8 GiB 94%, 10 GiB 97%, 12 GiB 98-99%
  - a 448-token answer touches 7,535 of 10,240 experts, a 1,002-token one 8,562, so the set of experts in use is not small
  - found: the cache gives about 3% of its slots to the MTP layer, which is never used now
- [x] 3.7a Batched prompt processing (plan step 2): `q4e_matmul` decodes a weight row once for up to 32 inputs; `q4e_eval_batch` runs chunks of 32 tokens layer by layer, experts grouped per chunk, logits only for the last token. 2,666-token prompt: 23-25 tok/s, was 14.5 token by token. Agreement with llama.cpp Metal over 133 positions is unchanged within run-to-run noise (118-120 same next token; mean KL 0.12-0.25, driven by one or two outlier positions). Chat on a 2,569-token document: prompt 22.1 tok/s, answer 17.9 tok/s, peak 9.47 GiB.
- [x] 3.7b Single-pass kernels for 15-bit inputs (plan step 3, `dot2_*` in `src/kernels.c`): weights unpacked once, value and rest summed separately and joined in float. Per core: Q4_K 30 G weights/s (two passes: 22), Q8_0 32 (16), IQ4_XS 39 (25), Q6_K 24 (14). Generation, 400 tokens: 18.6 tok/s at 15 bit (was 16.5), 21.0 at 8 bit. Short-prompt residual error fell to 2.7e-4 mean.
- [x] 3.8 MTP head and draft-verify loop (plan step 4): skipped (user decision, 2026-12-09), not built. Measured its ceiling first (`build/q4e-gen ... 400 --replay`): one token at a time 51.4 ms/token; two tokens per pass 43.5 ms/token before the second output head (+2.7 ms), four 37.9, eight 34.8. A draft round at depth 1 costs about 91 ms for the pair + about 7 ms for the draft block and its output head + 1.5 ms catch-up = about 99.5 ms. At llama.cpp's reported 0.89 acceptance that yields 1.89 tokens, so about 52.6 ms/token against 51.4 now: break-even at best, slower at lower acceptance. Revisit only if a Metal path makes two-token passes much cheaper.

## Phase 4 - correctness and speed
- [x] 4.1 Longer prompt compared (2,666 tokens, see 3.3 and 3.3b)
- [x] 4.1b Five more prompt types against llama.cpp Metal (`ref/runs/cases/*.txt`): the engine generates up to 250 tokens greedily, llama.cpp scores the same tokens, every 3rd position of the answer is compared (`q4e-gen --save-tokens`, `ref-dump -i`, `test-forward`):
  - Python code 84 of 84 next tokens equal (mean KL 0.0005); Serbian 83 of 84 (0.0019); Chinese 84 of 84 (0.0002); multi-turn with a system message 38 of 38 (0.0022); thinking mode 84 of 84 (0.0042). Total 373 of 374.
  - the chat tool's `--think` mode was run for the first time and works
  - not covered: tool calling, images, prompts with tokens typed as control tokens by the user, contexts beyond 2,750 tokens in a real chat
- [ ] 4.2 Metal path for prompt evaluation, sharing the wired weights and expert slab without copy (plan: stage 1 kernels, stage 2 dense products in 512-token chunks, stage 3 experts, stage 4 the rest if the profile says so)
  - [x] stage 1 (2026-12-11): `src/metal.m` (`q4e_metal_create`, `q4e_metal_register` wraps host pages with `newBufferWithBytesNoCopy`, `q4e_metal_matmul`), `src/metal/kernels.metal` adapted from ggml's `kernel_mul_mm` (64 rows x 32 inputs per threadgroup, half-precision tiles, float sums, output row stride) for Q8_0, Q4_K, Q5_K, IQ4_XS and BF16, compiled at start from `src/metal_src.c` (`tools/gen-metal-src.py`); `make METAL=0` builds without it. M3 Pro: max buffer 21.06 GiB, so the 21.6 GiB model map is wrapped per tensor, the slab in one piece
  - `build/test-metal MODEL [--bench]` (in `make test`): against an exact product of the decoded weights, 77 inputs, relative error 1.9-2.8e-4 for every type. ggml's Q4_K decoder divides the scale by 16 in half precision, which loses small scales (3.0e-3); dividing in float gives 2.8e-4
  - 512 inputs: Q8_0 2048 x 12288 (`attn_qkv_gate`) 5.2 ms, 0.010 ms per token (on the CPU all DeltaNet projections take 9.3 ms per token); one expert's gate 0.6-0.9 ms, down 1.2 ms per 512 inputs
  - [x] stage 2 (2026-12-11): with a GPU, prompts run in chunks of 512 tokens (`MAX_CHUNK`; 32 without, as before) and every matrix product with 64 or more inputs goes to the GPU (`mvb` in `src/forward.c`; F32 and F16 kernels added for the router). The model shares the dense weights with the GPU at load (`params.gpu`, `--no-gpu` in q4e-gen, q4e-chat, q4e-server and test-forward; exact mode stays on the CPU) and reserves 320 MiB more for the chunk buffers and the Metal runtime. Chunk buffers are page-aligned and shared; the attention selection rows are `idx_top_k + kpool` long instead of the context; router, pair and Engram arrays moved from the stack into the context
  - `q4e-gen ref/runs/p-long.txt 200`, CPU and GPU alternating: prompt 27.2 / 27.6 tok/s -> **47.1 / 47.5 tok/s** (1.7x); generation 18.7 / 19.1 -> 17.9 / 18.3 tok/s (the expert cache is 320 MiB smaller); peak footprint 9.91 -> 9.84 GiB
  - prompt profile with the GPU, ms per token: expert compute (still CPU) 9.0, expert SSD wait 5.3, hyper-connections 2.5, DeltaNet recurrence 2.0, attention core 1.5, all matrix products 2.2 (was 18.2); total 22.7
  - expert cache hits fall from 70% to 4% in the prompt: a 512-token chunk uses nearly all 10,240 experts and the cache holds about 4,300, a cyclic pattern in which clock eviction drops every expert just before its next use. Stage 3 must keep a fixed resident set and read the rest into stream slots without evicting it (estimate: about 42% hits)
  - accuracy: `test-forward ref/runs/long.bin --batch` (2,666 tokens, llama.cpp Metal reference) next token equal on 4 of 4 with and without the GPU, KL mean 0.98 (GPU) vs 1.04 (CPU), the known long-prompt gap (3.3b); short-metal.bin 4 of 4, KL 0; `make test`, `make test-snapshot` (logits bit for bit equal after a resume) and `make test-server` pass
  - fixed on the way: neighbouring tensors share pages, so their GPU regions overlap and a plain binary search missed the right one (a product silently fell back to the CPU)
  - code review fixes (2026-12-11): inputs above the half-precision range overflowed to inf on the GPU, so each input row is now scaled by a power of two when its largest value is above 2^14 (`q4e_row_scale` / `q4e_row_unscale`, cost not measurable: the 512 x 12288 product stays 5.4 ms); a context unregisters its GPU buffers before freeing them (`q4e_metal_unregister`); if the buffers cannot be shared the context falls back to the CPU instead of failing; the region lookup checks every region that can reach the pointer; the per-token input buffers count against the reserve; `--exact` in test-forward takes no GPU reserve; a missing `indexer.top_k` gets its own error; `make METAL=0/1` rebuilds `metal.o` (stamp file)
  - tests, chosen after llama.cpp's `test-backend-ops` (squared error against a reference, at most 5e-4 for matrix products) and Apple's Metal validation:
    - `build/test-metal`: every type against an exact product, per input row error below 1e-3 (measured 2.2-4.6e-4); input counts 1, 31, 32, 33, 64, 77, 512; rows not a multiple of 64; strided inputs and outputs; large inputs (1e6), an outlier (3e5), zero rows, alternating signs; two runs give the same bits; 40 rounds of register, use, unregister, free. With the scaling switched off on purpose, the large and outlier cases fail with NaN, so the test catches the overflow
    - `MTL_DEBUG_LAYER=1 MTL_SHADER_VALIDATION=1`: test-metal and a 2,666-token prompt through q4e-gen run without a validation error; test-metal under AddressSanitizer and UndefinedBehaviorSanitizer is clean
    - against llama.cpp: `test-forward ref/runs/long-logits.bin --gap 100` (26 positions 100 tokens apart, so every chunk runs on the GPU): next token equal on 25 of 26, mean KL 0.093, max 0.51 (GPU) vs 23 of 26, 0.106, 1.63 (CPU). The plain `--batch` run (gaps of 20 tokens) never reaches the GPU threshold, so it cannot test the GPU
    - `build/test-snapshot` (now with `--no-gpu`): the same prompt read in one pass and with a 40-token CPU tail, as a resumed request: same next token, KL 0.10 nats with the GPU, 0.00007 on the CPU only; this is the noise between implementations (llama.cpp CPU vs Metal: 0.39, task 3.3b), so the check allows 0.3 with the GPU. Three contexts created one after another give the same logits bit for bit
    - `--limit 5`: prompt 46.2 tok/s with the GPU vs 15.2 without (with a small cache the CPU path waits for the SSD, and 512-token chunks share each read among more tokens); generation 10.4 vs 11.9 tok/s (the cache is 320 MiB smaller); peak 4.84 / 4.91 GiB
    - `make test`, `make test-server` pass; default budget: prompt 46.1 tok/s, generation 17.4 tok/s, peak 9.84 GiB
  - server slices (2026-12-11): q4e-server read prompts in slices of 256 tokens (progress lines, stop check), which capped the GPU chunks at 256; a slice is now one engine chunk (`q4e_ctx_chunk`: 512 with the GPU, at least 256). A real pi cold start with 256-token slices: 5,375 tokens at 33.7 tok/s (2m40s); pi-sized check (7,241 tokens, 6 tools, `--ctx 32768`) with 512-token slices: 43.2 tok/s, 168 s (the CPU path took 290 s), then a new conversation resumed 7,219 tokens in 1.2 s; `make test-server` passes
  - pi puts the repository's CLAUDE.md into its system prompt (from about token 2,368), so an edit of CLAUDE.md makes the next pi session read the rest of its prompt again
- [x] 4.2a Profile before Metal (2026-12-10): `q4e_ctx_profile` (wall-clock counters per phase in `src/forward.c`, results unchanged) and `build/q4e-gen MODEL PROMPT N --profile`. 2,666-token prompt from a cold cache, then 200 generated tokens, default budget, two runs within 2%:

  | phase, ms per token | prompt | generation | prompt at `--limit 5` |
  |---|---|---|---|
  | expert SSD wait | 11.2 (26%) | 11.3 (20%) | 34.4 (51%) |
  | expert compute | 8.4 (19%) | 10.7 (19%) | 8.6 |
  | DeltaNet projections | 9.3 (21%) | 10.0 (18%) | 9.1 |
  | hyper-connections | 5.9 (13%) | 5.9 (11%) | 5.9 |
  | attention projections | 2.7 (6%) | 2.9 (5%) | |
  | DeltaNet recurrence | 1.9 (4%) | 2.3 (4%) | |
  | shared expert | 1.4 (3%) | 1.8 (3%) | |
  | attention core | 1.3 (3%) | 2.9 (5%) | |
  | output head | 0 | 4.3 (8%) | |
  | Engram, router, selection, embedding | 1.5 (3%) | 3.1 (6%) | |
  | **total** | **43.5 (23.0 tok/s)** | **55.3 (18.0 tok/s)** | **66.8 (15.0 tok/s)** |
  | of which matrix products | 18.2 (42%) | 24.3 (44%) | 18.0 |

  - the prompt is not purely compute-bound: waiting for expert reads is its largest single part, because a 32-token chunk touches the union of its tokens' experts and the cache starts cold
  - matrix products, the part a GPU does well, are about 42% of prompt time; with SSD wait fixed at about 11 ms, even free compute would cap the prompt near 90 tok/s, and moving only the matrix products to the GPU would give roughly 1.4-1.5x (estimate)
  - hyper-connections cost 5.9 ms per token in both phases, more than expected for their size: a CPU optimization candidate
- [x] 4.2b Larger prompt chunks (2026-12-10): tried MAX_BATCH 64 and 128 (now a compile-time setting, `-DMAX_BATCH=N`) against 32, same 2,666-token prompt from a cold cache: 32 tokens 43.4 ms/token (23.1 tok/s), 64 tokens 47.1 (21.2), 128 tokens 45.1 (22.2). Matrix products barely change (18.4, 18.6, 16.5 ms/token), but the expert SSD wait grows (10.5, 13.6, 14.7 ms/token): a bigger chunk needs more different experts of a layer at once than that layer's part of the cache holds, so they are read again (my reading, not measured directly). 32 stays the default.
- [x] 4.2c What a GPU does for prompts here (2026-12-11): llama.cpp Metal (`ref/llama-build/bin/llama-bench -p 4096 -n 0 -ngl 99 -ot exps=CPU -b 2048`, experts in mmap memory, large batches sent to the GPU): 4,096-token prompt at 111 tok/s with GPU batches of 128, **143 tok/s** with 512, 154 tok/s with 2,048; peak footprint 17.6-18.1 GB, so the experts were read from memory, not the SSD. This engine on the CPU: 25-27 tok/s. A Metal prompt path within 10 GB would be capped by the GPU (about 140-150 tok/s) or by SSD reads (at about 3,500 experts/s and a third of the experts cached, roughly 250 tok/s at 512-token chunks, more with larger ones; estimate), so about 100-150 tok/s, 4-6 times now (estimate)

## Phase 5 - tool calling and serving
- [x] 5.1 Tool calling in the chat CLI:
  - `src/json.c` (JSON parser and writer), `src/chat.c` (the model's chat format: tool declarations, tool results, earlier answers with tool calls, a renderer for OpenAI-style message lists, and a parser for tool calls in an answer)
  - `build/q4e-chat --tools FILE [--tool-cmd CMD]`: calls are printed; results come from the command (tool name in `Q4E_TOOL_NAME`, arguments as JSON on stdin) or are typed in; examples in `examples/tools.json` and `examples/tool.sh`
  - format check: for 5 conversations (plain, thinking, tools with out-of-order results and non-ASCII text, nested arguments, tool call and results) the engine builds exactly the tokens of llama.cpp's rendering of the model's template (`build/ref-render`, expected files in `tests/chat/`, part of `make test`)
  - model check against llama.cpp Metal: prompt leading to a tool call 47 of 47 next tokens equal, answer from tool results 14 of 14
  - live: one question produced three tool calls in one answer (two weather, one multiply) with typed arguments, and a correct final answer from the results; typing a result by hand works too
  - not done: `tool_choice` (forcing or forbidding a call), a grammar that guarantees a well-formed call, images in tool results
- [x] 5.1b Fixes from the code review of 5.1 (10 findings, all fixed; tests in `tests/test-chat.c`, part of `make test`):
  - tool calls: only complete, well-formed calls are returned; text inside a parameter value is never read as structure; calls in an answer that was cut off, or inside the reasoning, are not run
  - control tokens: text from users, tools, tool definitions, reasoning and tool-call arguments is tokenized as plain text inside the template text (`q4e_tokenize_ranges`); the prompts are still identical to llama.cpp's for the 5 test conversations
  - JSON: only real JSON numbers are numbers (`+316...`, `007`, `1.` stay strings)
  - chat tool: tool arguments go to the command through a file (no broken pipe, no deadlock), a failed command is reported to the model as an error, the 16-round limit leaves the conversation consistent, more than 32 calls or non-object arguments in a message are errors
  - `q4e-gen` sizes its cache from the context again (7.40 GiB); it had lost that line in an edit
- [x] 5.2 HTTP server `build/q4e-server MODEL [--host] [--port] [--ctx] [--limit] [--think] [--api-key] [--cors] [--coarse]` (`tools/q4e-server.c`, no dependencies, one request at a time, listens on 127.0.0.1:8080 by default):
  - `GET /health`, `GET /v1/models`, `POST /v1/chat/completions` with messages, tools, `tool_choice` auto/none, stream (with `stream_options.include_usage`), max_tokens, temperature, top_p, top_k, min_p, presence_penalty, seed, stop, `reasoning_effort` / `enable_thinking`
  - answers: content, `reasoning_content`, `tool_calls` with `finish_reason` tool_calls, usage with cached tokens, timings; errors in the OpenAI form
  - the context is kept between requests: a request that continues the last answer evaluates only the new messages (checked: cached tokens equal the previous total, also across a tool round); any other request starts the context again
  - a client that disconnects stops the generation; text is streamed in whole UTF-8 characters; tool call markup is never streamed as text
  - tests: `make test-server MODEL=...` (37 checks over HTTP, all pass) and `tests/test-openai-client.py` with the official openai package 1.58.1 (models, chat, stream, tool round trip: all pass)
  - not done: several requests at once, `tool_choice` required or a named function, JSON mode / response_format, logprobs, the older `/v1/completions` and embeddings endpoints, images; a conversation that is edited or branched re-evaluates from the start (about 22 tok/s)
- [x] 5.3 128K context, measured 2026-12-10 with `build/q4e-gen ref/runs/p-long.txt 200` (2,666-token prompt, 200 generated; `q4e-gen` got `--ctx N`):

  | run | expert cache | prompt tok/s | generation tok/s | hits | read wait | peak resident |
  |---|---|---|---|---|---|---|
  | default context, 10 GB | 7.40 GiB | 22.8 | 18.2 | 94.2% | 11.1 ms | 9.92 GiB |
  | `--ctx 131072`, 10 GB | 4.50 GiB | 14.5 | 14.8 | 86.3% | 23.5 ms | 8.86 GiB |
  | `--ctx 131072 --limit 13` | 7.50 GiB | 23.0 | 16.3 | 94.4% | 10.9 ms | 11.59 GiB |
  | default context, `--limit 5` | 2.40 GiB | 15.1 | 11.3 | 72.7% | 41.1 ms | 4.91 GiB |

  - `--limit 13` gives 128K the same cache and hit rate as the default, but it is above the 10 GB cap
  - generation at 128K with 13 GB is still 6 ms/token slower than the default with the same read wait, so something in compute grows with `n_ctx`, not with the tokens used; not investigated (one run each, so part may be noise)
  - not measured: a context actually filled toward 128K (about 100 minutes of prompt); resident memory grows as the attention cache fills, up to the reserve of about 3 GiB
- [x] 5.4 Server progress and stopping (2026-12-10): the prompt is evaluated in slices of 256 tokens with a line per slice (`prompt 2048/6042 (33%), 21.8 tok/s, about 3m04s left`) and a `request:` line on arrival; between slices it stops when the client leaves or on Ctrl-C (before, Ctrl-C was ignored until the request finished). Ctrl-C during an answer sends the partial answer and exits. Checked: progress lines on a 784-token prompt, client leaving at 512/2721, Ctrl-C at 512/2721 (exit 6 s later, client gets 503 `shutting_down`), `make test-server` all pass; slicing did not change prompt speed (23.4 tok/s).
- [x] 5.5 No client timeouts on long prompts (2026-12-10): pi (openai JS SDK) gave up with "Request timed out ... aborted (20)" when the response headers took over 10 minutes, and the server sent them only after the whole prompt. A streamed reply now sends its headers before the prompt is evaluated and an SSE comment (`: keepalive`) after every 256-token slice; errors after that point (evaluation failed, Ctrl-C) come as a `data: {"error":...}` event. Checked: a 2,724-token prompt (120 s) through pi's own openai 7.59.0 SDK with a 20 s timeout completes; `make test-server` and `tests/test-openai-client.py` pass. Non-streamed requests still wait for the whole prompt.
- [x] 5.6 Prefix snapshots (2026-12-10): `q4e_ctx_write` / `q4e_ctx_read` save and restore the whole sequence state (tokens, logits, Gated DeltaNet states, conv and Engram histories, attention and indexer caches up to n_past); a state from another model shape or input mode is refused. The server saves one while reading a long prompt at each message start at least 512 tokens after the last (and every 2,048 tokens inside one message), in `~/.cache/q4e-engine/snapshots` (`--snapshots DIR`, `--snapshot-gb N`, default 4 GB, least recently used deleted first, 0 turns it off), and a request that starts with the same tokens resumes from the longest one.
  - `build/test-snapshot MODEL ref/runs/p-long.txt`: resumed after 803 of 1,200 tokens, the logits equal bit for bit; a damaged file is refused. `make test-server` has three snapshot checks (saved, resumed by a new conversation, same answer); all pass.
  - a pi-sized start, 5,430 tokens: first request 269 s (snapshots at 2,048, 4,096 and 5,411 tokens: 110, 157 and 186 MiB, 0.1 s each to write); a new conversation with the same system message resumed 5,411 tokens in 0.1 s and evaluated 18: **2 s** in all.
  - review fixes: the state file ends with a checksum of everything and the magic, nothing may follow, and the `exact` flag is in its header (a flipped bit in the middle, data after the end and a damaged header are each refused in `build/test-snapshot`); the model id covers the name, size and modification time of both GGUF files; the size limit never deletes the snapshot just written; half-written `.tmp` files are removed at start and unusable files count against the limit and go first; at most 3 snapshots per request, and only of prompts rendered whole (not the tail of a continued conversation); a name collision replaces the old index entry
  - re-measured with `--snapshot-gb 0.3`: the 2,048- and 4,096-token snapshots were evicted, the newest kept, the next conversation resumed 5,411 tokens (272 s, then 2 s); peak resident 9.89 GiB (`/usr/bin/time -l`: 10,615,152,608 bytes), under the cap
  - fix: in a real pi cold run (6,154 tokens) the cap of 3 went to 1,266, 3,314 and 5,362, and the start of the user message (about 6,134, the end of pi's system prompt and tools) was not saved, so a new session would read about 780 tokens again. The save points are now chosen before the prompt is read: the start of the final message (the message start before the answer header) always, plus at most 3 earlier message starts or 2,048-token points. A 7,241-token system message with 6 tools: first request 290 s (snapshots at 2,048, 4,096, 6,144 and 7,219 tokens), a new conversation resumed 7,219 tokens and took **1.5 s**; `make test-server` all pass


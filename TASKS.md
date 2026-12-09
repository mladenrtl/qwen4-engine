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
- [ ] 1.6 Optional: start the reads of missing experts and compute the cached experts and the shared expert meanwhile (estimated gain up to about 3 ms per token)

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
- [ ] 4.1b More prompts of different kinds (code, other languages, multi-turn) against llama.cpp
- [ ] 4.2 Optional Metal path for the dense layers, sharing the wired slab without copy

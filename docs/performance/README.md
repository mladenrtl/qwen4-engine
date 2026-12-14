# Performance and measurements

What each change did to speed, memory and accuracy, and how it was measured. One file per change in
[`entries/`](entries/); the test suites and their latest results in [`tests.md`](tests.md). `TASKS.md` stays the
task list; the numbers here are taken from it and from the runs of each change.

Machine: MacBook Pro M3 Pro (6 P-cores, 18-core GPU), unified memory, internal SSD. Model:
Qwen4-35B-A3B, UD-Q4_K_S unless an entry says UD-IQ4_XS. Hard cap: 10 GB for the whole process.

## Timeline

Prompt: `build/q4e-gen $M/...-00001-of-00002.gguf ref/runs/p-long.txt N` (2,666 tokens, cold expert cache) unless
noted. Generation: the same run, greedy. Peak: resident memory of the process. Accuracy: next token equal to
llama.cpp Metal and mean KL of the next-token distribution, from `build/test-forward ... ref/runs/long-logits.bin`
(`--gap 100`: 26 positions; `--batch`: 133 positions).

| date | change | entry | prompt tok/s | generation tok/s | peak | accuracy vs llama.cpp |
|---|---|---|---|---|---|---|
| 2026-12-09 | llama.cpp baseline (Metal, experts on CPU via mmap, 8K context) | [baseline](entries/2026-12-09-baseline.md) | 9.7 (25 tokens) | 12.3 | 17.6 GB | reference |
| 2026-12-09 | first forward pass, one token at a time | [baseline](entries/2026-12-09-baseline.md) | 14.5 | 15.3 | 9.23 GiB | exact mode within 5e-4 |
| 2026-12-09 | batched prompts (32-token chunks), 15-bit single-pass kernels | [cpu-batching](entries/2026-12-09-cpu-batching.md) | 23-25 | 18.6 | 9.47 GiB | `--batch` 118-120 of 133, KL 0.12 |
| 2026-12-10 | cache sized from the context (7.40 GiB) | [cache-tuning](entries/2026-12-10-cache-tuning.md) | 22.8 | 19.5-20.0 | 9.88-9.91 GiB | unchanged |
| 2026-12-10 | expert reads overlap compute | [read-overlap](entries/2026-12-10-read-overlap.md) | 27.0-27.8 | 19.8-20.3 | 9.95 GiB | bit-identical output |
| 2026-12-11 | GPU stage 1-2: dense products on the GPU, 512-token chunks | [gpu-stage-1-2](entries/2026-12-11-gpu-stage-1-2.md) | 47.1-47.5 | 17.9-18.3 | 9.84 GiB | `--gap 100` 25 of 26, KL 0.093 |
| 2026-12-11 | GPU stage 3a: stream mode in the expert cache | [gpu-stage-3](entries/2026-12-11-gpu-stage-3.md) | 51.4-54.8 | 17.8-18.3 | 9.82-9.84 GiB | bit-identical to stage 2 |
| 2026-12-11 | GPU stage 3b: experts on the GPU | [gpu-stage-3](entries/2026-12-11-gpu-stage-3.md) | 84.6 | 18.4 | 9.86 GiB | `--gap 100` 25 of 26, KL 0.073; `--batch` 123 of 133, KL 0.108 |
| 2026-12-11 | 4a: read the next layer's experts ahead | [4a-read-ahead](entries/2026-12-11-4a-read-ahead.md) | 87.7-101.3 (busy machine) | 11-16 (busy) | 9.86 GiB | identical output |
| 2026-12-11 | 4b: Q6_K on the GPU, hyper-connection loops threaded | [4b-hyper-connections](entries/2026-12-11-4b-hyper-connections.md) | 109-117 | not measured | not measured | identical output |
| 2026-12-11 | 4c: DeltaNet recurrence on the GPU | [4c-deltanet](entries/2026-12-11-4c-deltanet.md) | 117.3-117.5 | not measured | not measured | `--gap 100` KL 0.039; `--batch` 120 of 133, KL 0.116 |
| 2026-12-11 | 4c: prompt chunk 512 -> 1,024 | [4c-chunk-size](entries/2026-12-11-4c-chunk-size.md) | 163.5 (2026-12-12 profile) | 17.2 (-4%) | 9.68-9.74 GiB | `--gap 100` KL 0.039 |
| 2026-12-12 | 4d: attention on the GPU | [4d-attention](entries/2026-12-12-4d-attention.md) | 186-216 | 17.2 (profile; unchanged) | 9.68 GiB | `--gap 100` 24 of 26, KL 0.068; `--batch` 119 of 133, KL 0.129 |
| 2026-12-12 | 4.4 step 2a: one-token experts and hyper-connections on all threads | [4.4-one-token-threads](entries/2026-12-12-4.4-one-token-threads.md) | 205-208 (unchanged) | **17.3-18.9** (was 16.9-17.1) | 9.68 GiB | identical output |
| 2026-12-13 | 5.7: server context 8,192 -> 40,960 by default | [server-ctx-40960](entries/2026-12-13-server-ctx-40960.md) | 187-199 (unchanged) | 17.0-17.6 (about 3 ms more SSD wait than at 8,192) | 9.65 GiB | unchanged (same kernels) |
| 2026-12-13 | 4.6: keep the experts of a long chunk's last 64 tokens | [4.6-keep-tail-experts](entries/2026-12-13-4.6-keep-tail-experts.md) | 195-210 (unchanged) | **17.4-18.3** at `--ctx 40960` (was 15.7-16.6); misses 37.2 -> 33.6 | 9.65-9.68 GiB | identical output |

Measurements without an engine change: [numbers refresh 2026-12-13](entries/2026-12-13-numbers-refresh.md) (UD-Q4_K_S prompt 191-203, generation 17-18 tok/s; UD-IQ4_XS 194-217 and 19.5-20.6; peak 9.65-9.68 GiB). [UD-IQ4_XS against llama.cpp](entries/2026-12-13-iq4xs-accuracy.md) (no bug: `--gap 100` 23 of 26, KL 0.113, closer to llama.cpp Metal than llama.cpp CPU is, 21 of 26, 0.242). [4.4 step 1, GPU for generation?](entries/2026-12-12-4.4-gpu-generation-check.md) (no: the CPU already reads at 124 GB/s, the GPU at 128).
[4.4 step 2b, guessing missing experts](entries/2026-12-12-4.4-expert-guess.md) (previous tokens: never; next layer's router, top 8: 42% of misses, 2.6 times the reads; a prototype that read the guesses ahead saved 1.5-2.5 ms of wait at about 1 ms cost and was rejected).
[4.4 step 3, one-token dense products](entries/2026-12-13-4.4-dense-profile.md) (24.2 ms per token at 101 GB/s overall, every shape 83-110 GB/s; at most 4.6 ms left, realistically 1.5-2).

Serving with pi (server and agent end to end): [2026-12-12 pi context test](entries/2026-12-12-pi-context-test.md); [2026-12-13 with a 40,960 context](entries/2026-12-13-pi-context-40960.md) (the cut-off answer now completes, 2,610 tokens at 32.4K; same 9.65 GiB peak; two big files in one step still overflow). [2026-12-14 session profile](entries/2026-12-14-pi-session-profile.md) (three agent steps, 171 s: reading tool output 69%, generating 27%, pi and tools 4%).
pi-sized first request (7,241 tokens, 6 tools, `--ctx 32768`): CPU path 290 s, stage 2 168 s, 3a 138 s, 3b 88 s,
4c chunk 1,024 **49 s**; a new conversation resumes from a snapshot in 0.1-1.5 s.

## How to measure

- **Alternate builds.** Build the old commit in a separate worktree (`git worktree add --detach DIR COMMIT`,
  `make -C DIR build/q4e-gen`) and run old and new in turn, 2-3 rounds with 20 s pauses. Absolute numbers move
  with the machine's load from hour to hour; only the alternating comparison counts.
- **Check the machine first.** `uptime` (load average) and `sysctl vm.swapusage`. Note them in the entry. On
  2026-12-12 the machine swapped heavily (6.3 of 7 GB) and runs of an unchanged binary fell from 170 to 3 tok/s.
- **Profile per phase:** `build/q4e-gen MODEL ref/runs/p-long.txt 200 --profile` prints ms per token for every phase
  of the prompt and of generation (`q4e_ctx_profile`).
- **Peak memory:** `/usr/bin/time -l <command>` (maximum resident set size). Check it after any change to the cache,
  the context or buffers; the 10 GB cap is hard.
- **Accuracy against llama.cpp** after any forward-pass change: `build/test-forward MODEL ref/runs/long-logits.bin
  --gap 100` and `--batch`, plus `ref/runs/short-metal.bin --layers`. Rebuild the test first: plain `make` does not
  rebuild `build/test-*`, and an old binary gives the old numbers.
- **Noise.** `--gap 100` compares 26 positions, so its mean KL moves between about 0.04 and 0.07 from harmless
  numeric changes; llama.cpp's own CPU and Metal backends differ by KL 0.39. To tell a GPU bug from noise, run the
  GPU and CPU versions of the same step on the same real data and compare per layer (entry 4d).
- **Same text out.** `q4e-gen ... --save-tokens FILE` writes prompt and generated tokens; a change that should not
  alter the numbers must give the same file (`cmp`).

## Writing an entry

Copy [`entries/TEMPLATE.md`](entries/TEMPLATE.md) to `entries/YYYY-MM-DD-<short-name>.md`, fill it in, and add a
row to the timeline above. Keep the before and after numbers from the same alternating runs, and say what was not
measured.

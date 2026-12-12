# 4d: attention on the GPU

- **Date:** 2026-12-12
- **Commit:** ac97e5a
- **Task:** 4.3 stage 4d
- **Model:** UD-Q4_K_S
- **Machine state:** morning load average 3.8-4.4; afternoon heavy swapping (6.3 of 7 GB used)

## What changed

The attention of chunks of 16 tokens or more runs on the GPU (`q4e_attn_256` in `src/metal/kernels.metal`,
`q4e_metal_attn` in `src/metal.m`, called from `layer_attn` in `src/forward.c`):
- one threadgroup per (token, key head); the 8 query heads of the key head are the 8 rows of 8 x 8 matrix tiles;
- keys and values in tiles of 16, gathered by position (all positions up to the token, or the token's selection
  of the sparse attention); the softmax kept online (running maximum and sum per head, in float);
- queries (scaled by 1/16) and the softmax weights rounded to half, as in llama.cpp's Metal flash attention.

The caches of all attention layers are one block shared with the GPU (`kv_block`), the selection rows and counts
too (`c->sel`, `c->n_sel`); the context's shared-buffer limit went from 16 to 24.

## How it was measured

`q4e-gen ref/runs/p-long.txt`, 4c build (from a worktree of 705171c) and 4d build alternating; `--profile` runs;
`test-metal --bench` for the kernel alone.

## Results

| | 4c | 4d |
|---|---|---|
| attention core, prompt | 1.38 ms per token | **0.18 ms per token** |
| prompt tok/s (alternating) | 168.3 / 165.4 / 165.7; later 171.7 | **202.8 / 204.5 / 185.5**; later 215.6 (+20-26%) |
| generation tok/s | 15.6-16.6 (same runs) | 15.5-15.9 (one token runs on the CPU, unchanged) |
| peak resident | 10,392,911,872 bytes | 10,396,057,600 bytes (+3 MB, 9.68 GiB) |
| kernel, 1,024 tokens after 1,024 | | 16-18 ms per layer (32-key tiles: 20-22) |

Profile after 4d, ms per token (5.13 in all): expert SSD wait 1.37, shared expert 0.93, hyper-connections about 0.8,
attention core 0.18.

## Accuracy

- `test-metal`, 7 cases against double precision (1 to 1,024 tokens, positions 0 to 2,500, every other token reading
  a selection, sharp and flat softmaxes): error 3.5e-4 to 6.9e-4, 4.0e-3 with scores up to about 100.
- On real data (a temporary check running GPU and CPU attention on the same chunks of `p-long.txt`, all 10 layers,
  dense and sparse): relative error 6e-5 to 1.7e-4 per layer, at most 3.3e-4 for a token, no growth from the first
  to the last layer. That rules out a bug.
- Against llama.cpp: `--gap 100` 24 of 26, KL 0.068 (4c: 25 of 26, 0.039; 4b: 0.073); `--batch` 119 of 133, KL 0.129,
  max 3.18 (4c: 120, 0.116; CPU: 119, 0.122): within the noise between implementations.
- Generated text first differs from 4c at token 45 of 100; each build repeats itself exactly.

## Tests

`make test`, `make test-snapshot`, `make test-server` pass; `test-metal` and a `q4e-gen` long prompt clean under
`MTL_DEBUG_LAYER=1 MTL_SHADER_VALIDATION=1`.

## Notes

- Tiles of 32 keys used 22.8 KB of threadgroup memory; Metal shader validation counts it twice (45,696 bytes) and
  rejects it against the 32 KB limit, although the kernel ran correctly without validation. Tiles of 16 use 14 KB
  and were faster.
- Plain `make` does not rebuild `build/test-forward`: the first runs used the old binary and gave 4c's numbers to
  five digits.
- A second alternating round during heavy swapping dropped to 18 and 3 tok/s in both builds and is not counted.

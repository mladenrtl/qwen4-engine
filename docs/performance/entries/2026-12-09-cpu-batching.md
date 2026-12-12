# Batched prompts and single-pass 15-bit kernels (CPU)

- **Date:** 2026-12-09
- **Commit:** 29642aa (initial commit)
- **Task:** 3.7a, 3.7b, 3.3c
- **Model:** UD-Q4_K_S

## What changed

- 3.7a: `q4e_matmul` decodes a weight row once for up to 32 inputs; `q4e_eval_batch` runs prompts in chunks of 32
  tokens layer by layer, experts grouped per chunk, logits only for the last token.
- 3.7b: `dot2_*` kernels in `src/kernels.c` unpack weights once and sum the value and rest parts of the 15-bit
  input separately.
- 3.3c: the attention cache in 16-bit floats (about 24 KB of state per token instead of 47).

## Results

| | before | after |
|---|---|---|
| prompt, 2,666 tokens | 14.5 tok/s (one at a time) | 23-25 tok/s |
| generation, 400 tokens | 16.5 tok/s (two-pass 15-bit) | 18.6 tok/s (21.0 with 8-bit inputs) |
| kernels per core, G weights/s | Q4_K 22, Q8_0 16, IQ4_XS 25, Q6_K 14 | Q4_K 30, Q8_0 32, IQ4_XS 39, Q6_K 24 |
| chat on a 2,569-token document | | prompt 22.1, answer 17.9 tok/s, peak 9.47 GiB |

## Accuracy

Against llama.cpp Metal over 133 positions: 118-120 next tokens equal, mean KL 0.12-0.25 (driven by one or two
outlier positions), unchanged within run-to-run noise. 16-bit cache: 119 of 133, KL 0.12. Short-prompt residual
error 2.7e-4 mean.

## Notes

- Contexts up to about 40,000 tokens fit after the 16-bit cache (49,152 does not).
- 4.2b (2026-12-10) tried 64- and 128-token CPU chunks: 21.2 and 22.2 tok/s against 23.1 for 32, because the SSD
  wait grows (10.5 -> 13.6 -> 14.7 ms per token); 32 stayed.

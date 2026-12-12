# 4b: Q6_K on the GPU, hyper-connection loops on all threads

- **Date:** 2026-12-11
- **Commit:** 9da8ea5
- **Task:** 4.3 stage 4b
- **Model:** UD-Q4_K_S and UD-IQ4_XS
- **Machine state:** quieter (virtual machine at 4-9%)

## What changed

- A Q6_K GPU kernel (ggml's decoder; `q4e_mm_q6_K`, `q4e_mm_id_q6_K`), so UD-IQ4_XS's Q6_K `hc_*_up` weights run on
  the GPU in prompts.
- The per-token loops of `hc_mix` (stream norms, gated mix) and `hc_combine` split over the thread pool by token.
  Each token is computed exactly as before; moving them to the GPU was not needed.

## How it was measured

`q4e-gen ref/runs/p-long.txt`, alternating with the 4a build.

## Results

| | 4a | 4b |
|---|---|---|
| prompt, UD-Q4_K_S | 104.1 / 105.3 tok/s | **109.3 / 117.0 tok/s** |
| hyper-connections, UD-Q4_K_S | 2.2 ms per token | 0.8 ms |
| prompt, UD-IQ4_XS | 86.0 / 87.5 tok/s | **111.8 / 126.2 tok/s** |
| hyper-connections, UD-IQ4_XS | 4.9 ms per token | 0.9 ms |

## Accuracy

UD-Q4_K_S: 100 generated tokens identical to 4a. `test-metal` on `output.weight` (Q6_K): error 3.5e-4. UD-IQ4_XS
answers coherently; its accuracy against llama.cpp is not measured (the reference dumps are from UD-Q4_K_S).

## Tests

Metal validation clean; `make test`, `make test-snapshot`, `make test-server` pass.

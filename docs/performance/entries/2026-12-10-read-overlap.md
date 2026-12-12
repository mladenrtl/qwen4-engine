# Expert reads overlap compute

- **Date:** 2026-12-10
- **Commit:** 804e0da
- **Task:** 1.6
- **Model:** UD-Q4_K_S

## What changed

`q4e_cache_start` queues the missing experts and returns at once, `q4e_cache_finish` waits (`q4e_cache_get` is
both). `layer_ffn` computes the cached experts and the shared expert in between, then the experts just read.
`read_ns` now counts only the time spent waiting.

## How it was measured

`q4e-gen ref/runs/p-long.txt` (2,666-token prompt, cold expert cache), old and new build alternating, three rounds;
300 generated tokens.

## Results

| | before | after |
|---|---|---|
| prompt tok/s | 23.8 / 23.4 / 21.3 | 27.0 / 27.1 / 27.8 (**+17%**) |
| prompt SSD wait | 10.0 ms per token | 2.6 ms per token |
| generation tok/s | 19.3-19.4 | 19.8-20.3 |
| generation read wait | 9.4 ms per token | 6.7 ms per token |
| peak (test-forward) | | 9.95 GiB, no new buffers |

## Accuracy

Results bit for bit the same (each expert writes its own output and the sums keep their order); 100 generated
tokens identical; `test-forward short-metal.bin` 4 of 4, KL 0.

## Tests

`make test`, `make test-server` pass.

## Profile before the GPU work (task 4.2a, 72bc254), ms per token

| phase | prompt | generation | prompt at `--limit 5` |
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

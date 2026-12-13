# Numbers refresh after tasks 4.4, 5.7 and 4.1c

- **Date:** 2026-12-13
- **Commit:** 454d8c4 (no code change)
- **Task:** 4.5
- **Model:** UD-Q4_K_S and UD-IQ4_XS
- **Machine state:** load average 2.8-6.9, swap 8.8-8.9 of 10 GB used (busy: generation varies between runs)

## Why

README.md and CLAUDE.md still showed numbers from before stage 4 (prompts at 77-85 tok/s in 512-token chunks).

## How it was measured

`q4e-gen ref/runs/p-long.txt 200` (2,666-token prompt, then 200 generated tokens). For both models: the GPU path at
`--ctx 8192` and `--ctx 40960`, two rounds each, plus one run with `--no-gpu`. For UD-Q4_K_S also `--limit 5`, with
and without the GPU. Peak resident memory comes from `/usr/bin/time -l`.

## Results

| model | setting | expert cache | prompt tok/s | generation tok/s | misses per token | peak resident |
|---|---|---|---|---|---|---|
| UD-Q4_K_S | GPU, `--ctx 8192` | 6.68 GiB | 201.9 / 202.8 | 18.2 / 14.8* | 30.9 | 10,391,846,912 bytes (9.68 GiB) |
| UD-Q4_K_S | GPU, `--ctx 40960` | 5.93 GiB | 190.9 / 197.6 | 17.4 / 17.6 | 37.2 | 10,364,633,088 bytes (9.65 GiB) |
| UD-Q4_K_S | `--no-gpu`, `--ctx 8192` | 7.31 GiB | 28.2 | 18.1 | 19.1 | 10,648,485,888 bytes (9.92 GiB) |
| UD-IQ4_XS | GPU, `--ctx 8192` | 6.99 GiB | 216.2 / 216.6 | 19.5 / 20.6 | 23.7 | 10,392,109,056 bytes (9.68 GiB) |
| UD-IQ4_XS | GPU, `--ctx 40960` | 6.23 GiB | 193.6 / 216.6 | 19.8 / 20.4 | 28.0 | 10,362,814,464 bytes (9.65 GiB) |
| UD-IQ4_XS | `--no-gpu`, `--ctx 8192` | 7.61 GiB | 31.5 | 22.4 | 16.7 | 10,649,452,544 bytes (9.92 GiB) |
| UD-Q4_K_S | GPU, `--limit 5` | 1.68 GiB | 169.8 | 9.7 | 123.3 | 5,022,629,888 bytes (4.68 GiB) |
| UD-Q4_K_S | `--no-gpu`, `--limit 5` | 2.31 GiB | 15.5 | 12.0 | 89.8 | 5,281,267,712 bytes (4.92 GiB) |

\* load average 6.6 during this run.

## Notes

- UD-IQ4_XS is about 10-15% faster in generation. Its experts are smaller, so more of them fit in the cache.
- The `--no-gpu` builds have the largest cache (no GPU buffers), so their generation is as fast as or faster than the
  GPU path's. At `--limit 5` the difference is largest, because the cache is small: 12.0 against 9.7 tok/s.
- Task 4.2 is closed with this entry; README.md and CLAUDE.md carry these numbers.

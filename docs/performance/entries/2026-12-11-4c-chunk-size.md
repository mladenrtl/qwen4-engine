# 4c: prompt chunk size 512 -> 1,024 (run-time setting)

- **Date:** 2026-12-11 (profile 2026-12-12)
- **Commit:** 04f0e14
- **Task:** 4.3 stage 4c chunk size
- **Model:** UD-Q4_K_S (UD-IQ4_XS partly)

## What changed

Prompts were bound by SSD reads per chunk, so a larger chunk reads each expert for more tokens. The chunk is now a
run-time setting, `q4e_params.gpu_chunk` (`--chunk N` in q4e-gen, q4e-chat and q4e-server, 64 to 2,048; 640 KiB of
reserve per token of it), default **1,024**.

## How it was measured

Builds with 512, 1,024 and 2,048-token chunks, alternating, on a 5,332-token prompt (`--ctx 8192`); generation 300
tokens, alternating.

## Results

| chunk | 512 | 1,024 | 2,048 |
|---|---|---|---|
| prompt, UD-Q4_K_S | 109-115 tok/s | 140-150 tok/s | 180-186 tok/s |
| prompt, UD-IQ4_XS | 121-125 tok/s | 148-154 tok/s | not measured |
| SSD wait | 2.5 ms per token | 0.9 ms | 0.1 ms |
| expert cache | 7.00 GiB | 6.68 GiB | 6.06 GiB |
| peak | 9.85 GiB | 9.74 GiB | 9.50 GiB |
| generation | 17.8-18.9 tok/s | 16.9-18.3 tok/s | 15.4-17.2 tok/s |
| generation hits | 94.0% | 92.8% | 91.6% |

Default 1,024: prompts +29%, generation -4%. Checks with the default: `--chunk 512 / default / 2048` 113 / 138 / 186
tok/s on the 5,332-token prompt; `--limit 5` 135 tok/s at 4.73 GiB peak (1.68 GiB cache); pi-sized server check
(7,241 tokens, `--ctx 32768`, 6.12 GiB cache): **147.7 tok/s, 49 s** (4b: 88 s), resume 0.9 s.

## Profile after 4c (2026-12-12, `p-long.txt 200 --profile`, load average 4.7, one run)

Prompt **163.5 tok/s** (6.12 ms per token, hits 97.8%), generation **17.2 tok/s** (58.3 ms, hits 91.7%, 26.6 misses
per token), cache 6.78 GiB, peak 9.68 GiB.

| phase, ms per token | prompt | generation |
|---|---|---|
| attention core | **1.38** (23%) | 3.0 |
| expert SSD wait | 1.09 (18%) | 11.2 |
| shared expert | 0.88 (14%) | 1.9 |
| hyper-connections | 0.77 (13%) | 6.2 |
| DeltaNet projections | 0.48 | 10.7 |
| Engram rows + conv | 0.44 | |
| DeltaNet recurrence | 0.38 | 1.75 |
| attention projections | 0.27 | 3.1 |
| expert compute | 0.15 | 12.6 |
| router | 0.13 | |
| sparse block selection | 0.11 | |
| output head | | 4.4 |

## Accuracy

`test-forward --gap 100` 25 of 26, KL 0.039.

## Tests

`make test`, `make test-snapshot`, `make test-server` pass.

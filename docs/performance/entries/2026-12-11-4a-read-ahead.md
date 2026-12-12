# 4a: read the next layer's experts ahead from the SSD

- **Date:** 2026-12-11
- **Commit:** 1c258fb
- **Task:** 4.3 stage 4a
- **Model:** UD-Q4_K_S
- **Machine state:** busy: a virtual machine at 100% CPU and 5.6 GB, Chrome at 67%, load average 16

## What changed

`q4e_cache_prefetch(layer)` starts reading every expert of a layer that is not cached (stream slots, never
evicting residents, stopping when the ring is full). For chunks of 128 tokens or more the forward pass prefetches
layer L + 1 as soon as layer L's experts are done. `q4e_cache_start` marks all hits of a request before taking slots
for its misses.

## How it was measured

`q4e-gen ref/runs/p-long.txt`, stage 3 and 4a builds alternating, three rounds, 20 s pauses.

## Results

| | stage 3 | 4a |
|---|---|---|
| prompt tok/s | 78.4 / 83.3 / 85.1 | **87.7 / 101.3 / 100.6** (about +17%) |
| prompt SSD wait | 3.0 ms per token | 0.5 ms per token |
| prompt expert hits (prefetched counted as hits) | | 89.5% |
| `--limit 5` prompt | 70.4 tok/s | 80.5 tok/s, peak 4.85 GiB |
| peak | | 9.86 GiB |

Generation swung between 11 and 16 tok/s in both builds (busy machine); the pi-sized server check gave 70.6 tok/s
(stage 3 on a quieter machine: 82.2). Only the alternating comparison is meaningful.

## Accuracy

100 generated tokens identical to stage 3.

## Tests

`make test`, `make test-snapshot` (with the read-error check), `make test-server` pass.

## Notes

Prefetch reads about 15% of experts the next layer does not use; the CPU phases run somewhat slower while the reads
run (read threads compete with them), which the alternating runs include.

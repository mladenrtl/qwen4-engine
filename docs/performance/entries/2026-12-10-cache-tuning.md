# Expert cache tuning: size from the context, no slots for the MTP layer

- **Date:** 2026-12-10
- **Commit:** part of 4adfcde .. 8f45353 (cache changes in `src/model.c`, `src/cache.c`)
- **Task:** 1.5, 3.6, 5.3
- **Model:** UD-Q4_K_S

## What changed

- The runtime reserve follows the requested context (`q4e_reserve_for_ctx`: 24 KB per token + 200 MiB) instead of
  a fixed 1 GiB, so at the default context the cache grows from 6.69 to 7.40 GiB.
- The MTP layer gets no cache slots (it is never used).
- Eviction rule kept: `build/trace-replay` over two traces showed clock and LRU within 1 point at every size; a
  use-count rule cut misses 8% on one trace and added 13% on the other.

## Results

| | before | after |
|---|---|---|
| hits, 400-token generation | 91.9% | 94.7% |
| misses per token | 25.9 | 17.1 |
| read wait | 13.1 ms | about 10.3 ms |
| generation | 18.6-19.4 tok/s | 19.5-20.0 tok/s |
| peak, contexts 8,192-40,000 | | 9.88-9.91 GiB |

Honest note: at the old cache size the new build also gave 20.3 misses and 20.2 tok/s, so most of the speed is
run-to-run noise; the larger cache mainly lowers the read wait.

## Cache size against context (task 5.3, `q4e-gen ref/runs/p-long.txt 200`)

| run | expert cache | prompt tok/s | generation tok/s | hits | read wait | peak |
|---|---|---|---|---|---|---|
| default context, 10 GB | 7.40 GiB | 22.8 | 18.2 | 94.2% | 11.1 ms | 9.92 GiB |
| `--ctx 131072`, 10 GB | 4.50 GiB | 14.5 | 14.8 | 86.3% | 23.5 ms | 8.86 GiB |
| `--ctx 131072 --limit 13` | 7.50 GiB | 23.0 | 16.3 | 94.4% | 10.9 ms | 11.59 GiB |
| default context, `--limit 5` | 2.40 GiB | 15.1 | 11.3 | 72.7% | 41.1 ms | 4.91 GiB |

Trace replay (task 3.6): hits by cache size 4 GiB 83-84%, 6.5 GiB 91.2-91.5% (best possible 95.9-96.4%), 8 GiB 94%,
10 GiB 97%, 12 GiB 98-99%. Size matters, the rule does not.

## Notes

- Generation at 128K with 13 GB is still 6 ms per token slower than the default with the same read wait;
  something in compute grows with `n_ctx`; not investigated.
- Not measured: a context actually filled toward 128K.

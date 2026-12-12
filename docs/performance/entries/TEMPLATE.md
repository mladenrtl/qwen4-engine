# <change, in a few words>

- **Date:** YYYY-MM-DD
- **Commit:** <hash, or "uncommitted">
- **Task:** <TASKS.md number>
- **Model:** UD-Q4_K_S / UD-IQ4_XS
- **Machine state:** load average <n>, swap <used of total>

## What changed

<what was done and why; the files and functions>

## How it was measured

<commands, prompt, builds compared, number of rounds>

## Results

| | before | after |
|---|---|---|
| prompt tok/s | | |
| generation tok/s | | |
| peak resident | | |
| <phase from --profile>, ms per token | | |

## Accuracy

<test-forward --gap 100 / --batch, same-text check, per-layer check if the numbers change>

## Tests

<make test, make test-snapshot, make test-server, Metal validation: pass / fail with output>

## Notes

<findings on the way, what was not measured, open questions>

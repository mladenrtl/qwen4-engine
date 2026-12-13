# UD-IQ4_XS against llama.cpp

- **Date:** 2026-12-13
- **Commit:** ff19015 (no code change)
- **Task:** 4.1c
- **Model:** UD-IQ4_XS (the model the pi server runs); UD-Q4_K_S for comparison
- **Machine state:** load average 3-6.6, swap 5.9 of 7 GB used

## Why

Every comparison with llama.cpp so far used UD-Q4_K_S. UD-IQ4_XS uses other kernels for most of its weights (IQ4_XS
on the CPU and the GPU, Q6_K for the hyper-connection up products). Its accuracy had never been checked.

## How it was measured

New llama.cpp reference dumps from UD-IQ4_XS (`build/ref-dump`, one token at a time):

```
ref-dump $X ref/runs/iq4xs-short-metal.bin -f ref/runs/p-short.txt -ngl 99 -t 0,1,2,-1
ref-dump $X ref/runs/iq4xs-long-logits.bin -f ref/runs/p-long.txt -ngl 99 -t every:20 -o result_output
ref-dump $X ref/runs/iq4xs-long-logits-cpu.bin -f ref/runs/p-long.txt -ngl 0 -t every:20 -o result_output
```

Then `build/test-forward` on each, with and without the GPU. The yardstick is llama.cpp's CPU backend against its Metal
backend, compared from the dumps with a small script: next token equal, and the KL of the next-token distribution.

## Results

Short prompt, every tensor of every layer: next token equal on 4 of 4, KL 0, on the GPU and the CPU path. The mean
error is about 5e-4 in every layer (`attn_gated` 5.1e-4, logits 8.7e-4), with no layer standing out.

Long prompt (2,666 tokens), against llama.cpp Metal:

| | UD-IQ4_XS, 133 positions | UD-IQ4_XS, `--gap 100` (26) | UD-Q4_K_S, 133 | UD-Q4_K_S, `--gap 100` |
|---|---|---|---|---|
| llama.cpp CPU backend | 111, KL 0.579 | 21, KL 0.242 | 117, KL 0.387 | 25, KL 0.150 |
| engine, GPU path | **119, KL 0.246** | **23, KL 0.113** | 119, KL 0.129 | 24, KL 0.068 |
| engine, CPU path | | 23, KL 0.109 | | (earlier: 23, 0.106) |

The UD-IQ4_XS `--batch` maximum is 6.3 nats. Its two largest positions add about 0.08 to the mean.

## Meaning

No IQ4_XS bug. The engine is closer to llama.cpp Metal than llama.cpp's own CPU backend is, on both models. The GPU and
CPU paths miss the same positions. UD-IQ4_XS is noisier on long prompts in every implementation, because its weights
are coarser.

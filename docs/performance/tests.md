# Tests and checks

What each test checks, how to run it, and its latest result. `M=<folder with the GGUF files>`,
`F1=$M/Qwen4-35B-A3B-UD-Q4_K_S-00001-of-00002.gguf`, `F2=...-00002-of-00002.gguf`.

Plain `make` builds the library and the tools, not `build/test-*`: build a test by name (`make build/test-forward`)
after a library change, or it runs the old code.

## Unit and kernel tests: `make test MODEL="$F1 $F2"`

| test | what it checks | pass criterion | latest (2026-12-12, 4d) |
|---|---|---|---|
| `test-quant` | scalar decoders of all 9 tensor types against ggml on the real model | bit-exact | pass |
| `test-kernels` | NEON matvec / matmul kernels against the decoders | within 3e-7 | pass |
| `test-metal` | every GPU kernel against an exact product: all weight types, tile edges (1-512 inputs), strides, large inputs (1e6), outliers, zeros, repeat runs give the same bits, 40 rounds of register / free; DeltaNet recurrence against double; attention (7 cases, dense and selections, sharp and flat softmax) against double; experts of two layers in a cache-like slab | products below 1e-3, DeltaNet below 1e-4, attention below 5e-3 | pass: products 2-7e-4, DeltaNet 1.5e-7, attention 3.5e-4 to 4.0e-3, experts 6.1-6.6e-4 |
| `test-tokenizer` | same tokens as llama.cpp on 7 files (about 150,000 tokens), with and without special tokens | identical | pass |
| `test-chat --parser` | tool-call parser: only complete, well-formed calls; no structure read inside values; no calls from cut-off answers or reasoning | all cases | pass |
| `test-chat --inject` | user text is never read as control tokens | all cases | pass |
| `test-chat` cases (`tests/chat/cases.txt`) | 5 conversations render to exactly llama.cpp's tokens (`build/ref-render`) | identical | pass |

`build/test-metal $F1 --bench` adds timings (attention: 1,024 tokens after 1,024 in 16-18 ms per layer).

## Snapshots: `make test-snapshot MODEL=$F1`

A sequence saved and resumed gives the same logits bit for bit; a damaged file, a flipped bit, data after the end
and a damaged header are refused; a read error fails the evaluation and the next evaluation is unaffected; one pass
against a 40-token CPU tail with the GPU (KL 0.00000 since the 16-token threshold). Latest: all pass (2026-12-12).

## Expert cache: `build/test-cache` (in `make test`)

Needs no model: a temporary file with 4 layers of 16 experts of known bytes, read through a cache of 32 slots. Checks
that stream mode reads correctly, that `q4e_cache_keep` moves ring experts of the last layer and nothing that is no
longer cached, and that kept experts are hits with the right data and survive later stream requests. Latest: all pass
(2026-12-13).

## Server: `make test-server MODEL=$F1`

Starts `q4e-server` and runs `tests/test-server.py` (43 checks over HTTP): API keys, the context size in `/v1/models` (the default 40,960),
bad requests, a prompt longer than the context, plain and follow-up answers, usage, context kept or started again, `max_tokens` and stop text,
streaming (role, whole text, usage, finish reason), reasoning kept separate, tool calls and results (also streamed,
never shown as text), `tool_choice` none, control-token text from the user, a client that leaves, snapshot files
cleaned at start, snapshot saved / resumed / same answer, health at the end, and the `max_tokens` limit named in the
server's log line. `tests/test-openai-client.py` runs the official openai package against it. Latest: all pass
(2026-12-13).

## Accuracy against llama.cpp: `build/test-forward`

Reference dumps from `build/ref-dump` (llama.cpp Metal, UD-Q4_K_S; `iq4xs-*` from UD-IQ4_XS, `$X` its first file, commands in [the IQ4_XS entry](entries/2026-12-13-iq4xs-accuracy.md)); `ref/runs/*.bin` are not in git.

| command | what it compares | latest (4d) | earlier |
|---|---|---|---|
| `test-forward $F1 ref/runs/short-metal.bin --layers` | every tensor of 4 tokens, one at a time (CPU) | 4 of 4, KL 0.00000 | same since 3.1 |
| `test-forward $F1 ref/runs/long-logits.bin --gap 100` | 26 positions 100 tokens apart, chunks long enough for the GPU | 24 of 26, KL 0.068 | 4c 0.039, 4b 0.073, 3b 0.073, stage 2 0.093, CPU 0.106 |
| `test-forward $F1 ref/runs/long-logits.bin --batch` | 133 positions, 20-token chunks (GPU from 16 tokens) | 119 of 133, KL 0.129 | 4c 120 / 0.116, 3b 123 / 0.108, CPU 119 / 0.122 |
| `test-forward ... --exact` | CPU, exact inputs | every tensor within 5e-4 | |
| `test-forward $X ref/runs/iq4xs-short-metal.bin --layers` | UD-IQ4_XS: every tensor of 4 tokens | 4 of 4, KL 0.00000 (2026-12-13) | |
| `test-forward $X ref/runs/iq4xs-long-logits.bin --gap 100` | UD-IQ4_XS, 26 positions | 23 of 26, KL 0.113 (CPU path 0.109) (2026-12-13) | llama.cpp CPU vs Metal: 21 of 26, 0.242 |
| `test-forward $X ref/runs/iq4xs-long-logits.bin --batch` | UD-IQ4_XS, 133 positions | 119 of 133, KL 0.246 (2026-12-13) | llama.cpp CPU vs Metal: 111 of 133, 0.579 |

How to read them: llama.cpp's own CPU and Metal backends differ by KL 0.39 on the long prompt (task 3.3b), and
`--gap 100` moves between 0.04 and 0.07 from harmless changes. A difference in early layers is a bug; small
differences in the last layers are noise. When in doubt, compare the GPU and CPU versions of one step on the same
data (entry 4d).

Five more prompt types (task 4.1b, `ref/runs/cases/*.txt`, every 3rd position of a 250-token answer): Python 84 of 84,
Serbian 83 of 84, Chinese 84 of 84, multi-turn with system message 38 of 38, thinking 84 of 84; total 373 of 374.
Tool calling (task 5.1): prompt leading to a call 47 of 47, answer from results 14 of 14.

## Metal validation

After any shader change:

```
MTL_DEBUG_LAYER=1 MTL_SHADER_VALIDATION=1 build/test-metal $F1
MTL_DEBUG_LAYER=1 MTL_SHADER_VALIDATION=1 build/q4e-gen $F1 ref/runs/p-long.txt 20
```

Metal then checks every GPU memory access. Validation counts a kernel's threadgroup memory about twice against the
32 KB limit, so keep kernels near 16 KB or less. Latest: clean (2026-12-12, 4d). AddressSanitizer and UBSan on
test-metal: clean (stage 2).

## Not covered

UD-IQ4_XS accuracy against llama.cpp (the dumps are from UD-Q4_K_S); a real chat longer than 2,750 tokens against
llama.cpp; a context filled toward 128K; images; several requests at once.

# qwen4-engine

[![License: MIT](https://img.shields.io/badge/license-MIT-blue.svg)](LICENSE)
![Platform: macOS on Apple Silicon](https://img.shields.io/badge/platform-macOS%20%7C%20Apple%20Silicon-lightgrey)
![Language: C](https://img.shields.io/badge/language-C-555555)

Runs **Qwen4-35B-A3B** on a MacBook in **under 10 GB of memory**, in plain C with no dependencies.

The model is 32 GB on disk. Only about 3B parameters are active per token, so the engine keeps the dense weights in RAM and reads the 8 experts each token needs from the SSD, through a cache that catches about 90% of them. Long prompts run on the GPU (Metal) in chunks of 1,024 tokens, straight from the same memory; generation runs on the CPU.

| On an M3 Pro, 36 GB | qwen4-engine, UD-Q4_K_S | qwen4-engine, UD-IQ4_XS | llama.cpp, UD-Q4_K_S |
|---|---|---|---|
| Prompt, 2,666 tokens | 191–203 tok/s (GPU), 28 tok/s (`--no-gpu`) | 194–217 tok/s (GPU), 32 tok/s (`--no-gpu`) | 143 tok/s (4,096 tokens) |
| Generation | 17–18 tok/s (18 with `--no-gpu`) | 19.5–20.6 tok/s (22 with `--no-gpu`) | 12.3 tok/s |
| Memory | 9.7 GiB (9.9 with `--no-gpu`) | 9.7 GiB (9.9 with `--no-gpu`) | 17.6–18.1 GB |

Measured 2026-12-13 with `q4e-gen` (2,666-token prompt, then 200 generated tokens), at `--ctx 8192` and `--ctx 40960`, two runs each; the machine was busy (load average 3–7, swap in use), and one generation run at 14.8 tok/s is left out of the ranges. llama.cpp ran with Metal and experts on the CPU through mmap (its prompt test with `llama-bench`, batches of 512). Memory is peak resident memory for the engine and macOS's peak footprint for llama.cpp, as each tool reports it. UD-IQ4_XS has smaller experts, so more of them fit in the cache and generation is faster.

```mermaid
flowchart LR
  subgraph SSD["SSD: GGUF files, 32 GB"]
    E["Experts<br/>256 per layer"]
  end
  subgraph RAM["RAM: under 10 GB"]
    D["Dense weights + buffers<br/>about 2.8 GiB"]
    C["Expert cache<br/>5.9–7.0 GiB at the default budget"]
  end
  E -- "miss: read from SSD" --> C
  C -- "8 experts per token<br/>about 90% cache hits" --> F["Generation<br/>(CPU, NEON)"]
  C -- "long prompts, shared memory" --> G["Prompts in 1,024-token chunks<br/>(GPU, Metal)"]
  D --> F
  D --> G
```

<!-- demo GIF: record with `vhs docs/demo.tape`, then uncomment
![q4e-chat answering in the terminal](docs/demo.gif)
-->

## Requirements

- An Apple Silicon Mac and Apple clang (`xcode-select --install`); the GPU path needs an M1 or later and was measured on an M3 Pro (`make METAL=0` builds without it)
- About 32 GiB free on the SSD for the model
- RAM: tested on 36 GB with the default 10 GB budget, and on 16 GB with `--limit 9` (see [Tuning memory and context](#tuning-memory-and-context))

> [!WARNING]
> Run one engine process at a time: each one locks its whole memory budget.

## Quick start

**1. Download the model.** The engine reads Unsloth's [`UD-Q4_K_S` GGUF](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF/tree/main/UD-Q4_K_S): two files, 21.1 GiB and 10.7 GiB. With the Hugging Face CLI (`brew install hf` or `pip install -U huggingface_hub`):

```sh
hf download unsloth/Qwen4-35B-A3B-GGUF --include "UD-Q4_K_S/*" --local-dir ~/models/Qwen4-35B-A3B-GGUF
```

Pick any folder you like.

> [!NOTE]
> [`UD-IQ4_XS`](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF/tree/main/UD-IQ4_XS) (19.1 GiB and 10.7 GiB) works too and is faster in generation; it was checked against llama.cpp like `UD-Q4_K_S` (task 4.1c in `TASKS.md`). Other quantizations have not been tested.

**2. Build.**

```sh
make
```

**3. Chat.** Point `M` at the first GGUF file; the tools find the second file next to it:

```sh
M=~/models/Qwen4-35B-A3B-GGUF/UD-Q4_K_S/Qwen4-35B-A3B-UD-Q4_K_S-00001-of-00002.gguf   # your download folder

./build/q4e-chat $M                          # type a message per line, empty line to quit
./build/q4e-chat $M -p "Explain B-trees"     # one answer, then exit
./build/q4e-chat $M --think -p "..."         # with reasoning
```

Other options include `-s SYSTEM`, `-n MAX_TOKENS`, `--greedy`, `--ctx N` and `--tools examples/tools.json --tool-cmd examples/tool.sh` (tool calling).

## OpenAI-compatible server

```sh
./build/q4e-server $M --port 18081
```

- Endpoints: `GET /health`, `GET /v1/models` and `POST /v1/chat/completions`, with streaming and tool calls.
- The default port is 8080; the examples here use 18081, the port the pi setup below expects.
- One request at a time.
- The context holds 40,960 tokens by default (`--ctx N`); `/v1/models` reports it as `context_length` and `max_model_len`.
- A request that continues the previous conversation reuses its context. Any other request resumes from the longest saved state with the same beginning.
- `--snapshot-gb N` limits the disk used by saved states (default 4, `0` turns them off).
- `--api-key KEY` requires a key.
- `--no-gpu` keeps prompts on the CPU; the first line the server prints says where prompts run.

```sh
curl -s localhost:18081/v1/chat/completions -H 'Content-Type: application/json' \
  -d '{"messages":[{"role":"user","content":"Hi!"}]}'
```

> [!NOTE]
> Snapshots hold the conversation's tokens (system prompt, messages, tool output) in plain form until the limit pushes them out. Delete `~/.cache/q4e-engine/snapshots` to remove them.

## Using it with pi

[pi](https://github.com/earendil-works/pi) is a coding agent for the terminal. Start the server as above, then add a provider to the `providers` object in `~/.pi/agent/models.json`. The provider name (`my-provider` here) and the model id are yours to choose: the server ignores the model id, and checks the key only when started with `--api-key`.

```json
"my-provider": {
  "baseUrl": "http://localhost:18081/v1",
  "api": "openai-completions",
  "apiKey": "none",
  "models": [{ "id": "qwen4", "contextWindow": 40960 }]
}
```

```sh
pi --provider my-provider --model qwen4 --thinking off
```

> [!TIP]
> The first pi session reads pi's system prompt and tools (about 6,000–7,000 tokens), which takes under a minute on the GPU (a 7,241-token prompt: 49 s, measured before the attention moved to the GPU; 4–5 minutes with `--no-gpu`). The server saves its state after that part, so later sessions with the same start begin in a few seconds, also after a restart. Within a session, each turn only reads the new messages. pi puts project files such as `AGENTS.md` or `CLAUDE.md` into its system prompt, so after editing one, the next session reads the rest of its prompt again.

## Tuning memory and context

### Memory budget (`--limit`)

`--limit GB` sets the memory budget (default 10) for every tool. About 2.9 GiB is fixed (dense weights and buffers, 2.3 GiB with `--no-gpu`), plus the attention cache of the context (24 KB per token of `--ctx`, plus 200 MiB); the rest goes to the expert cache, so a smaller budget means more SSD reads:

| Budget | Expert cache | Prompt | Generation | Peak memory |
|---|---|---|---|---|
| 10 GB (default) | 6.68 GiB | 202–203 tok/s | 18.2 tok/s | 9.7 GiB |
| `--limit 5` | 1.68 GiB | 170 tok/s | 9.7 tok/s | 4.7 GiB |
| 10 GB, `--no-gpu` | 7.31 GiB | 28.2 tok/s | 18.1 tok/s | 9.9 GiB |
| `--limit 5 --no-gpu` | 2.31 GiB | 15.5 tok/s | 12.0 tok/s | 4.9 GiB |

UD-Q4_K_S, `--ctx 8192`, the same benchmark as above (2026-12-13). A small budget hurts prompts much less on the GPU: a 1,024-token chunk uses nearly every expert, so each one read from the SSD serves many tokens. Generation suffers more: at `--limit 5` it reads about 120 experts per token from the SSD.

> [!TIP]
> Use `--limit 9` on a 16 GB Mac. Above it the hit rate still rises, but macOS is left too little memory and speed drops; at 10 GB the expert cache can no longer be locked in memory.

<details>
<summary>Measured on a 16 GB Mac</summary>

M4 MacBook Air with 16 GB, same prompt, greedy sampling, 150 generated tokens (measured before the GPU path existed):

| Setting | Generation | Expert cache hits |
|---|---|---|
| `--limit 7` | 11.2–11.6 tok/s | 83.8% |
| `--limit 8` | 12.6 tok/s | 87.5% |
| `--limit 9` | 13.2–14.4 tok/s (three runs) | 90.3% |
| `--limit 9.5` | 11.2 tok/s | 91.4% |
| `--limit 10` | 10.9 tok/s, cache could not be pinned | 92.3% |

</details>

### Longer context (`--ctx`)

The attention cache takes room from the expert cache (24 KB per token of `--ctx`), so a larger context means more SSD reads. `q4e-chat` defaults to 8,192 tokens and `q4e-server` to 40,960. Peak memory stays the same, because the expert cache shrinks to fit. Rows with a date were measured on the GPU path with the 200-token generation benchmark; the others are older CPU-path numbers:

| Context | Expert cache | Speed |
|---|---|---|
| 4096 | 7.4 GiB | 18–20 tok/s |
| 8192 (`q4e-chat` default) | 6.68 GiB | 16.8–18.2 tok/s generation, 30.9 misses per token (2026-12-13) |
| `--ctx 32768` | 6.7 GiB | not measured |
| 40960 (`q4e-server` default) | 5.93 GiB | 17.0–17.6 tok/s generation, 37.2 misses per token, about 3 ms more SSD wait per token (2026-12-13) |
| `--ctx 65536` | 6.0 GiB | not measured |
| `--ctx 131072` | 4.5 GiB | about 15 tok/s |
| `--ctx 131072 --limit 13` | 7.5 GiB | 23 tok/s prompt, 16 tok/s generation, but 13 GB of memory |

## How it works

`TASKS.md` holds the design decisions and every measurement: the expert cache, the NEON kernels, batched prompts, sparse attention, the checks against llama.cpp, the server and snapshot work, and the GPU path (task 4.2).

The GPU path in short:
- With a GPU, prompts run in chunks of 512 tokens. Every matrix product with 16 or more inputs runs on the GPU, the experts included, straight from the expert cache's memory (no copies).
- During long chunks the cache keeps a fixed set of experts and streams the rest through a few reused slots, because a chunk uses nearly every expert.
- The GPU rounds weights and inputs to half precision, as llama.cpp's Metal backend does; against llama.cpp the GPU path agrees on the next token at 123 of 133 positions of a long prompt (the CPU path: 119).

## Tests

```sh
make test MODEL="$M ${M/00001-of/00002-of}"   # kernels, GPU kernels, tokenizer, chat format
make test-server MODEL=$M                     # server over HTTP
make test-snapshot MODEL=$M                   # a resumed sequence gives the same logits
MTL_DEBUG_LAYER=1 MTL_SHADER_VALIDATION=1 ./build/test-metal $M   # GPU kernels with Metal's memory checks
```

`make` builds the tools; the tests are built by their own targets above (or `make build/test-metal`).

## Acknowledgements

This engine would not exist without [llama.cpp](https://github.com/ggml-org/llama.cpp) and ggml: the model graph, the quantization formats and the tokenizer rules follow them, the GPU matrix kernels are adapted from ggml's Metal kernels, and every result here was checked against llama.cpp output. Thanks also to Qwen for the model and to Unsloth for the GGUF quantizations. See [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md) for what is derived from where.

## License

MIT, see [LICENSE](LICENSE). Parts derived from llama.cpp keep its MIT notice in [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md). The model weights are not included and have their own license.

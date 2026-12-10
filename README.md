# qwen4-engine

[![License: MIT](https://img.shields.io/badge/license-MIT-blue.svg)](LICENSE)
![Platform: macOS on Apple Silicon](https://img.shields.io/badge/platform-macOS%20%7C%20Apple%20Silicon-lightgrey)
![Language: C](https://img.shields.io/badge/language-C-555555)

Runs **Qwen4-35B-A3B** on a MacBook in **under 10 GB of memory**, in plain C with no dependencies.

The model is 32 GB on disk. Only about 3B parameters are active per token, so the engine keeps the dense weights in RAM and reads the 8 experts each token needs from the SSD, through a cache that catches about 94% of them.

| On an M3 Pro, 36 GB | qwen4-engine | llama.cpp |
|---|---|---|
| Generation | 18–20 tok/s | 12.3 tok/s |
| Prompt | 22–25 tok/s | 9.7 tok/s (25-token prompt) |
| Memory | 9.9 GiB | 17.6 GB |

llama.cpp ran with Metal, experts on the CPU through mmap and an 8K context. Memory is peak resident memory for the engine and macOS's peak footprint for llama.cpp, as each tool reports it. The ranges come from several runs; the tables further down show single runs.

```mermaid
flowchart LR
  subgraph SSD["SSD: GGUF files, 32 GB"]
    E["Experts<br/>256 per layer"]
  end
  subgraph RAM["RAM: under 10 GB"]
    D["Dense weights + buffers<br/>about 2.5 GiB"]
    C["Expert cache<br/>7.4 GiB at the default budget"]
  end
  E -- "miss: read from SSD" --> C
  C -- "8 experts per token<br/>about 94% cache hits" --> F["Forward pass<br/>(CPU, NEON)"]
  D --> F
```

<!-- demo GIF: record with `vhs docs/demo.tape`, then uncomment
![q4e-chat answering in the terminal](docs/demo.gif)
-->

## Requirements

- An Apple Silicon Mac and Apple clang (`xcode-select --install`)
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
> Other quantizations of the same model have not been tested.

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
./build/q4e-server $M --port 18081 --ctx 32768
```

- Endpoints: `GET /health`, `GET /v1/models` and `POST /v1/chat/completions`, with streaming and tool calls.
- The default port is 8080; the examples here use 18081, the port the pi setup below expects.
- One request at a time.
- A request that continues the previous conversation reuses its context. Any other request resumes from the longest saved state with the same beginning.
- `--snapshot-gb N` limits the disk used by saved states (default 4, `0` turns them off).
- `--api-key KEY` requires a key.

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
  "models": [{ "id": "qwen4", "contextWindow": 32768 }]
}
```

```sh
pi --provider my-provider --model qwen4 --thinking off
```

> [!TIP]
> The first pi session reads pi's system prompt and tools (about 6,000 tokens), which takes about 4–5 minutes. The server saves its state after that part, so later sessions with the same start begin in a few seconds, also after a restart. Within a session, each turn only reads the new messages.

## Tuning memory and context

### Memory budget (`--limit`)

`--limit GB` sets the memory budget (default 10) for every tool. About 2.5 GiB is fixed (dense weights and buffers); the rest goes to the expert cache, so a smaller budget means more SSD reads:

| Budget | Expert cache | Prompt | Generation | Peak memory |
|---|---|---|---|---|
| 10 GB (default) | 7.4 GiB | 22.8 tok/s | 18.2 tok/s | 9.9 GiB |
| `--limit 5` | 2.4 GiB | 15.1 tok/s | 11.3 tok/s | 4.9 GiB |

> [!TIP]
> Use `--limit 9` on a 16 GB Mac. Above it the hit rate still rises, but macOS is left too little memory and speed drops; at 10 GB the expert cache can no longer be locked in memory.

<details>
<summary>Measured on a 16 GB Mac</summary>

M4 MacBook Air with 16 GB, same prompt, greedy sampling, 150 generated tokens:

| Setting | Generation | Expert cache hits |
|---|---|---|
| `--limit 7` | 11.2–11.6 tok/s | 83.8% |
| `--limit 8` | 12.6 tok/s | 87.5% |
| `--limit 9` | 13.2–14.4 tok/s (three runs) | 90.3% |
| `--limit 9.5` | 11.2 tok/s | 91.4% |
| `--limit 10` | 10.9 tok/s, cache could not be pinned | 92.3% |

</details>

### Longer context (`--ctx`)

The attention cache takes room from the expert cache (24 KB per token of `--ctx`), so a larger context means more SSD reads. `q4e-chat` and `q4e-server` default to 8,192 tokens:

| Context | Expert cache | Speed |
|---|---|---|
| 4096 | 7.4 GiB | 18–20 tok/s |
| 8192 (the default) | about 7.3 GiB | not measured separately |
| `--ctx 32768` | 6.7 GiB | not measured |
| `--ctx 65536` | 6.0 GiB | not measured |
| `--ctx 131072` | 4.5 GiB | about 15 tok/s |
| `--ctx 131072 --limit 13` | 7.5 GiB | 23 tok/s prompt, 16 tok/s generation, but 13 GB of memory |

## How it works

`TASKS.md` holds the design decisions and every measurement: the expert cache, the NEON kernels, batched prompts, sparse attention, the checks against llama.cpp, and the server and snapshot work.

## Tests

```sh
make test MODEL="$M ${M/00001-of/00002-of}"   # kernels, tokenizer, chat format
make test-server MODEL=$M                     # server over HTTP
make test-snapshot MODEL=$M                   # a resumed sequence gives the same logits
```

## Acknowledgements

This engine would not exist without [llama.cpp](https://github.com/ggml-org/llama.cpp) and ggml: the model graph, the quantization formats and the tokenizer rules follow them, and every result here was checked against llama.cpp output. Thanks also to Qwen for the model and to Unsloth for the GGUF quantizations. See [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md) for what is derived from where.

## License

MIT, see [LICENSE](LICENSE). Parts derived from llama.cpp keep its MIT notice in [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md). The model weights are not included and have their own license.

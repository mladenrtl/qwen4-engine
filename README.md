# qwen4-engine

Runs **Qwen4-35B-A3B** on a MacBook in **under 10 GB of memory**, in plain C with no dependencies.

The model is 32 GB on disk. Only about 3B parameters are active per token, so the engine keeps the dense weights in RAM and reads the 8 experts each token needs from the SSD, through a cache that catches about 94% of them.

| On an M3 Pro, 36 GB | qwen4-engine | llama.cpp |
|---|---|---|
| Generation | 18–20 tok/s | 12.3 tok/s |
| Prompt | 22–25 tok/s | 9.7 tok/s (25-token prompt) |
| Memory | 9.9 GiB | 17.6 GB |

## Download the model

The engine reads Unsloth's [`UD-Q4_K_S` GGUF](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF/tree/main/UD-Q4_K_S): two files, 21.1 GiB and 10.7 GiB, so you need about 32 GiB free on the SSD. With the Hugging Face CLI (`brew install hf` or `pip install -U huggingface_hub`):

```sh
hf download unsloth/Qwen4-35B-A3B-GGUF --include "UD-Q4_K_S/*" --local-dir ~/models/Qwen4-35B-A3B-GGUF
```

Pick any folder you like. Other quantizations of the same model have not been tested.

## Build

```sh
make
```

You need Apple clang and an Apple Silicon Mac. Point `M` at the first GGUF file; the tools find the second file next to it:

```sh
M=~/models/Qwen4-35B-A3B-GGUF/UD-Q4_K_S/Qwen4-35B-A3B-UD-Q4_K_S-00001-of-00002.gguf   # your download folder
```

## Chat in the terminal

```sh
./build/q4e-chat $M                          # type a message per line, empty line to quit
./build/q4e-chat $M -p "Explain B-trees"     # one answer, then exit
./build/q4e-chat $M --think -p "..."         # with reasoning
```

Other options include `-s SYSTEM`, `-n MAX_TOKENS`, `--greedy`, `--ctx N` and `--tools examples/tools.json --tool-cmd examples/tool.sh` (tool calling).

## OpenAI-compatible server

```sh
./build/q4e-server $M --port 18081 --ctx 32768
```

It serves `GET /health`, `GET /v1/models` and `POST /v1/chat/completions` with streaming and tool calls. The default port is 8080.

```sh
curl -s localhost:18081/v1/chat/completions -H 'Content-Type: application/json' \
  -d '{"messages":[{"role":"user","content":"Hi!"}]}'
```

It handles one request at a time. A request that continues the previous conversation reuses its context; any other request resumes from the longest saved state with the same beginning (`--snapshot-gb N` limits their disk use, default 4, 0 turns them off). Snapshots hold the conversation's tokens (system prompt, messages, tool output) in plain form until the limit pushes them out; delete `~/.cache/q4e-engine/snapshots` to remove them. Add `--api-key KEY` to require a key.

## Pi agent

Start the server as above, then add a provider to the `providers` object in `~/.pi/agent/models.json`. The provider name (`my-provider` here) and the model id are yours to choose: the server ignores the model id, and checks the key only when started with `--api-key`.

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

The first pi session reads pi's system prompt and tools (about 6,000 tokens), which takes about 4–5 minutes. The server saves its state after that part in `~/.cache/q4e-engine/snapshots`, so later sessions with the same start begin in a few seconds, also after a restart. Within a session, each turn only reads the new messages.

## Less memory

`--limit GB` sets the memory budget (default 10) for every tool. About 2.5 GiB is fixed (dense weights and buffers); the rest goes to the expert cache, so a smaller budget means more SSD reads:

| Budget | Expert cache | Prompt | Generation | Peak memory |
|---|---|---|---|---|
| 10 GB (default) | 7.4 GiB | 22.8 tok/s | 18.2 tok/s | 9.9 GiB |
| `--limit 5` | 2.4 GiB | 15.1 tok/s | 11.3 tok/s | 4.9 GiB |

### On a 16 GB Mac

Measured on an M4 MacBook Air with 16 GB, same prompt, greedy sampling, 150 generated tokens:

| Setting | Generation | Expert cache hits |
|---|---|---|
| `--limit 7` | 11.2–11.6 tok/s | 83.8% |
| `--limit 8` | 12.6 tok/s | 87.5% |
| `--limit 9` | 13.2–14.4 tok/s (three runs) | 90.3% |
| `--limit 9.5` | 11.2 tok/s | 91.4% |
| `--limit 10` | 10.9 tok/s, cache could not be pinned | 92.3% |

Use `--limit 9` on a 16 GB Mac. Above it the hit rate still rises, but macOS is left too little memory and speed drops; at 10 GB the expert cache can no longer be locked in memory.

## Longer context

The attention cache takes room from the expert cache (24 KB per token of `--ctx`), so a larger context means more SSD reads:

| Context | Expert cache | Speed |
|---|---|---|
| default (4096) | 7.4 GiB | 18–20 tok/s |
| `--ctx 32768` | 6.7 GiB | not measured |
| `--ctx 65536` | 6.0 GiB | not measured |
| `--ctx 131072` | 4.5 GiB | about 15 tok/s |
| `--ctx 131072 --limit 13` | 7.5 GiB | 23 tok/s prompt, 16 tok/s generation, but 13 GB of memory |

## Tests

```sh
make test MODEL="$M ${M/00001-of/00002-of}"   # kernels, tokenizer, chat format
make test-server MODEL=$M                     # server over HTTP
```

`TASKS.md` holds the design decisions and every measurement.

## Acknowledgements

This engine would not exist without [llama.cpp](https://github.com/ggml-org/llama.cpp) and ggml: the model graph, the quantization formats and the tokenizer rules follow them, and every result here was checked against llama.cpp output. Thanks also to Qwen for the model and to Unsloth for the GGUF quantizations. See [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md) for what is derived from where.

## License

MIT, see [LICENSE](LICENSE). Parts derived from llama.cpp keep its MIT notice in [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md). The model weights are not included and have their own license.

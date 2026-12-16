# CLI & Configuration Reference (`v0.3.0`)

`go-infer` supports single-prompt execution, interactive REPL chat, an OpenAI/Ollama-compatible HTTP/HTTPS server with embedded Web UI, Hugging Face model pulling, and distributed clustering from a single binary.

---

## Subcommands & Modes

| Mode | Example |
| :--- | :--- |
| **Pull from Hugging Face** | `go-infer pull unsloth/Llama-3.2-1B-Instruct-GGUF` |
| **Single Prompt** | `go-infer --model qwen4:latest --temp 0 --prompt "Explain goroutines."` |
| **Interactive REPL** | `go-infer --model qwen3.8:27b` |
| **HTTP / HTTPS Server** | `go-infer --serve :8080 --model qwen3.8:27b` |
| **Hybrid C-Core Server** | `go-infer --c-core --serve :8080` |
| **Version Info** | `go-infer --version` |

---

## CLI Flags

### Core & Inference Flags

| Flag | Default | Description |
| :--- | :--- | :--- |
| `--model <path>` | `""` | Path to GGUF file, safetensors directory, or Ollama model tag (e.g. `qwen4:latest`, `qwen3.8:27b`) |
| `--prompt <text>` | `""` | Prompt text to generate a completion for |
| `--threads <n>` | `NumCPU` | Number of CPU worker threads for GEMV |
| `--max-tokens <n>` | `256` | Maximum completion tokens to generate |
| `--temp <f>` | `0.7` | Sampling temperature (`0.0` for greedy GPU argmax decoding) |
| `--top-p <f>` | `0.9` | Top-P nucleus sampling probability cutoff |
| `--top-k <n>` | `40` | Top-K candidate sampling cutoff |
| `--rep-penalty <f>` | `1.1` | Repetition penalty factor (`1.0` enables zero-overhead greedy GPU argmax when `--temp 0`) |
| `--kv-type <type>` | `f32` | KV-cache precision: `f32` (default), `q8_0` (2× RAM reduction), `q4_0` (4× RAM reduction) |
| `--best-of-n <n>` | `1` | Self-consistency majority voting with $N$ candidate reasoning chains |
| `--reasoning` | `false` | Optimize hyperparameters and `<think>` parsing for CoT models (e.g. DeepSeek-R1) |
| `--calc` | `false` | Enable hardened embedded math evaluator and calculator tool loop |
| `--c-core` | `false` | Use hybrid C open-weights inference engine core (`inference_core.c`) |
| `-v` / `--version` | `false` | Print version information and exit |

### HTTP Server, TLS & Traffic Protection Flags

| Flag | Default | Description |
| :--- | :--- | :--- |
| `--serve <addr>` | `""` | Start HTTP/HTTPS API server and Web UI on address (e.g. `:8080`, `127.0.0.1:8080`, `[::1]:8080`) |
| `--api-key <secret>` | `""` | Require constant-time Bearer token auth on protected endpoints (or set `GO_INFER_API_KEY`) |
| `--cors-origin <s>` | `""` | Allowed CORS origin header (disabled / same-origin by default) |
| `--tls-cert <path>` | `""` | Path to TLS server certificate PEM (enables native HTTPS + HTTP/2) |
| `--tls-key <path>` | `""` | Path to TLS server private key PEM |
| `--tls-client-ca <path>` | `""` | Path to client CA bundle PEM (enables mutual TLS / mTLS client verification) |
| `--rate-limit-rps <f>` | `0` | Per-client (API key or IP) token-bucket rate limit in requests/sec (`0` = unlimited) |
| `--rate-limit-burst <n>` | `0` | Per-client token-bucket burst size (defaults to `ceil(rate-limit-rps)`) |
| `--queue-timeout <dur>` | `0` | Max duration a request waits in engine queue before returning `503` (e.g. `30s`; `0` = unlimited) |
| `--sse-heartbeat <dur>` | `15s` | SSE `: keep-alive` heartbeat interval during long prompt prefills |

### Guardrails & Personas Flags

| Flag | Default | Description |
| :--- | :--- | :--- |
| `--guardrails` / `--asimov` | `false` | Enable server-enforced Asimov's Three Laws 4-layer runtime guardrails pipeline |
| `--guardrails-rules <path>` | `""` | Explicit path to custom guardrails rules file (e.g. `configs/guardrails.txt`) |
| `--constitution <path>` | `""` | Alias for `--guardrails-rules` |
| `--personas <path>` | `""` | Explicit path to UI personas file (JSON or TXT, e.g. `configs/personas.json`) |

### Distributed Inference Flags

| Flag | Default | Description |
| :--- | :--- | :--- |
| `--dist-mode <m>` | `none` | Distributed mode: `none`, `speculative`, `pipeline`, `tensor-parallel` |
| `--draft-server <u>` | `""` | URL of draft server for speculative decoding |
| `--draft-tokens <n>` | `4` | Number of speculative draft tokens per verification step |
| `--pipeline-layers <s>` | `""` | Layer partition range for this pipeline stage (e.g. `0-19`) |
| `--pipeline-next <u>` | `""` | Downstream pipeline peer (`http://`, `https://`, `tcp://`, or `unix://`) |
| `--tp-rank <n>` | `0` | Tensor parallelism rank of this worker (`0`, `1`, ...) |
| `--tp-peers <s>` | `""` | Comma-separated peer addresses (`http://`, `https://`, `tcp://`, or `unix://`) for AllReduce |

---

## Environment Variables

| Variable | Default | Description |
| :--- | :--- | :--- |
| `GO_INFER_API_KEY` | `""` | Bearer API key used by server (`--api-key` fallback) and automatically propagated by distributed clients |
| `GO_INFER_METALLIB_PATH` | `""` | Explicit opt-in path to a pre-compiled `.metallib` Metal shader library on macOS |
| `GO_INFER_DOWNLOAD_CONCURRENCY` | `4` | Number of concurrent HTTP `Range` connections for `go-infer pull` (clamped `1..16`) |
| `HF_TOKEN` / `HUGGING_FACE_HUB_TOKEN` | `""` | Optional Hugging Face Bearer token for gated model repositories (sent strictly to `huggingface.co`) |
| `OLLAMA_MODELS` | `~/.ollama/models` | Override Ollama local model store path when resolving Ollama model tags |

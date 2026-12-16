<div align="center">

<img src="assets/logo.jpg" alt="go-infer logo" width="240" />

# go-infer

**Zero-dependency LLM inference runtime in Go & C with Apple Metal GPU acceleration, native Qwen4 MoE & Qwen3.5 support, OpenAI/Ollama APIs, Asimov guardrails, and distributed clustering.**

[![Release](https://img.shields.io/badge/Release-v0.3.0-blue)](docs/releases.md)
[![Go Version](https://img.shields.io/badge/Go-1.22+-00ADD8?style=flat&logo=go)](https://go.dev/)
[![Dependencies](https://img.shields.io/badge/Dependencies-Zero%20External-brightgreen)](go.mod)
[![Platform](https://img.shields.io/badge/Platform-macOS%20|%20Linux%20|%20Windows%20|%20iOS-blue)](docs/packaging-and-deployment.md)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)
[![AI Generated](https://img.shields.io/badge/AI%20Generated-Gemini-blue)](https://gemini.google.com/)

</div>

---

## Overview

**`go-infer`** (`v0.3.0`) runs **GGUF** (`Q2_K`–`Q8_0`, `F16`, `F32`) and **sharded safetensors** (`W4A16_NVFP4`, `MXFP8`, `BF16`) models—including Llama, DeepSeek, Qwen3.5, and Qwen4 57B MoE—from a single self-contained binary with zero external Go dependencies.

### What's New in `v0.3.0`
- **Native Qwen4 MoE & Metal GPU Overhaul**: Zero-copy sharded safetensors (`0` open FDs), `NVFP4`/`MXFP8`/`BF16` & `simdgroup_half8x8` GGUF Metal kernels. On Apple M1 Max, `qwen4:latest` loads in **0.62 s** (**11.7× faster** than Ollama `0.40.22`) and decodes at **35–37 tok/s** ([Benchmarks](docs/benchmarks.md)).
- **Production Networking & APIs**: Native TLS 1.2+/mTLS + HTTP/2, graceful shutdown, per-client rate limiting, OpenAI `/v1/models` + `/v1/completions` + `stop` + streaming `usage`, SSE `: keep-alive` heartbeats, Prometheus latency/TTFT histograms, and resumable parallel Hugging Face downloads ([API Reference](docs/api-reference.md)).
- **Low-Latency Distributed Transport**: Compact IEEE-754 binary tensor framing, persistent `tcp://`/`unix://` binary streams, `/v1/dist/health` probing, and per-peer circuit breakers ([Distributed Guide](docs/distributed.md)).
- **Security & Guardrails**: Unconditional server-side Asimov 4-layer guardrails with Unicode/homoglyph/zero-width normalization, constant-time Bearer auth, and hardened GGUF/calculator bounds ([Guardrails Guide](docs/guardrails.md)).

See the full **[v0.3.0 Release Notes](docs/releases.md)** for details.

---

## Quick Start

```bash
# 1. Build (auto-enables Apple Metal GPU on macOS)
make build

# 2. Run a local Ollama model tag (GGUF or sharded safetensors)
./go-infer --model qwen4:latest --temp 0 --rep-penalty 1.0 --prompt "Explain goroutines in Go in two sentences."

# 3. Or pull a GGUF model from Hugging Face (parallel Range download + SHA-256)
./go-infer pull unsloth/Llama-3.2-1B-Instruct-GGUF

# 4. Start the OpenAI + Ollama API server & embedded Web UI
./go-infer --serve :8080 --model qwen3.8:27b
```

Open **`http://localhost:8080`** for the dual-theme streaming Web UI.

---

## Documentation

| Guide | Topics Covered |
| :--- | :--- |
| **[CLI & Configuration Reference](docs/cli-reference.md)** | All CLI flags (`--serve`, `--tls-*`, `--rate-limit-*`, `--kv-type`, `--dist-*`), subcommands, and environment variables (`GO_INFER_API_KEY`, `HF_TOKEN`, `GO_INFER_DOWNLOAD_CONCURRENCY`). |
| **[API Reference](docs/api-reference.md)** | OpenAI (`/v1/models`, `/v1/completions`, `/v1/chat/completions`, `/v1/embeddings`), Ollama (`/api/generate`, `/api/tags`, `/api/personas`), Guardrails (`/v1/generate`), TLS/mTLS, rate limiting, `/metrics`, `/health`, and Web UI. |
| **[Performance Benchmarks](docs/benchmarks.md)** | Apple M1 Max `qwen4:latest` and `qwen3.8:27b` benchmarks vs. Ollama `0.40.22`, methodology, and how to run `cmd/bench`. |
| **[Distributed Inference](docs/distributed.md)** | Speculative Decoding, Pipeline Parallelism, Tensor Parallelism, IEEE-754 binary framing, persistent `tcp://`/`unix://` streams, health checks, and circuit breakers. |
| **[Asimov Guardrails](docs/guardrails.md)** | 4-layer safety pipeline, anti-evasion Unicode/multilingual boundary validation, custom constitutions, streaming halts, and `--c-core` hybrid engine. |
| **[Reasoning & Tools](docs/reasoning-and-tools.md)** | Best-of-$N$ self-consistency with zero-cost KV branching, hardened PAL calculator (`--calc`), CoT `<think>` isolation, and zero-alloc JSON grammar mode. |
| **[Packaging & Deployment](docs/packaging-and-deployment.md)** | Native `v0.3.0` `.deb`/`.rpm` builder, systemd, Docker & Compose, TLS/mTLS production setup, Apple Metal / iOS, Windows `mmap`, and cross-compilation. |
| **[Release Notes](docs/releases.md)** | Complete changelog for `v0.3.0`, `v0.2.0`, and `v0.1.0`. |

---

## License

Licensed under the **MIT License** — see [LICENSE](LICENSE).

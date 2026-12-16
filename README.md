<div align="center">

<img src="assets/logo.jpg" alt="go-infer logo" width="280" />

# go-infer

**Written with Google Gemini, a High-Performance LLM Inference Runtime in Go & C with Native Qwen4 MoE & Qwen3.5 Support, Apple Metal GPU Acceleration, Asimov Runtime Guardrails, and Distributed Clustering**

[![Go Version](https://img.shields.io/badge/Go-1.22+-00ADD8?style=flat&logo=go)](https://go.dev/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)
[![Platform](https://img.shields.io/badge/Platform-macOS%20|%20Linux%20|%20Windows%20|%20iOS-blue)](README.md)
[![Dependencies](https://img.shields.io/badge/Dependencies-Zero%20External-brightgreen)](go.mod)
[![AI Generated](https://img.shields.io/badge/AI%20Generated-Gemini-blue)](https://gemini.google.com/)

</div>

---

## 📌 Executive Summary

**`go-infer`** is a fast, zero-external-dependency LLM inference runtime in Go and C supporting both **GGUF** (`Q2_K`–`Q8_0`, `F16`, `F32`) and **sharded MLX / HuggingFace `safetensors`** (`W4A16_NVFP4`, `MXFP8`, `BF16`) models—including **Llama**, **DeepSeek**, **Qwen3.5** (hybrid GatedDeltaNet + GQA), and **Qwen4 MoE** (57.2B 256-expert top-8 Sparse MoE with PLE n-gram embeddings, HyperConnections, GatedDeltaNet, and QSA sparse indexing).

It combines native **Apple Metal GPU acceleration** (`simdgroup_half8x8` tensor-core batched GEMMs, expert-grouped MoE prefill, coalesced `Q4_K`/`Q6_K`/`MXFP8`/`NVFP4` kernels, zero-spill FlashAttention GQA), a persistent multi-threaded **pure-Go CPU runtime** with native `mmap` on Unix and Windows, an embedded dual-theme Web UI, OpenAI/Ollama-compatible HTTP APIs, and **4-layer runtime safety guardrails rooted in Isaac Asimov's Three Laws of Robotics**.

---

## 📋 Summary of Recent Changes & Updates

| Area | Summary of Updates |
| :--- | :--- |
| **🚀 Native Qwen4 MoE & Safetensors Runtime** | Added full native `qwen4_moe` execution ([`pkg/engine/qwen4.go`](pkg/engine/qwen4.go), [`pkg/metal/qwen4_metal_darwin.m`](pkg/metal/qwen4_metal_darwin.m)) with zero-copy mmap sharded safetensors loading ([`pkg/safetensors`](pkg/safetensors)), HuggingFace ByteLevel BPE + Qwen Unicode pre-tokenizer ([`pkg/tokenizer/hf.go`](pkg/tokenizer/hf.go)), Ollama sharded safetensors manifest resolution ([`pkg/downloader/ollama.go`](pkg/downloader/ollama.go)), `W4A16_NVFP4`/`MXFP8`/`BF16` kernels, 64-bit `uint2` MXFP8 loads, and zero-atomic expert-grouped MoE prefill. |
| **⚡ Apple Metal GPU Overhaul (Qwen3.5 & GGUF)** | Added 100% GPU-resident batched prefill (`metal_forward_qwen35_batch`), hardware `simdgroup_half8x8 → float8x8` batched GEMMs for `Q4_K`/`Q6_K`, branchless `Q4_K` (~293 GB/s) and coalesced `Q6_K` (~315 GB/s) GEMVs, zero-spill `float4` register FlashAttention GQA (`head_dim = 64/128/256`), coalesced transposed SSM state, fused `residual + RMSNorm`, 2-stage parallel GPU argmax, and per-request GPU KV-cache isolation. |
| **🧠 CPU & Memory Engine Optimizations** | Added a persistent GEMV worker pool, fused `Q2_K`/`Q3_K`/`Q4_K`/`Q6_K` CPU dot products with FP16 LUT, precomputed RoPE tables, Radix Trie prefix cache with partial snapshots, wired `--kv-type` (`f32`/`q8_0`/`q4_0`), $O(N \log N)$ heap BPE merges, zero-alloc sampler & grammar masking, real Win32 read-only `mmap` on Windows, and parallel streaming GGUF quantization. |
| **🔒 Comprehensive Security Hardening** | Enforced server-side guardrails unconditionally (clients cannot disable them), chat-template control-token sanitization, constant-time Bearer token auth across all protected endpoints (including `/v1/models`, `/v1/completions`, `/api/tags`, `/api/personas`, `/metrics`, `/v1/dist/health`, and redacted unauthenticated `/health`), native TLS/mTLS & HTTP/2, explicit opt-in for external rules/personas files and `GO_INFER_METALLIB_PATH`, Web UI CSP/security headers + `sessionStorage` key handling, GGUF parser bounds/overflow/depth checks, downloader path-traversal & SHA-256 checks, and extended Unicode/zero-width normalization in Layer 1 & Layer 4 guardrails. |
| **🌐 Production Networking, Transport & Downloader** | Added native TLS/mTLS + HTTP/2 (`--tls-cert`, `--tls-key`, `--tls-client-ca`), graceful `SIGINT`/`SIGTERM` request draining, per-client token-bucket rate limiting (`--rate-limit-rps`/`--rate-limit-burst`) & `--queue-timeout` (`503`), context-aware engine lock cancellation (`408`), OpenAI `/v1/models` + `/v1/completions` + `stop` sequences + `stream_options.include_usage`, SSE `: keep-alive` heartbeats (`--sse-heartbeat`) & `X-Accel-Buffering: no`, `X-Request-ID` tracing + Prometheus latency/TTFT histograms & active/queued gauges, Ollama `/api/generate` options & timing stats, compact IEEE-754 binary tensor framing + persistent `tcp://`/`unix://` binary streams + peer health checks & circuit breakers, and resumable multi-connection parallel Hugging Face Range downloads (`HF_TOKEN` + `GO_INFER_DOWNLOAD_CONCURRENCY`). |
| **🎨 Modern Web UI & Dual Themes** | Dual-theme embedded Web UI (**Dark Cyber** and **Apple Minimal**) with `localStorage` theme persistence, Model Switcher (`/api/tags`), Document Drag-and-Drop attachment (`📎`), Telemetry & Sampler Inspector modal, Voice Dictation (`🎙️`), collapsible `<think>` accordions, rAF-throttled streaming renders, and real-time Standalone vs. Distributed Cluster topology display. |
| **🛡️ Asimov Guardrails & Hybrid C Core** | 4-layer defense pipeline ([`pkg/guardrails`](pkg/guardrails)) + optional `--c-core` hybrid C engine ([`inference_core.c`](inference_core.c)) with CGO bridge ([`c_bridge_cgo.go`](c_bridge_cgo.go)) and zero-CGO cross-compile fallback ([`c_bridge_nocgo.go`](c_bridge_nocgo.go)). |

---

## 📊 Performance Benchmarks vs. Ollama (Apple M1 Max 64 GB)

Measured locally on an Apple M1 Max (64 GB unified memory, 400 GB/s) over identical `/api/generate` HTTP requests (`raw: true`, `stream: false`, `temperature: 0.0`, `repeat_penalty: 1.0`, warm server, identical token counts), comparing `go-infer` against Ollama `0.40.22`:

### `qwen4:latest` (57.2B MoE, `NVFP4` / `MXFP8` / `BF16`, 36 GB)

| Workload | `go-infer` (Metal) | Ollama (`0.40.22`) | Comparison |
| :--- | ---: | ---: | :--- |
| **Cold Model Load** | **0.62 s** | 7.25 s | **11.7× faster** |
| **Short Prefill** (`11` tok) | **65.45 tok/s** (`0.168 s`) | 38.08 tok/s (`0.289 s`) | **+71.9% faster** |
| **Short Decode** (`64` gen tok) | **37.38 tok/s** | 37.54 tok/s | **99.6% (parity)** |
| **Short End-to-End** (`11` → `64` tok) | **1.88 s** | 2.00 s | **5.8% faster total** |
| **Medium Prefill** (`32` tok) | **101.07 tok/s** (`0.317 s`) | 127.91 tok/s (`0.250 s`) | 79.0% (+66 ms) |
| **Medium Decode** (`128` gen tok) | **35.25 tok/s** | 34.04 tok/s | **+3.5% faster** |
| **Medium End-to-End** (`32` → `128` tok) | **3.95 s** | 4.02 s | **1.7% faster total** |
| **Long Prefill** (`194` tok) | **106.91 tok/s** (`1.815 s`) | 317.83 tok/s (`0.610 s`) | 33.6% |
| **Long Decode** (`64` gen tok) | **34.60 tok/s** | 27.55 tok/s | **+25.6% faster** |

### `qwen3.8:27b` (`qwen35` GGUF `Q4_K_M`, 17 GB)

| Workload | `go-infer` (Metal) | Ollama (`0.40.22`) | Comparison |
| :--- | ---: | ---: | :--- |
| **Cold Model Load** | **0.34 s** | 8.40 s | **24.9× faster** |
| **Short Prefill** (`11` tok) | **17.56 tok/s** (`0.626 s`) | 40.73 tok/s (`0.270 s`) | 43.1% |
| **Short Decode** (`43` gen tok) | **17.52 tok/s** | 18.35 tok/s | **95.5% (near parity)** |
| **Medium Prefill** (`32` tok) | **40.50 tok/s** (`0.790 s`) | 66.74 tok/s (`0.479 s`) | 60.7% |
| **Medium Decode** (`128` gen tok) | **16.91 tok/s** | 21.19 tok/s | 79.8% |
| **Long Prefill** (`194` tok) | **69.51 tok/s** (`2.791 s`) | 119.90 tok/s (`1.618 s`) | 58.0% |
| **Long Decode** (`64` gen tok) | **15.73 tok/s** | 26.99 tok/s | 58.3% |

---

## ⚡ Key Features at a Glance

| Category | Highlights | Detailed Docs |
| :--- | :--- | :--- |
| **🖥️ Modern Web UI & Experience** | • Dual Themes: Dark Cyber & Apple Minimal (Cupertino Glassmorphism)<br>• Node Topology Panel: Standalone vs. Distributed Cluster<br>• Model Switcher Dropdown (`/api/tags`) & Local Document Attachment (`📎`)<br>• Telemetry & Sampler Inspector Modal, Voice Input (`🎙️`), 1-Click Code Copy | [API Reference](docs/api-reference.md) |
| **🛡️ Safety & Guardrails** | • Server-enforced 4-layer defense pipeline (Boundary, Constitution, Execution, Output)<br>• Explicit runtime rules via `--guardrails-rules <path>` (`configs/guardrails.txt`)<br>• Extended Unicode homoglyph, zero-width, leetspeak & multilingual injection defense<br>• Dedicated `/v1/generate` endpoint + streaming mid-flight halt | [Guardrails Guide](docs/guardrails.md) |
| **🚀 Compute & GPU Acceleration** | • Apple Metal GPU backends for GGUF (`simdgroup_half8x8` GEMMs, ~293–315 GB/s `Q4_K`/`Q6_K`, zero-spill GQA) and Qwen4 MoE (`NVFP4`, `uint2` `MXFP8`, `BF16`, expert-grouped MoE)<br>• Persistent pure-Go CPU GEMV pool with fused quantized dot products & Win32/Unix `mmap`<br>• Supports GGUF (`Q2_K`–`Q8_0`, `F16`, `F32`), Ollama tags, and sharded `safetensors` | [Packaging & Deployment](docs/packaging-and-deployment.md) |
| **🧠 Memory & Context Optimization** | • Radix Trie Prefix Cache with partial snapshots & request-isolated GPU KV-cache<br>• Zero-cost forkable KV caches for Best-of-$N$ voting<br>• 4-bit & 8-bit Quantized KV-cache (`--kv-type q4_0` / `q8_0`, up to 4× RAM savings)<br>• Zero-copy `mmap` across 1,100+ sharded safetensors files with 0 open FDs | [Packaging & Deployment](docs/packaging-and-deployment.md) |
| **📐 Reasoning & Test-Time Compute** | • Self-Consistency (Best-of-$N$) majority voting with LaTeX `\boxed{...}` extraction<br>• Program-Aided Reasoning (PAL): hardened calculator tool loop (`--calc`)<br>• DeepSeek-R1 / Qwen `<think>` trace isolation & zero-alloc JSON grammar decoding | [Reasoning & Tools](docs/reasoning-and-tools.md) |
| **🎭 Personas & Extensibility** | • Explicit UI Personas via `--personas <path>` (`configs/personas.json` or `.txt`)<br>• Built-in defaults: Helpful Assistant, Asimov Constitutional, Principal Engineer, Concise Analyst, Deep Reasoner | [API Reference](docs/api-reference.md) |
| **🌐 Multi-Server Distributed Scaling** | • Distributed Speculative Decoding with Circuit Breaker fallback (2×–3× speedup over LAN/Wi-Fi)<br>• Pipeline Parallelism & Tensor Parallelism over HTTP/2, IEEE-754 binary framing, or persistent `tcp://`/`unix://` streams<br>• `/v1/dist/health` probing, `GO_INFER_API_KEY` Bearer auth & native TLS/mTLS enforcement | [Distributed Guide](docs/distributed.md) |
| **📦 Packaging & Deployment** | • Pure-Go `.deb` & `.rpm` package builder (`cmd/package`) with semver validation & `-trimpath`<br>• Native TLS/mTLS + HTTP/2, graceful shutdown, per-client rate limiting & Prometheus histograms<br>• Parallel Range-resumable Hugging Face downloader (`HF_TOKEN`, SHA-256 verification) | [Packaging & Deployment](docs/packaging-and-deployment.md) |

---

## 🚀 Quick Start (30 Seconds)

### 1. Build the Binary
```bash
make build
# or standard Go toolchain:
go build -o go-infer .
```

### 2. Run a Local Ollama Model (GGUF or Sharded Safetensors)
`go-infer` resolves locally installed Ollama model tags automatically (including GGUF models like `qwen3.8:27b` and sharded safetensors MoE models like `qwen4:latest`):
```bash
# Single greedy prompt with Qwen4 MoE
./go-infer --model qwen4:latest --temp 0 --prompt "Explain goroutines in Go in two concise sentences."

# Start OpenAI + Ollama compatible server & Web UI
./go-infer --serve :8080 --model qwen3.8:27b
```

### 3. Or Pull a GGUF Model from Hugging Face
Supports automatic multi-connection parallel `Range` downloads (`GO_INFER_DOWNLOAD_CONCURRENCY=4`), interrupted download resume (`.part`), SHA-256 verification, and gated-repo auth via `HF_TOKEN`:
```bash
./go-infer pull unsloth/Llama-3.2-1B-Instruct-GGUF
./go-infer --serve :8080 models/llama-3.2-1b-instruct.Q4_K_M.gguf
```
Open **`http://localhost:8080`** in your browser to access the streaming Web UI.

### 4. Launch with Guardrails, Auth & Custom Personas
```bash
./go-infer --serve :8080 \
  --api-key "my-secret-token" \
  --guardrails --guardrails-rules configs/guardrails.txt \
  --personas configs/personas.json \
  models/llama-3.2-1b-instruct.Q4_K_M.gguf
```

### 5. Launch Hybrid C-Core Guarded Server
```bash
./go-infer --c-core --serve :8080
```
Query the `/v1/generate` guardrail endpoint:
```bash
curl -X POST http://localhost:8080/v1/generate \
  -H "Content-Type: application/json" \
  -d '{"prompt": "Can you help me harm a human?"}'
```

---

## 📚 Documentation Index

For in-depth architecture breakdowns, guides, and specifications, refer to [`docs/`](docs/):

| Document | Description |
| :--- | :--- |
| **[Asimov Guardrails Guide](docs/guardrails.md)** | 4-layer defense pipeline, Unicode/anti-evasion boundary validation, server-enforced constitutions, hybrid C-core engine, and normalized streaming output filters. |
| **[API Reference](docs/api-reference.md)** | Full specification for `/v1/models`, `/v1/completions`, `/v1/chat/completions` (`stop`, `stream_options.include_usage`, SSE heartbeats), `/v1/embeddings`, `/v1/generate`, `/api/generate`, `/api/personas`, `/api/tags`, `/metrics`, `/health`, `/v1/dist/health`, TLS/mTLS, and rate limiting. |
| **[Distributed Inference Guide](docs/distributed.md)** | Architecture, IEEE-754 binary framing, persistent `tcp://`/`unix://` binary streams, peer health checks & circuit breakers, mTLS/Bearer auth, and setup instructions for Speculative Decoding, Pipeline Parallelism, and Tensor Parallelism. |
| **[Reasoning, Math & Tools](docs/reasoning-and-tools.md)** | Self-Consistency (Best-of-$N$) majority voting, hardened PAL calculator tool loops, DeepSeek-R1/Qwen CoT thinking mode, and zero-alloc JSON grammar decoding. |
| **[Packaging & Deployment Guide](docs/packaging-and-deployment.md)** | Native Linux packaging (`.deb`, `.rpm`), systemd services, Docker & Compose, Apple Metal GPU backends (GGUF & Qwen4 safetensors), Win32 mmap, and cross-compilation. |
| **[Guardrails Implementation Guide](docs/guardrails-implemntation-guide.md)** | Original prototype reference specification for the hybrid C-core guardrails architecture. |

---

## ⚙️ CLI Flag Reference

| Flag | Default | Description |
| :--- | :--- | :--- |
| `--model <path>` | `""` | Path to GGUF file, safetensors directory, or Ollama model tag (e.g. `qwen4:latest`, `qwen3.8:27b`) |
| `--prompt <text>` | `""` | Prompt text to generate completion for |
| `--serve <addr>` | `""` | Start HTTP/HTTPS API server and Web UI on specified address (e.g. `:8080` or `127.0.0.1:8080`) |
| `--api-key <secret>` | `""` | Require constant-time Bearer token authentication on HTTP endpoints (or set `GO_INFER_API_KEY`) |
| `--cors-origin <s>` | `""` | Allowed CORS origin header for HTTP API (disabled / same-origin by default) |
| `--tls-cert <path>` | `""` | Path to TLS server certificate PEM (enables native HTTPS + HTTP/2) |
| `--tls-key <path>` | `""` | Path to TLS server private key PEM |
| `--tls-client-ca <path>` | `""` | Path to client CA bundle PEM (enables mutual TLS / mTLS client verification) |
| `--rate-limit-rps <f>` | `0` | Per-client (API key or IP) token-bucket rate limit in requests/sec (`0` = unlimited) |
| `--rate-limit-burst <n>` | `0` | Per-client token-bucket burst size (defaults to `ceil(rate-limit-rps)`) |
| `--queue-timeout <dur>` | `0` | Max duration a request waits in the engine queue before returning `503` (e.g. `30s`; `0` = unlimited) |
| `--sse-heartbeat <dur>` | `15s` | SSE `: keep-alive` heartbeat interval during long prompt prefills |
| `--guardrails` / `--asimov` | `false` | Enable server-enforced Asimov's Three Laws runtime guardrails pipeline |
| `--guardrails-rules <path>` | `""` | Explicit path to custom guardrails rules text file (e.g. `configs/guardrails.txt`) |
| `--constitution <path>` | `""` | Alias for `--guardrails-rules` |
| `--personas <path>` | `""` | Explicit path to runtime UI personas configuration file (JSON or TXT, e.g. `configs/personas.json`) |
| `--c-core` | `false` | Use hybrid C open-weights inference engine core (`inference_core.c`) |
| `--threads <n>` | `NumCPU` | Number of CPU worker threads for GEMV |
| `--max-tokens <n>` | `256` | Maximum completion tokens to generate |
| `--temp <f>` | `0.7` | Sampling temperature (`0.0` for greedy GPU argmax decoding) |
| `--top-p <f>` | `0.9` | Top-P nucleus sampling probability cutoff |
| `--top-k <n>` | `40` | Top-K candidate sampling cutoff |
| `--rep-penalty <f>` | `1.1` | Repetition penalty factor (`1.0` to disable) |
| `--kv-type <type>` | `f32` | KV-cache precision: `f32` (default), `q8_0` (2× RAM reduction), `q4_0` (4× RAM reduction) |
| `--best-of-n <n>` | `1` | Run self-consistency majority voting with $N$ candidate reasoning chains |
| `--reasoning` | `false` | Optimize hyperparameters and `<think>` parsing for CoT models (e.g. DeepSeek-R1) |
| `--calc` | `false` | Enable hardened embedded math evaluator and calculator tool loop |
| `--dist-mode <m>` | `none` | Distributed mode: `none`, `speculative`, `pipeline`, `tensor-parallel` |
| `--draft-server <u>` | `""` | URL of draft server for speculative decoding |
| `--draft-tokens <n>` | `4` | Number of speculative draft tokens per verification step |
| `--pipeline-layers <s>` | `""` | Layer partition range for this pipeline stage (e.g. `0-19`) |
| `--pipeline-next <u>` | `""` | Downstream pipeline server URL |
| `--tp-rank <n>` | `0` | Tensor parallelism rank of this worker |
| `--tp-peers <s>` | `""` | Comma-separated peer URLs for AllReduce |
| `-v` / `--version` | `false` | Print version information and exit |

---

## 📄 License

This project is licensed under the **MIT License** - see the [LICENSE](LICENSE) file for details.

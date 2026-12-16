# Release Notes

## `v0.3.0`

`v0.3.0` is a major runtime, GPU acceleration, security, and networking release.

### Highlights

- **Native Qwen4 MoE & Sharded Safetensors Runtime**
  - Full native `qwen4_moe` execution ([`pkg/engine/qwen4.go`](../pkg/engine/qwen4.go), [`pkg/metal/qwen4_metal_darwin.m`](../pkg/metal/qwen4_metal_darwin.m)) for 57.2B 256-expert top-8 Sparse MoE models with PLE n-gram embeddings, HyperConnections, GatedDeltaNet, and QSA sparse indexing.
  - Zero-copy `mmap` sharded safetensors reader ([`pkg/safetensors`](../pkg/safetensors)) closing shard FDs immediately (0 open FDs across 1,100+ shards), HuggingFace ByteLevel BPE + Qwen Unicode pre-tokenizer ([`pkg/tokenizer/hf.go`](../pkg/tokenizer/hf.go)), and Ollama sharded safetensors manifest resolution ([`pkg/downloader/ollama.go`](../pkg/downloader/ollama.go)).
  - `W4A16_NVFP4`, 64-bit `uint2` `MXFP8`, and `BF16` Metal kernels with zero-atomic expert-grouped MoE prefill (**0.62 s** cold load and **35–37 tok/s** decode on Apple M1 Max).

- **Apple Metal GPU Overhaul (GGUF & Qwen3.5)**
  - 100% GPU-resident batched prefill (`metal_forward_qwen35_batch`), hardware `simdgroup_half8x8 → float8x8` batched GEMMs for `Q4_K`/`Q6_K`, branchless `Q4_K` (~293 GB/s) and coalesced `Q6_K` (~315 GB/s) GEMVs, zero-spill `float4` FlashAttention GQA (`head_dim = 64/128/256`), coalesced transposed SSM state, fused `residual + RMSNorm`, 2-stage parallel GPU argmax, and per-request GPU KV-cache isolation.

- **CPU & Memory Engine Optimizations**
  - Persistent GEMV worker pool, fused `Q2_K`/`Q3_K`/`Q4_K`/`Q6_K` CPU dot products with FP16 LUT, precomputed RoPE tables, Radix Trie prefix cache with partial snapshots, wired `--kv-type` (`f32`/`q8_0`/`q4_0`), $O(N \log N)$ heap BPE merges, zero-alloc sampler & JSON grammar masking, native Win32 read-only `mmap` on Windows (`pkg/gguf/mmap_windows.go`), and parallel streaming GGUF quantization.

- **Production Networking, OpenAI Completeness & Downloader**
  - Native TLS 1.2+ / mTLS + HTTP/2 (`--tls-cert`, `--tls-key`, `--tls-client-ca`), explicit `host:port` bind support, TCP keep-alives, and graceful `SIGINT`/`SIGTERM` request draining.
  - Per-client token-bucket rate limiting (`--rate-limit-rps`, `--rate-limit-burst`), `--queue-timeout` (`503`), context-aware engine lock cancellation (`408`), `X-Request-ID` tracing, `X-Accel-Buffering: no`, and SSE `: keep-alive` heartbeats (`--sse-heartbeat`).
  - OpenAI `GET /v1/models`, `POST /v1/completions`, `stop` sequences, `stream_options.include_usage`, upgraded Ollama `/api/generate` (`options`, `stream: false`, nanosecond timing stats), and Prometheus active/queued gauges + request/TTFT latency histograms on `/metrics`.
  - Compact IEEE-754 binary tensor framing (`application/octet-stream` / `GIB1`), persistent `tcp://` and `unix://` binary stream transport (`StreamServer`/`StreamConnPool`), `GET /v1/dist/health`, `PeerHealthChecker`, and per-peer `CircuitBreaker` fallback.
  - Multi-connection parallel Hugging Face `Range` downloads (`GO_INFER_DOWNLOAD_CONCURRENCY`), HTTP `206` `.part` resume, `HF_TOKEN` gated-repo auth, and SHA-256 verification.

- **Comprehensive Security Hardening**
  - Unconditional server-side Asimov guardrails, chat-template control-token sanitization, constant-time Bearer token auth across all protected endpoints (with redacted unauthenticated `/health`), explicit opt-in for external rules/personas and `GO_INFER_METALLIB_PATH`, Web UI CSP/security headers + `sessionStorage` key handling, GGUF parser bounds/overflow/depth checks, calculator recursion-depth bounds, and extended Unicode homoglyph / zero-width / leetspeak normalization across Layer 1 & Layer 4 guardrails.

---

## `v0.2.0`

- Added Asimov's Three Laws 4-layer runtime guardrails pipeline (`pkg/guardrails`, `/v1/generate`) and optional hybrid C-core engine (`inference_core.c`).
- Added reasoning and math capabilities: Best-of-$N$ self-consistency majority voting, embedded PAL calculator (`--calc`), DeepSeek-R1 `<think>` mode, and JSON grammar decoding.
- Upgraded the embedded streaming Web UI with dual themes (**Dark Cyber** and **Apple Minimal**), document attachment, telemetry inspector, and cluster topology panel.
- Added MIT license.

---

## `v0.1.0`

Initial release of `go-infer` featuring pure-Go GGUF inference, Apple Metal GPU support, OpenAI/Ollama HTTP APIs, embedded Web UI, distributed speculative/pipeline/tensor-parallel coordinators, and native `.deb`/`.rpm` packaging.

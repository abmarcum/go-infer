# Performance Benchmarks (`v0.3.0`)

This page documents local inference performance benchmarks comparing **`go-infer` (`v0.3.0`, Apple Metal GPU)** against **Ollama `0.40.22`** on Apple Silicon.

---

## Test Environment & Methodology

- **Hardware**: Apple M1 Max, 64 GB unified memory (400 GB/s memory bandwidth)
- **Protocol**: Identical `/api/generate` HTTP requests (`raw: true`, `stream: false`, `temperature: 0.0`, `repeat_penalty: 1.0`)
- **Warm State**: Single warm-up prompt executed after server start; only one runtime loaded at a time to eliminate memory pressure or GPU contention
- **Cold Load**:
  - `go-infer`: Wall time from process start until `GET /health` returns HTTP `200`
  - Ollama: `load_duration` reported on first request after `ollama stop <model>`
- **Exact Parity**: Identical prompt token counts and generated token counts across both runtimes

---

## 1. `qwen4:latest` (57.2B Sparse MoE, `NVFP4` / `MXFP8` / `BF16`, 36 GB)

Runs on `go-infer`'s native sharded safetensors Metal backend ([`pkg/metal/qwen4_metal_darwin.m`](../pkg/metal/qwen4_metal_darwin.m)) with zero-copy `mmap`, `W4A16_NVFP4`, 64-bit `uint2` `MXFP8` loads, zero-atomic expert-grouped MoE prefill, and 2-stage parallel GPU argmax.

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

---

## 2. `qwen3.8:27b` (`qwen35` Hybrid GatedDeltaNet + GQA, GGUF `Q4_K_M`, 17 GB)

Runs on `go-infer`'s GGUF Metal backend ([`pkg/metal/metal_bridge_darwin.m`](../pkg/metal/metal_bridge_darwin.m)) with 100% GPU-resident batched prefill (`metal_forward_qwen35_batch`), `simdgroup_half8x8 → float8x8` batched GEMMs for `Q4_K`/`Q6_K`, branchless `Q4_K` (~293 GB/s) and coalesced `Q6_K` (~315 GB/s) GEMVs, zero-spill `float4` FlashAttention GQA, and coalesced transposed SSM state.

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

## 3. Running Local Benchmarks

Use the included benchmark CLI ([`cmd/bench`](../cmd/bench)) to compare local Ollama vs. `go-infer`:

```bash
go run ./cmd/bench --ollama-model qwen4:latest --max-tokens 64 <path-to-gguf-or-blob>
```

Or query both servers directly via `/api/generate` with `stream: false` and `options: {"temperature": 0.0, "repeat_penalty": 1.0}` to compare `prompt_eval_count`, `prompt_eval_duration`, `eval_count`, and `eval_duration`.

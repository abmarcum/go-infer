# Packaging & Enterprise Deployment Guide

This guide covers deployment options for `go-infer`, including native Linux system packages (`.deb` / `.rpm`), systemd service orchestration, Docker containers, Apple Metal GPU acceleration, and iOS mobile compilation.

---

## 1. Native Linux Distribution Packages (`.deb` & `.rpm`)

`go-infer` includes an in-tree, pure Go universal package generator ([`cmd/package`](../cmd/package)) that creates production-ready Debian and Red Hat packages without requiring external tools like `fpm` or `dpkg-deb`. The builder validates the `version` file as strict semver, compiles binaries with `-trimpath` for reproducible builds, and checks all archive I/O errors.

### Building Packages
```bash
make packages
```
Generated installers are saved to `bin/dist/`:
- `goinfer_0.3.0_amd64.deb` (Ubuntu / Debian x86_64)
- `goinfer_0.3.0_arm64.deb` (Ubuntu / Debian ARM64 / AWS Graviton)
- `goinfer-0.3.0-1.x86_64.rpm` (RHEL / CentOS / Rocky Linux / Fedora)
- `goinfer-0.3.0-1.aarch64.rpm` (RHEL / Fedora ARM64)

### Installing on Ubuntu / Debian
```bash
sudo dpkg -i bin/dist/goinfer_0.3.0_amd64.deb
```

### Installing on RHEL / CentOS / Rocky Linux
```bash
sudo rpm -ivh bin/dist/goinfer-0.3.0-1.x86_64.rpm
```

### Systemd Service Management
The package registers a hardened, sandboxed systemd unit running under a dedicated unprivileged `goinfer` user (`ProtectSystem=full`, `ProtectHome=true`):

```bash
# Configure model file location and listen port
sudo nano /etc/goinfer/goinfer.conf

# Start and enable the service
sudo systemctl enable --now goinfer

# Inspect live status
sudo systemctl status goinfer

# Stream logs
sudo journalctl -u goinfer -f
```

---

## 2. Docker & Container Deployment

### Multi-Stage Container Build
The included [`Dockerfile`](../Dockerfile) uses multi-stage compilation to build a hardened unprivileged container (running with `--cors-origin` disabled by default):

```bash
docker build -t go-infer:latest .
```

### Running with Local Models Mounted
```bash
docker run -d \
  --name goinfer \
  -p 8080:8080 \
  -v $(pwd)/models:/models \
  go-infer:latest --serve :8080 /models/model.gguf
```

### Docker Compose
Deploy instantly with [`docker-compose.yml`](../docker-compose.yml):
```bash
docker compose up -d
```
Access the streaming Web UI dashboard at `http://localhost:8080`.

### Production Networking, TLS/mTLS & Model Pulling
- **Native TLS / mTLS & HTTP/2**: Terminate TLS directly inside `go-infer` using `--tls-cert`, `--tls-key`, and optional `--tls-client-ca` (for mutual TLS). Bind to specific interfaces cleanly using `--serve 127.0.0.1:8080` or `--serve :8443`.
- **Graceful Shutdown**: On `SIGINT` or `SIGTERM` (e.g., `docker stop` or `systemctl stop goinfer`), `go-infer` stops accepting new connections, drains active HTTP requests for up to `15s`, and releases GPU/mmap resources cleanly.
- **Traffic Protection & Proxy Compatibility**: Configure `--rate-limit-rps`, `--rate-limit-burst`, `--queue-timeout` (`503` + `Retry-After`), and `--sse-heartbeat` (`: keep-alive\n\n` during long prefills). All SSE/NDJSON streams send `X-Accel-Buffering: no`, and every response includes `X-Request-ID`.
- **Resumable Parallel Model Downloads (`go-infer pull`)**: Hugging Face downloads use tuned transport timeouts (`30s` dial/header, `15s` TLS handshake, TLS ≥ 1.2), automatically split large models (≥ 16 MiB) across **4 concurrent `Range` connections** (override with `GO_INFER_DOWNLOAD_CONCURRENCY=1..16`), resume interrupted `.part` downloads via HTTP `206 Partial Content`, authenticate gated repos with `HF_TOKEN` / `HUGGING_FACE_HUB_TOKEN` (sent strictly to `huggingface.co`), and verify full-file SHA-256 digests before finalizing.

---

## 3. Apple Metal GPU & Architecture Support

### Automatic Build-Time Hardware Detection
`go-infer` determines compute acceleration automatically during compilation without requiring runtime CLI flags:
- **Apple Silicon macOS (M1/M2/M3/M4):** When compiled on macOS with CGO enabled (the default for `go build` and `make build`), the build activates [`pkg/metal`](../pkg/metal) and [`inference_core.c`](../inference_core.c):
  - **GGUF & Qwen3.5 Metal Backend** ([`pkg/metal/metal_bridge_darwin.m`](../pkg/metal/metal_bridge_darwin.m)): Single-command-buffer concurrent execution with hardware `simdgroup_half8x8 → float8x8` batched GEMMs for `Q4_K`/`Q6_K`, 100% GPU-resident batched prefill (`metal_forward_qwen35_batch`), branchless `Q4_K` (~293 GB/s) and coalesced `Q6_K` (~315 GB/s) GEMVs, zero-spill `float4` register FlashAttention GQA (`head_dim = 64/128/256`), coalesced transposed SSM state, fused `residual + RMSNorm`, 2-stage parallel GPU argmax, and per-request GPU KV-cache isolation.
  - **Qwen4 MoE Safetensors Metal Backend** ([`pkg/metal/qwen4_metal_darwin.m`](../pkg/metal/qwen4_metal_darwin.m)): Dedicated single-command-buffer concurrent pipeline supporting `W4A16_NVFP4`, 64-bit `uint2` `MXFP8` loads, `BF16`, PLE n-gram embeddings, HyperConnections, GatedDeltaNet + QSA sparse indexing, and zero-atomic expert-grouped batched MoE prefill across 256 experts (top-8 active).
  - **Shader Loading Security**: Pre-compiled `.metallib` shaders are loaded only from trusted bundle paths or the explicit opt-in `GO_INFER_METALLIB_PATH` environment variable (relative CWD shader loading is disabled to prevent shader hijacking); otherwise MSL shaders JIT-compile directly from embedded source.
- **Non-Apple Architectures (Linux x86_64, Linux ARM64, Windows, etc.):** When building on or targeting non-Apple operating systems, Go build tags (`//go:build !darwin || !cgo`) automatically substitute [`pkg/metal/metal_fallback.go`](../pkg/metal/metal_fallback.go), [`pkg/metal/qwen4_fallback.go`](../pkg/metal/qwen4_fallback.go), and pure-Go CPU routines. The CPU engine runs on a persistent multi-threaded GEMV worker pool ([`pkg/math/gemv.go`](../pkg/math/gemv.go)) with fused quantized dot products (`Q2_K`, `Q3_K`, `Q4_K`, `Q6_K`), zero-copy Unix `mmap`, and native Win32 read-only `mmap` (`CreateFileMapping` / `MapViewOfFile`) on Windows.

### Model Formats & Zero-Copy Loading
- **GGUF** (`Q2_K`, `Q3_K`, `Q4_0`, `Q4_K`, `Q6_K`, `Q8_0`, `F16`, `F32`): Memory-mapped with strict header/tensor bounds, overflow, and nesting-depth validation (`pkg/gguf`).
- **Sharded Safetensors** (`W4A16_NVFP4`, `MXFP8`, `BF16`, `F16`, `F32`): Zero-copy `mmap` loader (`pkg/safetensors`) that closes shard file descriptors immediately after mapping so 1,100+ shard models hold 0 open FDs.
- **Ollama Model Tags**: Pass an Ollama tag directly (e.g., `--model qwen4:latest` or `--model qwen3.8:27b`) to resolve local Ollama GGUF blobs or sharded safetensors manifests automatically (`pkg/downloader/ollama.go`).

### iOS Mobile Deployment (iPhone 15 Pro / 16 / Apple A17 & A18)
Because the codebase is built in Go + Metal MSL shaders, it compiles directly for iOS ARM64:

```bash
# Compile standalone iOS binary for testing / sideloading
CGO_ENABLED=1 GOOS=ios GOARCH=arm64 go build -o goinfer-ios .

# Or build an iOS .xcframework library via gomobile
gomobile bind -target=ios -o GoInfer.xcframework ./pkg/engine ./pkg/server ./pkg/guardrails
```

---

## 4. Cross-Compilation Reference

Thanks to the zero-dependency standard library design and the non-CGO fallback ([`c_bridge_nocgo.go`](../c_bridge_nocgo.go)), cross-compiling for any target architecture is instant and requires no external toolchains:

```bash
# Build all supported platforms at once
make release
```

Individual platform commands:
```bash
# macOS Apple Silicon (ARM64)
CGO_ENABLED=0 GOOS=darwin GOARCH=arm64 go build -o bin/go-infer-darwin-arm64 .

# macOS Intel (x86_64 / AMD64)
CGO_ENABLED=0 GOOS=darwin GOARCH=amd64 go build -o bin/go-infer-darwin-amd64 .

# Linux (x86_64 / AMD64)
CGO_ENABLED=0 GOOS=linux GOARCH=amd64 go build -o bin/go-infer-linux-amd64 .

# Linux (ARM64 / Graviton / Raspberry Pi)
CGO_ENABLED=0 GOOS=linux GOARCH=arm64 go build -o bin/go-infer-linux-arm64 .

# Windows (x86_64)
CGO_ENABLED=0 GOOS=windows GOARCH=amd64 go build -o bin/go-infer-windows-amd64.exe .
```

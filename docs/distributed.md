# Distributed Multi-Server Inference

`go-infer` supports three distributed coordination architectures designed to overcome memory capacity limits and accelerate generation throughput across multiple machines.

---

## 1. Choosing the Right Architecture

| Architecture | Recommended Network | Primary Use Case | Expected Benefit |
| :--- | :--- | :--- | :--- |
| **Distributed Speculative Decoding** | **Standard LAN / Wi-Fi / 1GbE** | Accelerating a single user's token generation stream | **2.0× – 3.0× faster generation** (60–90+ tok/s) |
| **Pipeline Parallelism (PP)** | **Standard LAN / 1GbE / 10GbE** | Running massive models (70B–405B) exceeding single-host RAM | **Runs huge models across nodes** (1 network hop / token) |
| **Tensor Parallelism (TP)** | **Ultra-low latency (InfiniBand / NVLink)** | Dividing matrix bandwidth on high-speed compute clusters | **1.8× – 2.0× faster GEMV** (requires 80 syncs / token) |

---

## 2. Distributed Speculative Decoding (`--dist-mode=speculative`)

### Architecture
Speculative decoding uses a lightweight "draft" model running on one machine to propose $K$ candidate tokens, while a larger "target" model on a second machine verifies all $K$ candidates in a single parallel forward pass.

```
 [ Node 1: Draft Server (1.5B/3B) ] 
          │  Generates K candidate tokens (120+ tok/s)
          ▼
 [ HTTP POST /v1/dist/speculative-draft ]
          │
          ▼
 [ Node 2: Target Server (8B/70B) ]
          │  Single parallel verification pass (ForwardBatch)
          ▼  Accepts matching tokens; resamples on divergence
 [ Emits verified tokens to client ]
```

### Why It Excels Over Standard LAN/Wi-Fi
Traditional distributed inference requires synchronizing intermediate tensor activations on every single transformer layer or token. Speculative decoding batches proposals over HTTP, requiring only one round-trip every $K$ tokens.

### Configuration & Deployment
```bash
# 1. On Node 1 (Draft Worker): Run draft model server on port 8081
./go-infer --serve :8081 models/llama-3.2-1b-instruct.Q4_K_M.gguf

# 2. On Node 2 (Target Worker): Run target model with speculative acceleration
./go-infer --dist-mode speculative \
  --draft-server http://192.168.1.10:8081 \
  --draft-tokens 4 \
  models/llama-3.1-8b-instruct.Q4_K_M.gguf \
  "Explain general relativity in three sentences."
```

---

## 3. Pipeline Parallelism (`--dist-mode=pipeline`)

### Architecture
Splits the layers of a large neural network sequentially across multiple machines connected over TCP/HTTP.

```
 [ Client Request ] 
         │
         ▼
 [ Node 1: Stage 1 (Layers 0-19) ] 
         │  Streams intermediate hidden activation (~14 KB)
         ▼  (POST /v1/dist/pipeline-forward)
 [ Node 2: Stage 2 (Layers 20-39) ] 
         │  Computes final layers, norm, & output logits
         ▼
 [ Emits generated token ]
```

### Network Overhead
Only **1 network hop per token** (~0.2ms over Gigabit LAN), transferring a small activation vector rather than large weight matrices.

### Configuration & Deployment
```bash
# 1. On Node 2 (Stage 2 - Final Layers):
./go-infer --serve :8082 \
  --dist-mode pipeline \
  --pipeline-layers 20-39 \
  models/llama-3-70b-instruct.Q4_K_M.gguf

# 2. On Node 1 (Stage 1 - Initial Layers):
./go-infer --serve :8081 \
  --dist-mode pipeline \
  --pipeline-layers 0-19 \
  --pipeline-next http://192.168.1.12:8082 \
  models/llama-3-70b-instruct.Q4_K_M.gguf
```

---

## 4. Tensor Parallelism (`--dist-mode=tensor-parallel`)

### Architecture
Horizontally and vertically shards attention and feed-forward weight matrices ($W_q, W_k, W_v, W_o, W_{\text{gate}}, W_{\text{up}}, W_{\text{down}}$) across peer workers. Ranks compute partial dot products concurrently and sum results via `AllReduce`.

### Network Requirements
Requires 2 `AllReduce` synchronizations per transformer layer (e.g. 80 network round-trips per generated token for a 40-layer model). Recommended strictly for ultra-low latency cluster interconnects (InfiniBand / RoCE).

### Configuration & Deployment
```bash
# Worker Rank 0:
./go-infer --dist-mode tensor-parallel \
  --tp-rank 0 \
  --tp-peers "http://10.0.0.1:8080,http://10.0.0.2:8080" \
  models/llama-3-70b.gguf "Your prompt"

# Worker Rank 1:
./go-infer --dist-mode tensor-parallel \
  --tp-rank 1 \
  --tp-peers "http://10.0.0.1:8080,http://10.0.0.2:8080" \
  models/llama-3-70b.gguf "Your prompt"
```

---

## 5. Live Node Topology & Cluster Status Panel

`go-infer` automatically analyzes its active distributed flags and exposes live cluster state through both the HTTP API and the embedded streaming Web UI:

### Web UI Topology Status Card
Located in the sidebar, the topology card dynamically indicates node status:
- **`🟢 Standalone Node`**: Single-node local execution (Metal GPU or CPU). Details show `0 (Local Only)` connected peers.
- **`🌐 Cluster Connected`**: Active participation in distributed speculative decoding, pipeline parallelism, or tensor parallelism. The badge indicates the active distributed mode (`speculative`, `pipeline`, or `tensor-parallel`).
- **Collapsible Drawer**: Expands to display:
  - **Mode**: `Standalone` vs `Cluster Active`
  - **Role**: e.g., `Speculative Decoding Verifier`, `Pipeline Stage (0-19)`, `Tensor Parallel Worker (Rank 0)`
  - **Connected Peers**: List of remote worker addresses (`http://192.168.1.10:8081`)
  - **Backend**: Hardware acceleration engine (`Apple Metal GPU`, `C Core Hybrid`, or `Pure Go (CPU)`)

### API Health Endpoint Cluster Telemetry
Query `GET /health` (with `Authorization: Bearer <token>` if `--api-key` is enabled) to programmatically inspect cluster topology:
```json
{
  "status": "healthy",
  "model": "llama-3.1-8b-instruct.Q4_K_M.gguf",
  "backend": "Apple Metal GPU",
  "cluster": {
    "mode": "cluster",
    "is_standalone": false,
    "dist_mode": "speculative",
    "role": "Speculative Decoding Verifier",
    "backend": "Apple Metal GPU",
    "peers": ["http://192.168.1.10:8081"],
    "connected_count": 1,
    "draft_server": "http://192.168.1.10:8081"
  }
}
```

---

## 6. Wire Protocols, Persistent Streams & Fault Tolerance

`pkg/distributed` and the `/v1/dist/*` server endpoints provide three progressively lower-latency transport tiers and built-in resiliency:

### Compact Binary Tensor Framing (`application/octet-stream`)
- Both `/v1/dist/pipeline-forward` and `/v1/dist/tp-reduce` support an opt-in IEEE-754 little-endian binary codec (`GIB1` header + raw `float32` payload, [`pkg/distributed/binary.go`](../pkg/distributed/binary.go)) alongside standard `application/json`.
- Setting `UseBinary: true` on `PipelineStage` or `TPCoordinator` shrinks tensor payloads by **~2–3×** and eliminates decimal float formatting/parsing overhead while automatically falling back to JSON if a peer responds with `application/json`.
- `TPCoordinator.AllReduce` serializes the outgoing vector **once** prior to parallel fan-out and strictly propagates decode errors or vector-length mismatches instead of silently dropping partial sums.

### Persistent Binary TCP & Unix Domain Socket Streams (`tcp://` / `unix://`)
- For ultra-low-latency Pipeline Parallelism and Tensor Parallelism where per-layer HTTP header overhead matters, [`pkg/distributed/stream_transport.go`](../pkg/distributed/stream_transport.go) provides `StreamServer` and `StreamConnPool` with length-prefixed binary frames (`OpPipelineForward`, `OpTPReduce`, `OpHealth`), `TCP_NODELAY`, and automatic stale-socket reconnection.
- Passing `tcp://host:port` or `unix:///path/to/worker.sock` as `NextURL` or in `Peers` automatically routes RPCs over persistent pooled sockets instead of HTTP.

### Peer Health Checks & Circuit Breaker
- **Health Probes**: Every HTTP node exposes `GET /v1/dist/health`, and `StreamServer` handles `OpHealth` pings. `PeerHealthChecker` ([`pkg/distributed/circuit_breaker.go`](../pkg/distributed/circuit_breaker.go)) supports on-demand and periodic background probing across both HTTP and TCP/UDS peers.
- **Circuit Breaker**: `SpeculativeCoordinator` and `PipelineStage` include a per-peer `CircuitBreaker` (Closed → Open → Half-Open with exponential backoff). When a draft server becomes unreachable, speculative decoding trips Open and falls back immediately to target-only decoding without paying a 10-second HTTP timeout on every token step.

---

## 7. Cluster Security, Connection Pooling & Input Validation

All distributed coordinators (`pkg/distributed`) and `/v1/dist/*` server handlers include built-in production hardening:
- **Bearer Token Propagation**: Pass `--api-key <secret>` or set `GO_INFER_API_KEY` on all nodes; distributed clients automatically attach `Authorization: Bearer <token>` on inter-node RPCs (`/v1/dist/speculative-draft`, `/v1/dist/pipeline-forward`, `/v1/dist/tp-reduce`, `/v1/dist/health`).
- **TLS 1.2+ & Native mTLS**: Servers support `--tls-cert`, `--tls-key`, and `--tls-client-ca` for HTTPS + HTTP/2 and mutual TLS. Distributed HTTP clients enforce `tls.VersionTLS12`, expose `NewClusterHTTPClientWithTLS` for custom CA/client certs, and provide `RequireTLS` to reject plain-HTTP peer URLs.
- **Tuned HTTP/2 Connection Pooling**: Cluster clients use `ForceAttemptHTTP2: true`, `DisableCompression: true` (avoids gzip CPU overhead on LAN float32 vectors), `MaxIdleConnsPerHost: 32`, `30s` TCP keep-alives, automatic response body draining (`drainAndClose`) on error paths to preserve keep-alive sockets, and `32 MiB` response body caps.
- **Request Validation & Bounds**: Server `/v1/dist/*` handlers enforce bounded request bodies (10–16 MiB), validate layer ranges, activation vector dimensions, and draft token counts (`1..16`), decode payloads prior to acquiring engine locks, and support context-aware cancellation while queued.

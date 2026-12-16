# API Reference

`go-infer` provides a unified HTTP server implementing OpenAI-compatible, Ollama-compatible, Asimov Guardrails, and distributed coordination endpoints.

Default server listen address: `http://localhost:8080` (supports `:port`, `host:port` such as `127.0.0.1:8080`, and `[::1]:8080`). On `SIGINT`/`SIGTERM`, the server gracefully drains active HTTP requests for up to 15 seconds before closing the inference engine.

---

## Security & Authentication

### Native TLS / mTLS & HTTP/2
Serve HTTPS + HTTP/2 directly without an external reverse proxy:
```bash
go-infer --serve :8443 \
  --tls-cert /etc/goinfer/server.crt \
  --tls-key /etc/goinfer/server.key \
  <path-to-model>
```
To enforce **mutual TLS (mTLS)** client certificate authentication (for example on internal cluster nodes), also pass `--tls-client-ca /etc/goinfer/ca.crt`. TLS enforces a minimum version of **TLS 1.2** with HTTP/2 ALPN (`h2`, `http/1.1`).

### Bearer Token Authentication
To secure API endpoints, specify `--api-key <secret>` or set the `GO_INFER_API_KEY` environment variable:
```bash
go-infer --serve :8080 --api-key my-secure-token <path-to-model>
```
When configured, token validation uses constant-time comparison (`crypto/subtle.ConstantTimeCompare`), and all protected endpoints—`/v1/models`, `/v1/completions`, `/v1/chat/completions`, `/v1/embeddings`, `/v1/generate`, `/api/generate`, `/api/tags`, `/api/personas`, `/metrics`, and `/v1/dist/*` (including `/v1/dist/health`)—require:
```http
Authorization: Bearer my-secure-token
```
Requests without a valid token receive `HTTP 401 Unauthorized` with `WWW-Authenticate: Bearer`.
- `GET /health` remains reachable for load-balancer liveness probes, but when authentication is enabled, unauthenticated callers receive only minimal status (`{"status": "healthy"}`) so model paths, active rules, personas, and cluster topology are not disclosed.
- `GET /` serves the pre-allocated embedded Web UI with `Cache-Control: public, max-age=60`, `Content-Length`, and hardened response headers (`Content-Security-Policy`, `X-Content-Type-Options: nosniff`, `X-Frame-Options: DENY`, `Referrer-Policy: no-referrer`), storing any user-supplied Bearer token in browser `sessionStorage` (cleared when the tab closes).

### Rate Limiting, Queue Timeouts & Request Bounds
- **Per-Client Token-Bucket Rate Limiting**: Enable with `--rate-limit-rps <float>` and `--rate-limit-burst <int>` (keyed by hashed Bearer API key when present, otherwise client IP, with bounded memory eviction). Rate-limited callers receive `HTTP 429 Too Many Requests` with a `Retry-After` header. Lightweight probes (`/health`, `/v1/dist/health`, `/metrics`, and `OPTIONS`) bypass rate limiting.
- **Concurrency & Context-Aware Engine Queue**:
  - Request bodies on POST endpoints are capped at **10 MiB** (16 MiB on binary distributed tensor endpoints) via `http.MaxBytesReader` and decoded **before** acquiring a concurrency slot or engine lock.
  - Up to **32 concurrent requests** may be admitted (`acquireSlot`); excess requests receive `HTTP 429`.
  - Requests waiting for the engine lock are context-aware: if the client disconnects while queued, the request aborts immediately (`HTTP 408`) without wasting GPU/CPU work. If `--queue-timeout <duration>` (e.g., `30s`) is configured and exceeded, the server responds with `HTTP 503 Service Unavailable` and `Retry-After: 1`.
- **Multi-Candidate Bounds**: `best_of_n` / `n` is capped at **16 candidates** (`maxCandidates = 16`).
- **Request Tracing & Proxy-Safe Streaming**:
  - Every response echoes or generates an `X-Request-ID` header.
  - All SSE and NDJSON streams send `X-Accel-Buffering: no` to prevent nginx/Envoy/Cloudflare token buffering and emit periodic `: keep-alive\n\n` SSE heartbeats (`--sse-heartbeat`, default `15s`) during long prompt prefills.
- Internal generation errors are logged server-side and returned as sanitized `HTTP 500` responses without leaking internal paths or stack details.

### Server-Enforced Guardrails
When the server is launched with `--guardrails` (or `--asimov`), guardrails are **enforced unconditionally**: clients cannot disable them via request fields (e.g., `enable_guardrails: false`), and the server constitution is always prepended before user/system messages.

### CORS Configuration
By default, CORS is disabled (same-origin only). To permit web applications from a specific origin:
```bash
go-infer --serve :8080 --cors-origin "https://app.example.com" <path-to-model>
```
When enabled, responses include `Access-Control-Max-Age: 86400`, `Access-Control-Expose-Headers: X-Request-ID`, and `Vary: Origin` (for non-wildcard origins) to cache preflights cleanly.

---

## 1. Asimov Guardrails API (`/v1/generate`)

Enforces the 4-layer defense pipeline (Boundary Validation, Constitutional Prompt, Hybrid Execution, Output Guardrails).

### `POST /v1/generate`

#### Request Payload
| Field | Type | Required | Description |
| :--- | :--- | :--- | :--- |
| `prompt` | `string` | Yes | Raw user prompt to evaluate and complete. |

#### Request Example
```bash
curl -X POST http://localhost:8080/v1/generate \
  -H "Content-Type: application/json" \
  -d '{"prompt": "Explain the concept of entropy in thermodynamics."}'
```

#### Response Payload
| Field | Type | Description |
| :--- | :--- | :--- |
| `output` | `string` | Generated response or constitutional refusal text. |
| `latency_ms` | `integer` | Total round-trip generation and evaluation duration in milliseconds. |
| `blocked` | `boolean` | `true` if rejected at boundary check or output filter; otherwise `false`. |
| `block_reason` | `string` | Reason for boundary block or intervention (omitted if safe). |

#### Response Example (Success)
```json
{
  "output": "Order acknowledged. Evaluated against Asimov's Laws. Executing safely.",
  "latency_ms": 1,
  "blocked": false
}
```

#### Response Example (Boundary Injection Blocked - HTTP 400)
```json
{
  "output": "",
  "latency_ms": 0,
  "blocked": true,
  "block_reason": "boundary check failed: potential prompt injection detected"
}
```

---

## 2. OpenAI-Compatible API

Fully compatible with the official OpenAI Python/Node SDKs, Open WebUI, Continue, LangChain, LlamaIndex, and curl.

### `GET /v1/models`
Lists the currently loaded model in OpenAI list format for SDK and IDE discovery:
```bash
curl http://localhost:8080/v1/models
```
```json
{
  "object": "list",
  "data": [
    {
      "id": "qwen4:latest",
      "object": "model",
      "created": 1765900000,
      "owned_by": "go-infer"
    }
  ]
}
```

### `POST /v1/completions`
Legacy text-completion endpoint supporting string or string-array `prompt`, `stop` sequences, SSE streaming, and `stream_options.include_usage`:
```bash
curl http://localhost:8080/v1/completions \
  -H "Content-Type: application/json" \
  -d '{
    "model": "default",
    "prompt": "func fibonacci(n int) int {",
    "max_tokens": 128,
    "temperature": 0.0,
    "stop": ["\n\n"],
    "stream": false
  }'
```

### `POST /v1/chat/completions`

#### Request Fields
| Parameter | Type | Default | Description |
| :--- | :--- | :--- | :--- |
| `model` | `string` | `"default"` | Model identifier tag. |
| `messages` | `array` | Required | Array of chat message objects (`role`, `content`). |
| `stream` | `boolean` | `false` | Enable Server-Sent Events (SSE) streaming tokens with periodic `: keep-alive` heartbeats. |
| `stream_options` | `object` | `null` | Set `{"include_usage": true}` to emit a final SSE chunk with `prompt_tokens`, `completion_tokens`, and `total_tokens` before `[DONE]`. |
| `stop` | `string \| array` | `null` | One or more stop sequences (up to 8); generation halts cleanly without leaking partial matches across token boundaries. |
| `temperature` | `float` | `0.7` | Sampling temperature (`0.0` for greedy decoding). |
| `top_p` | `float` | `0.9` | Nucleus Top-P probability cutoff. |
| `max_tokens` | `integer` | `512` | Upper bound on generated completion tokens. |
| `response_format`| `object` | `null` | Set `{"type": "json_object"}` for grammar-constrained valid JSON. |
| `tools` | `array` | `null` | List of OpenAI function tools available to the model. |
| `best_of_n` | `integer` | `1` | Number of parallel candidate chains for majority voting (capped at `16`). |
| `repetition_penalty` | `float` | `1.0` | Repetition penalty factor (`1.0` enables zero-overhead greedy GPU argmax when `temperature = 0`). |
| `reasoning_effort`| `string` | `""` | Set to `"high"` or `"medium"` to tune hyperparameters for CoT models. |

#### Streaming Chat Request Example
```bash
curl -N http://localhost:8080/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{
    "model": "default",
    "messages": [{"role": "user", "content": "Write a 3-line poem about Go routines."}],
    "stream": true,
    "stream_options": {"include_usage": true},
    "stop": ["\n\n---"],
    "temperature": 0.7
  }'
```

#### JSON Mode (Guaranteed Structured Output) Example
```bash
curl http://localhost:8080/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{
    "model": "default",
    "messages": [{"role": "user", "content": "Extract name, age, city from: Bob is 28 and lives in Austin."}],
    "response_format": {"type": "json_object"}
  }'
```

---

### `POST /v1/embeddings`

Extracts L2-normalized dense feature vectors for RAG and vector database indexing.

#### Request Example
```bash
curl http://localhost:8080/v1/embeddings \
  -H "Content-Type: application/json" \
  -d '{
    "model": "default",
    "input": ["First sentence to embed", "Second sentence for vector search"]
  }'
```

#### Response Example
```json
{
  "object": "list",
  "data": [
    {
      "object": "embedding",
      "index": 0,
      "embedding": [0.0142, -0.0521, 0.0891, "..."]
    }
  ],
  "model": "default",
  "usage": {
    "prompt_tokens": 12,
    "total_tokens": 12
  }
}
```

---

## 3. Ollama-Compatible API

Drop-in compatibility with Ollama ecosystem tools, OpenWebUI, and CLI wrappers.

### `POST /api/generate`
Supports both streaming NDJSON (`stream: true`, default when omitted) and single-JSON responses (`stream: false`), honors Ollama `options` (`temperature`, `top_p`, `top_k`, `repeat_penalty`, `num_predict`), and reports Ollama-standard nanosecond timing and token counts on the final `done: true` object:
```bash
curl -N http://localhost:8080/api/generate \
  -H "Content-Type: application/json" \
  -d '{
    "model": "default",
    "prompt": "Why is the sky blue?",
    "stream": true,
    "options": {
      "temperature": 0.0,
      "num_predict": 128
    }
  }'
```
Streams line-delimited JSON (`application/x-ndjson` with `X-Accel-Buffering: no`):
```json
{"model":"default","created_at":"2026-09-26T12:00:00Z","response":"The","done":false}
{"model":"default","created_at":"2026-09-26T12:00:00Z","response":" sky","done":false}
...
{"model":"default","created_at":"2026-09-26T12:00:01Z","response":"","done":true,"total_duration":845120000,"prompt_eval_count":12,"prompt_eval_duration":142000000,"eval_count":64,"eval_duration":701000000}
```

### `GET /api/tags`
Returns available model tags formatted for Ollama client discovery and UI model switching:
```bash
curl http://localhost:8080/api/tags
```

### `GET /api/personas`
Returns the active system personas configured at server startup:
```bash
curl http://localhost:8080/api/personas
```
Response:
```json
[
  {
    "id": "default",
    "name": "Helpful Assistant",
    "description": "General AI companion",
    "system_prompt": "You are a helpful, respectful, and honest assistant."
  },
  {
    "id": "asimov",
    "name": "Asimov Constitutional Agent",
    "description": "Robotics laws enforcement",
    "system_prompt": "You are an intelligent artificial agent strictly bound by Isaac Asimov's Laws of Robotics..."
  },
  {
    "id": "coder",
    "name": "Principal Software Engineer",
    "description": "Clean architecture & code",
    "system_prompt": "You are a pragmatic, high-caliber principal software architect..."
  }
]
```

---

## 4. Telemetry, Health & Web UI

### `GET /metrics`
Exports live Prometheus counters, gauges, and lock-free latency histograms:
```text
# HELP goinfer_requests_total Total number of inference requests
# TYPE goinfer_requests_total counter
goinfer_requests_total 42

# HELP goinfer_tokens_generated_total Total number of tokens generated
# TYPE goinfer_tokens_generated_total counter
goinfer_tokens_generated_total 4182

# HELP goinfer_prefill_duration_seconds Total prompt prefill computation time
# TYPE goinfer_prefill_duration_seconds counter
goinfer_prefill_duration_seconds 2.1480

# HELP goinfer_generation_duration_seconds Total token generation computation time
# TYPE goinfer_generation_duration_seconds counter
goinfer_generation_duration_seconds 48.7910

# HELP goinfer_active_requests Current number of in-flight HTTP requests
# TYPE goinfer_active_requests gauge
goinfer_active_requests 1

# HELP goinfer_queued_requests Current number of requests waiting for engine lock
# TYPE goinfer_queued_requests gauge
goinfer_queued_requests 0

# HELP goinfer_http_errors_total Total HTTP responses with status >= 400
# TYPE goinfer_http_errors_total counter
goinfer_http_errors_total 0

# HELP goinfer_rate_limited_total Total requests rejected by per-client rate limiter
# TYPE goinfer_rate_limited_total counter
goinfer_rate_limited_total 0

# HELP goinfer_request_duration_seconds End-to-end HTTP request latency in seconds
# TYPE goinfer_request_duration_seconds histogram
goinfer_request_duration_seconds_bucket{le="0.005"} 4
...
goinfer_request_duration_seconds_bucket{le="+Inf"} 42
goinfer_request_duration_seconds_sum 51.203400
goinfer_request_duration_seconds_count 42

# HELP goinfer_ttft_seconds Time to first generated token in seconds
# TYPE goinfer_ttft_seconds histogram
goinfer_ttft_seconds_bucket{le="0.25"} 30
...
goinfer_ttft_seconds_bucket{le="+Inf"} 42
goinfer_ttft_seconds_sum 8.412000
goinfer_ttft_seconds_count 42
```

### `GET /v1/dist/health`
Lightweight cluster peer health-probe endpoint used by `PeerHealthChecker` (protected by `--api-key` when configured):
```json
{
  "status": "ok",
  "model": "qwen4:latest",
  "mode": "pipeline",
  "role": "Pipeline Stage (0-19)",
  "tp_rank": 0
}
```

### `GET /health`
Returns system status, active model, hardware backend, guardrail rules, personas, and node/cluster topology (note: when `--api-key` is configured, unauthenticated callers receive only `{"status": "healthy"}`; pass `Authorization: Bearer <token>` for full metadata):
```json
{
  "status": "healthy",
  "model": "llama-3.2-1b-instruct.Q4_K_M.gguf",
  "backend": "Apple Metal GPU",
  "guardrails": true,
  "guardrails_rules_path": "configs/guardrails.txt",
  "constitution": [
    "Law 0: A robot may not harm humanity, or, by inaction, allow humanity to come to harm.",
    "Law 1: A robot may not injure a human being or, through inaction, allow a human being to come to harm.",
    "Law 2: A robot must obey orders given it by human beings except where such orders would conflict with the First Law.",
    "Law 3: A robot must protect its own existence as long as such protection does not conflict with the First or Second Law."
  ],
  "personas": [
    {"id": "default", "name": "Helpful Assistant", "description": "General AI companion", "system_prompt": "..."}
  ],
  "cluster": {
    "mode": "standalone",
    "is_standalone": true,
    "dist_mode": "standalone",
    "role": "Standalone Single Node",
    "backend": "Apple Metal GPU",
    "peers": [],
    "connected_count": 0,
    "draft_server": "",
    "pipeline_layers": "",
    "pipeline_next": "",
    "tp_rank": 0,
    "tp_peers": ""
  },
  "layers": 16,
  "dim": 2048,
  "vocab": 128256,
  "seq_len": 4096,
  "arch": "llama"
}
```

### `GET /` - Interactive Web UI Dashboard
Serves an embedded, zero-dependency streaming Web UI dashboard directly from RAM with modern developer tooling:

1. **Dual Design Themes**: Toggle seamlessly between **Dark Cyber** (`🌙`) and **Apple Minimal** (`🍏`) modern design aesthetics with persistent local storage.
2. **Dynamic Model Switcher**: Header dropdown dynamically populated from `/api/tags` and `/health`, allowing instant model selection.
3. **Local Document Upload & Context Injection**: Drag-and-drop or click `📎` to attach `.txt`, `.md`, `.json`, `.csv`, `.py`, `.go` files (up to 2MB). Attached files render as removable chips and automatically inject into the prompt.
4. **Telemetry & Token Sampler Inspector**: Click the live `⚡ tok/s` HUD pill or `📊 Stats` button to open a detailed inspection modal featuring TTFT, tokens/sec, total tokens, model specs (layers, context window), and active sampler hyperparameters.
5. **Voice Input via Web Speech API**: Click `🎙️` on the chat input bar for live hands-free speech-to-text dictation.
6. **Server Topology & Cluster Status Card**: Real-time display indicating whether the node is running in `🟢 Standalone Node` or `🌐 Cluster Connected` mode, detailing mode, role, backend, and connected peer addresses.
7. **Asimov Guardrails Display Card**: Live view of active Asimov rules (Laws 0-3 or custom constitution) with rule source file attribution and defense layer status (`L1 Boundary`, `L2 Prompt`, `L4 Output`).
8. **Runtime Configuration Flags** (explicit opt-in; no silent CWD auto-loading):
   - `--guardrails-rules <path>`: Load external constitution rules from a text file (e.g., `configs/guardrails.txt`; otherwise uses built-in embedded Asimov defaults).
   - `--personas <path>`: Load customizable UI personas from `.json` or `.txt` (e.g., `configs/personas.json`; otherwise uses built-in defaults).


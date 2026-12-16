package server

import (
	"crypto/subtle"
	_ "embed"
	"encoding/json"
	"fmt"
	"go-inference/pkg/engine"
	"go-inference/pkg/guardrails"
	"go-inference/pkg/metal"
	"go-inference/pkg/reasoning"
	"go-inference/pkg/sampler"
	"log"
	"net/http"
	"os"
	"path/filepath"
	"strings"
	"sync"
	"sync/atomic"
	"time"
)

//go:embed web/ui.html
var webUIHTML string

// Server handles OpenAI, Ollama, and Web UI HTTP requests with security and rate limiting.
type Server struct {
	Engine     *engine.Engine
	ModelName  string
	Port       string
	CORSOrigin string
	APIKey     string

	// Concurrency & Mutex synchronization
	engineMutex sync.Mutex
	semOnce     sync.Once
	sem         chan struct{}

	// Guardrails and Hybrid C-Core execution
	EnableGuardrails bool
	CoreGenerator    func(prompt string) (string, error)

	// Distributed inference topology
	DistMode       string
	DraftServer    string
	DraftTokens    int
	PipelineLayers string
	PipelineNext   string
	TPRank         int
	TPPeers        string

	// Runtime UI Personas & Guardrails Configuration
	Personas       []Persona
	PersonasPath   string
	GuardrailsPath string

	// Telemetry & Metrics Counters
	RequestsTotal    uint64
	TokensTotal      uint64
	PrefillMillis    uint64
	GenerationMillis uint64
}

// NewServer creates a new HTTP server instance with safe concurrency limits.
func NewServer(eng *engine.Engine, modelName, port string) *Server {
	if !strings.HasPrefix(port, ":") {
		port = ":" + port
	}
	return &Server{
		Engine:     eng,
		ModelName:  modelName,
		Port:       port,
		CORSOrigin: "", // secure default: no open wildcard unless explicitly set
		DistMode:   "standalone",
		Personas:   DefaultPersonas(),
		sem:        make(chan struct{}, 32),
	}
}

// ResponseFormat defines structured output mode (e.g. json_object).
type ResponseFormat struct {
	Type string `json:"type"`
}

// Tool represents an OpenAI tool specification.
type Tool struct {
	Type     string       `json:"type"`
	Function ToolFunction `json:"function"`
}

type ToolFunction struct {
	Name        string      `json:"name"`
	Description string      `json:"description,omitempty"`
	Parameters  interface{} `json:"parameters,omitempty"`
}

type ToolCall struct {
	ID       string           `json:"id"`
	Type     string           `json:"type"`
	Function ToolCallFunction `json:"function"`
}

type ToolCallFunction struct {
	Name      string `json:"name"`
	Arguments string `json:"arguments"`
}

// OpenAI API Types
type OpenAIChatRequest struct {
	Model           string               `json:"model"`
	Messages        []engine.ChatMessage `json:"messages"`
	Stream          bool                 `json:"stream"`
	Temperature     float32              `json:"temperature"`
	TopP            float32              `json:"top_p"`
	MaxTokens       int                  `json:"max_tokens"`
	ResponseFormat  *ResponseFormat      `json:"response_format,omitempty"`
	Tools           []Tool               `json:"tools,omitempty"`
	ToolChoice      interface{}          `json:"tool_choice,omitempty"`
	N               int                  `json:"n,omitempty"`
	BestOfN           int                  `json:"best_of_n,omitempty"`
	ReasoningEffort   string               `json:"reasoning_effort,omitempty"`
	RepetitionPenalty float32              `json:"repetition_penalty,omitempty"`
	EnableGuardrails  *bool                `json:"enable_guardrails,omitempty"`
}

type OpenAIStreamChunk struct {
	ID      string              `json:"id"`
	Object  string              `json:"object"`
	Created int64               `json:"created"`
	Model   string              `json:"model"`
	Choices []OpenAIChoiceChunk `json:"choices"`
}

type OpenAIChoiceChunk struct {
	Index        int         `json:"index"`
	Delta        OpenAIDelta `json:"delta"`
	FinishReason *string     `json:"finish_reason"`
}

type OpenAIDelta struct {
	Role             string     `json:"role,omitempty"`
	Content          string     `json:"content,omitempty"`
	ReasoningContent string     `json:"reasoning_content,omitempty"`
	ToolCalls        []ToolCall `json:"tool_calls,omitempty"`
}

type OpenAIChatResponse struct {
	ID      string         `json:"id"`
	Object  string         `json:"object"`
	Created int64          `json:"created"`
	Model   string         `json:"model"`
	Choices []OpenAIChoice `json:"choices"`
	Usage   OpenAIUsage    `json:"usage"`
}

type OpenAIChoice struct {
	Index        int               `json:"index"`
	Message      OpenAIChatMessage `json:"message"`
	FinishReason string            `json:"finish_reason"`
}

type OpenAIChatMessage struct {
	Role             string     `json:"role"`
	Content          string     `json:"content"`
	ReasoningContent string     `json:"reasoning_content,omitempty"`
	ToolCalls        []ToolCall `json:"tool_calls,omitempty"`
}

type OpenAIUsage struct {
	PromptTokens     int `json:"prompt_tokens"`
	CompletionTokens int `json:"completion_tokens"`

	TotalTokens      int `json:"total_tokens"`
}

// Embeddings API Types
type OpenAIEmbeddingRequest struct {
	Input interface{} `json:"input"` // string or []string
	Model string      `json:"model"`
}

type OpenAIEmbeddingData struct {
	Object    string    `json:"object"`
	Embedding []float32 `json:"embedding"`
	Index     int       `json:"index"`
}

type OpenAIEmbeddingResponse struct {
	Object string                `json:"object"`
	Data   []OpenAIEmbeddingData `json:"data"`
	Model  string                `json:"model"`
	Usage  OpenAIUsage           `json:"usage"`
}

// Ollama API Types
type OllamaGenerateRequest struct {
	Model  string `json:"model"`
	Prompt string `json:"prompt"`
	Stream bool   `json:"stream"`
}

type OllamaGenerateChunk struct {
	Model     string `json:"model"`
	CreatedAt string `json:"created_at"`
	Response  string `json:"response"`
	Done      bool   `json:"done"`
}

// Handler returns the configured http.Handler with all API and UI endpoints registered.
func (s *Server) Handler() http.Handler {
	mux := http.NewServeMux()

	// Web UI & Metrics
	mux.HandleFunc("/", s.handleWebUI)
	mux.HandleFunc("/metrics", s.handleMetrics)
	mux.HandleFunc("/health", s.handleHealth)

	// OpenAI Endpoints
	mux.HandleFunc("/v1/chat/completions", s.handleOpenAIChatCompletions)
	mux.HandleFunc("/v1/embeddings", s.handleOpenAIEmbeddings)

	// Asimov Guardrails Endpoint
	mux.HandleFunc("/v1/generate", s.handleGuardrailsGenerate)

	// Ollama Endpoints
	mux.HandleFunc("/api/generate", s.handleOllamaGenerate)
	mux.HandleFunc("/api/tags", s.handleOllamaTags)
	mux.HandleFunc("/api/personas", s.handlePersonas)

	// Distributed inference endpoints
	mux.HandleFunc("/v1/dist/pipeline-forward", s.handlePipelineForward)
	mux.HandleFunc("/v1/dist/speculative-draft", s.handleSpeculativeDraft)
	mux.HandleFunc("/v1/dist/tp-reduce", s.handleTPReduce)

	return mux
}

// Start launches the HTTP API server with secure timeouts and telemetry.
func (s *Server) Start() error {
	srv := &http.Server{
		Addr:              s.Port,
		Handler:           s.Handler(),
		ReadHeaderTimeout: 10 * time.Second,
		IdleTimeout:       60 * time.Second,
		MaxHeaderBytes:    1 << 20,
	}

	log.Printf("Server listening on http://0.0.0.0%s (Model: %s)", s.Port, s.ModelName)
	return srv.ListenAndServe()
}

func (s *Server) setCORS(w http.ResponseWriter) {
	origin := strings.TrimSpace(s.CORSOrigin)
	if origin == "" {
		return
	}
	w.Header().Set("Access-Control-Allow-Origin", origin)
	w.Header().Set("Access-Control-Allow-Methods", "GET, POST, OPTIONS")
	w.Header().Set("Access-Control-Allow-Headers", "Content-Type, Authorization")
}

func (s *Server) isAuthenticated(r *http.Request) bool {
	if s.APIKey == "" {
		return true
	}
	authHeader := strings.TrimSpace(r.Header.Get("Authorization"))
	if len(authHeader) < 7 || !strings.EqualFold(authHeader[:7], "Bearer ") {
		return false
	}
	token := strings.TrimSpace(authHeader[7:])
	return subtle.ConstantTimeCompare([]byte(token), []byte(s.APIKey)) == 1
}

func (s *Server) checkAuth(w http.ResponseWriter, r *http.Request) bool {
	if s.APIKey == "" {
		return true
	}
	authHeader := r.Header.Get("Authorization")
	if authHeader == "" {
		w.Header().Set("WWW-Authenticate", "Bearer")
		http.Error(w, "Unauthorized: missing Authorization header", http.StatusUnauthorized)
		return false
	}
	if !s.isAuthenticated(r) {
		w.Header().Set("WWW-Authenticate", "Bearer")
		http.Error(w, "Unauthorized: invalid API key", http.StatusUnauthorized)
		return false
	}
	return true
}

func (s *Server) acquireSlot(w http.ResponseWriter) bool {
	s.semOnce.Do(func() {
		if s.sem == nil {
			s.sem = make(chan struct{}, 32)
		}
	})
	select {
	case s.sem <- struct{}{}:
		return true
	default:
		http.Error(w, "Too Many Requests: server concurrency limit reached", http.StatusTooManyRequests)
		return false
	}
}

func (s *Server) releaseSlot() {
	if s.sem != nil {
		select {
		case <-s.sem:
		default:
		}
	}
}

func (s *Server) handleWebUI(w http.ResponseWriter, r *http.Request) {
	if r.URL.Path != "/" && r.URL.Path != "/ui" {
		http.NotFound(w, r)
		return
	}
	w.Header().Set("Content-Type", "text/html; charset=utf-8")
	w.Header().Set("X-Content-Type-Options", "nosniff")
	w.Header().Set("X-Frame-Options", "DENY")
	w.Header().Set("Referrer-Policy", "no-referrer")
	w.Header().Set("Content-Security-Policy", "default-src 'self'; script-src 'self' 'unsafe-inline'; style-src 'self' 'unsafe-inline'; img-src 'self' data:; connect-src 'self'; frame-ancestors 'none'")
	w.WriteHeader(http.StatusOK)
	w.Write([]byte(webUIHTML))
}

func (s *Server) handleMetrics(w http.ResponseWriter, r *http.Request) {
	if !s.checkAuth(w, r) {
		return
	}
	w.Header().Set("Content-Type", "text/plain; version=0.0.4")
	reqs := atomic.LoadUint64(&s.RequestsTotal)
	toks := atomic.LoadUint64(&s.TokensTotal)
	prefillMs := atomic.LoadUint64(&s.PrefillMillis)
	genMs := atomic.LoadUint64(&s.GenerationMillis)

	fmt.Fprintf(w, "# HELP goinfer_requests_total Total number of inference requests\n")
	fmt.Fprintf(w, "# TYPE goinfer_requests_total counter\n")
	fmt.Fprintf(w, "goinfer_requests_total %d\n", reqs)

	fmt.Fprintf(w, "# HELP goinfer_tokens_generated_total Total number of tokens generated\n")
	fmt.Fprintf(w, "# TYPE goinfer_tokens_generated_total counter\n")
	fmt.Fprintf(w, "goinfer_tokens_generated_total %d\n", toks)

	fmt.Fprintf(w, "# HELP goinfer_prefill_duration_seconds Total prompt prefill computation time\n")
	fmt.Fprintf(w, "# TYPE goinfer_prefill_duration_seconds counter\n")
	fmt.Fprintf(w, "goinfer_prefill_duration_seconds %.4f\n", float64(prefillMs)/1000.0)

	fmt.Fprintf(w, "# HELP goinfer_generation_duration_seconds Total token generation computation time\n")
	fmt.Fprintf(w, "# TYPE goinfer_generation_duration_seconds counter\n")
	fmt.Fprintf(w, "goinfer_generation_duration_seconds %.4f\n", float64(genMs)/1000.0)
}

func (s *Server) handleOpenAIEmbeddings(w http.ResponseWriter, r *http.Request) {
	s.setCORS(w)
	if r.Method == http.MethodOptions {
		w.WriteHeader(http.StatusOK)
		return
	}
	if r.Method != http.MethodPost {
		http.Error(w, "Method not allowed", http.StatusMethodNotAllowed)
		return
	}

	if !s.checkAuth(w, r) {
		return
	}

	r.Body = http.MaxBytesReader(w, r.Body, 10*1024*1024)
	var req OpenAIEmbeddingRequest
	if err := json.NewDecoder(r.Body).Decode(&req); err != nil {
		http.Error(w, fmt.Sprintf("invalid json: %v", err), http.StatusBadRequest)
		return
	}

	var inputs []string
	switch v := req.Input.(type) {
	case string:
		inputs = []string{v}
	case []interface{}:
		for _, item := range v {
			if str, ok := item.(string); ok {
				inputs = append(inputs, str)
			}
		}
	default:
		http.Error(w, "input must be a string or array of strings", http.StatusBadRequest)
		return
	}

	if len(inputs) == 0 {
		http.Error(w, "input cannot be empty", http.StatusBadRequest)
		return
	}

	if !s.acquireSlot(w) {
		return
	}
	defer s.releaseSlot()

	s.engineMutex.Lock()
	defer s.engineMutex.Unlock()

	if s.Engine == nil {
		http.Error(w, "embeddings not supported: engine not initialized", http.StatusNotImplemented)
		return
	}

	totalPromptTokens := 0
	var dataItems []OpenAIEmbeddingData

	for idx, text := range inputs {
		vec, numTokens, err := s.Engine.Embed(text)
		if err != nil {
			log.Printf("Embedding error: %v", err)
			http.Error(w, "Internal embedding error", http.StatusInternalServerError)
			return
		}
		totalPromptTokens += numTokens
		dataItems = append(dataItems, OpenAIEmbeddingData{
			Object:    "embedding",
			Embedding: vec,
			Index:     idx,
		})
	}

	resp := OpenAIEmbeddingResponse{
		Object: "list",
		Data:   dataItems,
		Model:  s.ModelName,
		Usage: OpenAIUsage{
			PromptTokens: totalPromptTokens,
			TotalTokens:  totalPromptTokens,
		},
	}

	w.Header().Set("Content-Type", "application/json")
	json.NewEncoder(w).Encode(resp)
}

func (s *Server) handlePipelineForward(w http.ResponseWriter, r *http.Request) {
	s.setCORS(w)
	if r.Method == http.MethodOptions {
		w.WriteHeader(http.StatusOK)
		return
	}
	if r.Method != http.MethodPost {
		http.Error(w, "Method not allowed", http.StatusMethodNotAllowed)
		return
	}

	if !s.checkAuth(w, r) {
		return
	}

	r.Body = http.MaxBytesReader(w, r.Body, 10*1024*1024)

	var req struct {
		TokenID    int       `json:"token_id"`
		Pos        int       `json:"pos"`
		StartLayer int       `json:"start_layer"`
		EndLayer   int       `json:"end_layer"`
		Activation []float32 `json:"activation"`
		IsFinal    bool      `json:"is_final"`
	}

	if err := json.NewDecoder(r.Body).Decode(&req); err != nil {
		http.Error(w, err.Error(), http.StatusBadRequest)
		return
	}
	if req.Pos < 0 {
		http.Error(w, "pos must be non-negative", http.StatusBadRequest)
		return
	}

	if !s.acquireSlot(w) {
		return
	}
	defer s.releaseSlot()

	s.engineMutex.Lock()
	defer s.engineMutex.Unlock()

	if s.Engine == nil {
		http.Error(w, "engine not initialized", http.StatusInternalServerError)
		return
	}
	if len(req.Activation) != s.Engine.Config.Dim {
		http.Error(w, fmt.Sprintf("activation length %d does not match model dim %d", len(req.Activation), s.Engine.Config.Dim), http.StatusBadRequest)
		return
	}
	if req.StartLayer < 0 || req.EndLayer < req.StartLayer || req.EndLayer >= s.Engine.Config.NumLayers {
		http.Error(w, "invalid layer range", http.StatusBadRequest)
		return
	}

	kv := s.Engine.NewKVCache()
	outAct := s.Engine.ForwardLayerRange(req.Activation, req.StartLayer, req.EndLayer, req.Pos, kv)

	w.Header().Set("Content-Type", "application/json")
	if req.IsFinal {
		logits := s.Engine.ForwardLogits(outAct)
		json.NewEncoder(w).Encode(map[string]interface{}{
			"logits":   logits,
			"is_final": true,
		})
	} else {
		json.NewEncoder(w).Encode(map[string]interface{}{
			"activation": outAct,
			"is_final":   false,
		})
	}
}

func (s *Server) handleSpeculativeDraft(w http.ResponseWriter, r *http.Request) {
	s.setCORS(w)
	if r.Method == http.MethodOptions {
		w.WriteHeader(http.StatusOK)
		return
	}
	if r.Method != http.MethodPost {
		http.Error(w, "Method not allowed", http.StatusMethodNotAllowed)
		return
	}

	if !s.checkAuth(w, r) {
		return
	}

	r.Body = http.MaxBytesReader(w, r.Body, 10*1024*1024)

	var req struct {
		Tokens    []int `json:"tokens"`
		NumTokens int   `json:"num_tokens"`
	}

	if err := json.NewDecoder(r.Body).Decode(&req); err != nil {
		http.Error(w, err.Error(), http.StatusBadRequest)
		return
	}

	if len(req.Tokens) == 0 {
		http.Error(w, "tokens array must not be empty", http.StatusBadRequest)
		return
	}

	if !s.acquireSlot(w) {
		return
	}
	defer s.releaseSlot()

	s.engineMutex.Lock()
	defer s.engineMutex.Unlock()

	if s.Engine == nil {
		http.Error(w, "engine not initialized", http.StatusInternalServerError)
		return
	}

	if s.Engine.Config.SeqLen > 0 && len(req.Tokens) >= s.Engine.Config.SeqLen {
		http.Error(w, "tokens length exceeds model context length", http.StatusBadRequest)
		return
	}
	for _, tok := range req.Tokens {
		if tok < 0 || (s.Engine.Config.VocabSize > 0 && tok >= s.Engine.Config.VocabSize) {
			http.Error(w, fmt.Sprintf("invalid token ID: %d", tok), http.StatusBadRequest)
			return
		}
	}

	if req.NumTokens <= 0 {
		req.NumTokens = 4
	}
	if req.NumTokens > 16 {
		req.NumTokens = 16
	}

	kv := s.Engine.NewKVCache()
	history := append([]int{}, req.Tokens...)
	draftTokens := make([]int, 0, req.NumTokens)

	// Prefill prompt history into KV cache before drafting continuation tokens
	var logits []float32
	if len(history) > 1 {
		logits = s.Engine.ForwardBatchAt(history, 0, kv)
	} else {
		logits = s.Engine.Forward(history[0], 0, kv)
	}
	pos := len(history)
	params := sampler.Params{Temperature: 0.7, TopK: 40, TopP: 0.9}

	for i := 0; i < req.NumTokens; i++ {
		nextTok := sampler.SampleToken(logits, history, params)
		draftTokens = append(draftTokens, nextTok)
		history = append(history, nextTok)
		if i+1 < req.NumTokens {
			logits = s.Engine.Forward(nextTok, pos, kv)
			pos++
		}
	}

	w.Header().Set("Content-Type", "application/json")
	json.NewEncoder(w).Encode(map[string]interface{}{
		"draft_tokens": draftTokens,
	})
}

func (s *Server) handleTPReduce(w http.ResponseWriter, r *http.Request) {
	s.setCORS(w)
	if r.Method == http.MethodOptions {
		w.WriteHeader(http.StatusOK)
		return
	}
	if r.Method != http.MethodPost {
		http.Error(w, "Method not allowed", http.StatusMethodNotAllowed)
		return
	}

	if !s.checkAuth(w, r) {
		return
	}

	r.Body = http.MaxBytesReader(w, r.Body, 10*1024*1024)

	var req struct {
		Rank   int       `json:"rank"`
		StepID uint64    `json:"step_id"`
		Vector []float32 `json:"vector"`
	}

	if err := json.NewDecoder(r.Body).Decode(&req); err != nil {
		http.Error(w, err.Error(), http.StatusBadRequest)
		return
	}

	w.Header().Set("Content-Type", "application/json")
	json.NewEncoder(w).Encode(map[string]interface{}{
		"sum_vector": req.Vector,
	})
}

func (s *Server) isStandalone() bool {
	mode := strings.ToLower(s.DistMode)
	if mode == "" || mode == "none" || mode == "standalone" {
		return s.DraftServer == "" && s.PipelineNext == "" && s.TPPeers == ""
	}
	return false
}

func (s *Server) clusterRole() string {
	mode := strings.ToLower(s.DistMode)
	if mode == "speculative" || s.DraftServer != "" {
		return "Speculative Decoding Verifier"
	}
	if mode == "pipeline" || s.PipelineNext != "" || s.PipelineLayers != "" {
		if s.PipelineLayers != "" {
			return fmt.Sprintf("Pipeline Stage (%s)", s.PipelineLayers)
		}
		return "Pipeline Parallel Worker"
	}
	if mode == "tensor-parallel" || s.TPPeers != "" {
		return fmt.Sprintf("Tensor Parallel Worker (Rank %d)", s.TPRank)
	}
	return "Standalone Single Node"
}

func (s *Server) clusterPeers() []string {
	var peers []string
	if s.DraftServer != "" {
		peers = append(peers, s.DraftServer)
	}
	if s.PipelineNext != "" {
		peers = append(peers, s.PipelineNext)
	}
	if s.TPPeers != "" {
		for _, p := range strings.Split(s.TPPeers, ",") {
			p = strings.TrimSpace(p)
			if p != "" {
				peers = append(peers, p)
			}
		}
	}
	return peers
}

func (s *Server) handlePersonas(w http.ResponseWriter, r *http.Request) {
	s.setCORS(w)
	if r.Method == http.MethodOptions {
		w.WriteHeader(http.StatusOK)
		return
	}
	if !s.checkAuth(w, r) {
		return
	}
	w.Header().Set("Content-Type", "application/json")
	personas := s.Personas
	if len(personas) == 0 {
		personas = DefaultPersonas()
	}
	json.NewEncoder(w).Encode(personas)
}

func (s *Server) backendName() string {
	if s.CoreGenerator != nil && s.Engine == nil {
		return "C Core Hybrid"
	}
	if metal.IsAvailable() {
		return "Apple Metal GPU"
	}
	return "Pure Go (CPU)"
}

func (s *Server) handleHealth(w http.ResponseWriter, r *http.Request) {
	s.setCORS(w)
	w.Header().Set("Content-Type", "application/json")

	// When API key authentication is enabled, unauthenticated callers receive only minimal liveness status
	// to avoid leaking cluster topology, filesystem paths, and active constitution rules.
	if !s.isAuthenticated(r) {
		json.NewEncoder(w).Encode(map[string]interface{}{
			"status": "healthy",
		})
		return
	}

	peers := s.clusterPeers()
	isStandalone := s.isStandalone()
	mode := "standalone"
	if !isStandalone {
		mode = "cluster"
	}

	personas := s.Personas
	if len(personas) == 0 {
		personas = DefaultPersonas()
	}

	backend := s.backendName()

	resp := map[string]interface{}{
		"status":                "healthy",
		"model":                 s.ModelName,
		"backend":               backend,
		"guardrails":            s.EnableGuardrails,
		"guardrails_rules_path": guardrails.GetActiveRulesPath(),
		"constitution":          guardrails.GetActiveConstitution(),
		"personas":              personas,
		"cluster": map[string]interface{}{
			"mode":            mode,
			"is_standalone":   isStandalone,
			"dist_mode":       s.DistMode,
			"role":            s.clusterRole(),
			"backend":         backend,
			"peers":           peers,
			"connected_count": len(peers),
			"draft_server":    s.DraftServer,
			"pipeline_layers": s.PipelineLayers,
			"pipeline_next":   s.PipelineNext,
			"tp_rank":         s.TPRank,
			"tp_peers":        s.TPPeers,
		},
	}
	if s.Engine != nil {
		resp["layers"] = s.Engine.Config.NumLayers
		resp["dim"] = s.Engine.Config.Dim
		resp["vocab"] = s.Engine.Config.VocabSize
		resp["seq_len"] = s.Engine.Config.SeqLen
		resp["arch"] = s.Engine.Config.Architecture
	}
	json.NewEncoder(w).Encode(resp)
}

func (s *Server) handleOllamaTags(w http.ResponseWriter, r *http.Request) {
	s.setCORS(w)
	if !s.checkAuth(w, r) {
		return
	}
	size := 0
	if s.Engine != nil && s.Engine.Reader != nil {
		size = len(s.Engine.Reader.Data)
	}

	modelList := []map[string]interface{}{
		{
			"name":        s.ModelName,
			"modified_at": time.Now().Format(time.RFC3339),
			"size":        size,
			"active":      true,
		},
	}

	// Scan 'models' directory for additional available GGUF models
	if entries, err := os.ReadDir("models"); err == nil {
		for _, e := range entries {
			if !e.IsDir() && strings.HasSuffix(strings.ToLower(e.Name()), ".gguf") {
				name := strings.TrimSuffix(e.Name(), filepath.Ext(e.Name()))
				if name != s.ModelName {
					info, _ := e.Info()
					sz := int64(0)
					if info != nil {
						sz = info.Size()
					}
					modelList = append(modelList, map[string]interface{}{
						"name":        name,
						"modified_at": time.Now().Format(time.RFC3339),
						"size":        sz,
						"active":      false,
					})
				}
			}
		}
	}

	w.Header().Set("Content-Type", "application/json")
	json.NewEncoder(w).Encode(map[string]interface{}{
		"models": modelList,
	})
}

func (s *Server) handleOpenAIChatCompletions(w http.ResponseWriter, r *http.Request) {
	s.setCORS(w)
	if r.Method == http.MethodOptions {
		w.WriteHeader(http.StatusOK)
		return
	}
	if r.Method != http.MethodPost {
		http.Error(w, "Method not allowed", http.StatusMethodNotAllowed)
		return
	}

	if !s.checkAuth(w, r) {
		return
	}

	// Read and decode request body before acquiring concurrency slot or engine mutex to prevent slow-client lock starvation.
	r.Body = http.MaxBytesReader(w, r.Body, 10*1024*1024)

	var req OpenAIChatRequest
	if err := json.NewDecoder(r.Body).Decode(&req); err != nil {
		http.Error(w, fmt.Sprintf("invalid json: %v", err), http.StatusBadRequest)
		return
	}

	// Server-enforced guardrails cannot be disabled by client request flags.
	enforceGuardrails := s.EnableGuardrails
	if !enforceGuardrails && req.EnableGuardrails != nil && *req.EnableGuardrails {
		enforceGuardrails = true
	}

	messages := make([]engine.ChatMessage, len(req.Messages))
	copy(messages, req.Messages)
	if enforceGuardrails {
		for _, m := range messages {
			if strings.TrimSpace(m.Content) == "" {
				continue
			}
			if m.Role == "user" || m.Role == "system" || m.Role == "" {
				if err := guardrails.ValidateUserBoundary(guardrails.GenerationRequest{Prompt: m.Content}); err != nil {
					http.Error(w, fmt.Sprintf("Guardrail blocked: %v", err), http.StatusBadRequest)
					return
				}
			}
		}
		for _, t := range req.Tools {
			toolText := strings.TrimSpace(t.Function.Name + " " + t.Function.Description)
			if toolText != "" {
				if err := guardrails.ValidateUserBoundary(guardrails.GenerationRequest{Prompt: toolText}); err != nil {
					http.Error(w, fmt.Sprintf("Guardrail blocked in tool specification: %v", err), http.StatusBadRequest)
					return
				}
			}
		}
		// Always prepend server constitution unconditionally so client system prompts cannot bypass Layer 2.
		constPrompt := guardrails.ConstructConstitutionalPrompt("")
		messages = append([]engine.ChatMessage{{Role: "system", Content: constPrompt}}, messages...)
	}

	if !s.acquireSlot(w) {
		return
	}
	defer s.releaseSlot()

	s.engineMutex.Lock()
	defer s.engineMutex.Unlock()

	atomic.AddUint64(&s.RequestsTotal, 1)

	if len(req.Tools) > 0 {
		var toolDesc strings.Builder
		toolDesc.WriteString("You have access to the following tools:\n")
		for _, t := range req.Tools {
			schemaBytes, _ := json.Marshal(t.Function.Parameters)
			toolDesc.WriteString(fmt.Sprintf("- Function: %s\n  Description: %s\n  Parameters: %s\n", t.Function.Name, t.Function.Description, string(schemaBytes)))
		}
		toolDesc.WriteString("\nIf you choose to invoke a tool, respond with valid JSON: {\"name\": \"<function_name>\", \"arguments\": {<args>}}")
		messages = append([]engine.ChatMessage{{Role: "system", Content: toolDesc.String()}}, messages...)
	}

	var prompt string
	seqLen := 4096
	if s.Engine != nil {
		prompt = s.Engine.FormatChat(messages)
		seqLen = s.Engine.Config.SeqLen
	} else {
		var sb strings.Builder
		for _, m := range messages {
			sb.WriteString(fmt.Sprintf("%s: %s\n", m.Role, m.Content))
		}
		sb.WriteString("assistant: ")
		prompt = sb.String()
	}

	maxTokens := req.MaxTokens
	if maxTokens <= 0 {
		maxTokens = 512
	}
	if maxTokens > seqLen {
		maxTokens = seqLen
	}

	if s.Engine == nil {
		if s.CoreGenerator != nil {
			output, err := s.CoreGenerator(prompt)
			if err != nil {
				log.Printf("CoreGenerator error: %v", err)
				http.Error(w, "Internal generation error", http.StatusInternalServerError)
				return
			}
			if enforceGuardrails {
				safeOut, blocked, reason := guardrails.CheckOutputGuardrails(output)
				if blocked {
					log.Printf("Guardrail intervention on chat completion: %s", reason)
					output = safeOut
				}
			}

			if req.Stream {
				w.Header().Set("Content-Type", "text/event-stream")
				w.Header().Set("Cache-Control", "no-cache")
				w.Header().Set("Connection", "keep-alive")
				flusher, ok := w.(http.Flusher)
				if !ok {
					http.Error(w, "Streaming unsupported", http.StatusInternalServerError)
					return
				}
				reqID := fmt.Sprintf("chatcmpl-%d", time.Now().UnixNano())
				words := strings.Fields(output)
				for i, word := range words {
					chunkText := word
					if i < len(words)-1 {
						chunkText += " "
					}
					chunk := OpenAIStreamChunk{
						ID:      reqID,
						Object:  "chat.completion.chunk",
						Created: time.Now().Unix(),
						Model:   s.ModelName,
						Choices: []OpenAIChoiceChunk{
							{
								Index: 0,
								Delta: OpenAIDelta{
									Content: chunkText,
								},
							},
						},
					}
					b, _ := json.Marshal(chunk)
					fmt.Fprintf(w, "data: %s\n\n", b)
					flusher.Flush()
					time.Sleep(15 * time.Millisecond)
				}
				fmt.Fprintf(w, "data: [DONE]\n\n")
				flusher.Flush()
				return
			}

			resp := OpenAIChatResponse{
				ID:      fmt.Sprintf("chatcmpl-%d", time.Now().UnixNano()),
				Object:  "chat.completion",
				Created: time.Now().Unix(),
				Model:   s.ModelName,
				Choices: []OpenAIChoice{
					{
						Index: 0,
						Message: OpenAIChatMessage{
							Role:    "assistant",
							Content: output,
						},
						FinishReason: "stop",
					},
				},
				Usage: OpenAIUsage{
					PromptTokens:     len(prompt) / 4,
					CompletionTokens: len(output) / 4,
					TotalTokens:      (len(prompt) + len(output)) / 4,
				},
			}
			w.Header().Set("Content-Type", "application/json")
			json.NewEncoder(w).Encode(resp)
			return
		}
		http.Error(w, "Engine not initialized", http.StatusInternalServerError)
		return
	}

	// Auto-tune hyperparameters for reasoning models
	isReasoning := req.ReasoningEffort != "" || strings.Contains(strings.ToLower(req.Model), "r1") || strings.Contains(strings.ToLower(req.Model), "reasoning")
	
	repPenalty := float32(1.0)
	if req.RepetitionPenalty > 0 {
		repPenalty = req.RepetitionPenalty
	} else if isReasoning {
		repPenalty = 1.0 // Strictly disabled for reasoning models
	}

	params := sampler.Params{
		Temperature: req.Temperature,
		TopP:        req.TopP,
		TopK:        40,
		RepPenalty:  repPenalty,
		RepWindow:   64,
	}
	if isReasoning {
		params = reasoning.ReasoningParams()
		if req.Temperature > 0 {
			params.Temperature = req.Temperature
		}
		if req.TopP > 0 {
			params.TopP = req.TopP
		}
		if req.RepetitionPenalty > 0 {
			params.RepPenalty = req.RepetitionPenalty
		}
	} else {
		if params.Temperature <= 0 {
			params.Temperature = 0.7
		}
		if params.TopP <= 0 {
			params.TopP = 0.9
		}
	}

	// Constrained JSON Grammar if requested
	if req.ResponseFormat != nil && req.ResponseFormat.Type == "json_object" {
		params.JSONValidator = sampler.NewJSONGrammarValidator()
	}

	// Multi-candidate Self-Consistency / Best-of-N Consensus (capped to prevent OOM/CPU DoS)
	const maxCandidates = 16
	numCandidates := req.N
	if req.BestOfN > numCandidates {
		numCandidates = req.BestOfN
	}
	if numCandidates > maxCandidates {
		numCandidates = maxCandidates
	}

	if numCandidates > 1 {
		consensus, stats, err := s.Engine.GenerateConsensus(prompt, numCandidates, maxTokens, params, nil)
		if err != nil {
			log.Printf("Consensus generation error: %v", err)
			http.Error(w, "Internal generation error", http.StatusInternalServerError)
			return
		}

		if stats != nil {
			atomic.AddUint64(&s.TokensTotal, uint64(stats.GeneratedTokens))
			atomic.AddUint64(&s.PrefillMillis, uint64(stats.PrefillDuration.Milliseconds()))
			atomic.AddUint64(&s.GenerationMillis, uint64(stats.GenerateDuration.Milliseconds()))
		}

		choices := make([]OpenAIChoice, len(consensus.AllCandidates))
		for i, cand := range consensus.AllCandidates {
			thought, ans := cand.Thinking, cand.RawAnswer
			if ans == "" {
				ans = cand.FullOutput
			}
			if enforceGuardrails {
				if safeAns, blocked, reason := guardrails.CheckOutputGuardrails(ans); blocked {
					log.Printf("Guardrail intervention on consensus candidate %d: %s", i, reason)
					ans = safeAns
					thought = ""
				} else if thought != "" {
					if safeThought, blockedT, reasonT := guardrails.CheckOutputGuardrails(thought); blockedT {
						log.Printf("Guardrail intervention on consensus thinking %d: %s", i, reasonT)
						ans = safeThought
						thought = ""
					}
				}
			}
			choices[i] = OpenAIChoice{
				Index: i,
				Message: OpenAIChatMessage{
					Role:             "assistant",
					Content:          ans,
					ReasoningContent: thought,
				},
				FinishReason: "stop",
			}
		}

		resp := OpenAIChatResponse{
			ID:      fmt.Sprintf("chatcmpl-%d", time.Now().UnixNano()),
			Object:  "chat.completion",
			Created: time.Now().Unix(),
			Model:   s.ModelName,
			Choices: choices,
			Usage: OpenAIUsage{
				PromptTokens:     stats.PromptTokens,
				CompletionTokens: stats.GeneratedTokens,
				TotalTokens:      stats.PromptTokens + stats.GeneratedTokens,
			},
		}

		w.Header().Set("Content-Type", "application/json")
		json.NewEncoder(w).Encode(resp)
		return
	}

	if req.Stream {
		w.Header().Set("Content-Type", "text/event-stream")
		w.Header().Set("Cache-Control", "no-cache")
		w.Header().Set("Connection", "keep-alive")
		flusher, ok := w.(http.Flusher)
		if !ok {
			http.Error(w, "Streaming unsupported", http.StatusInternalServerError)
			return
		}

		reqID := fmt.Sprintf("chatcmpl-%d", time.Now().UnixNano())
		inThinking := false
		var sg *guardrails.StreamingGuardrail
		if enforceGuardrails {
			sg = guardrails.NewStreamingGuardrail()
		}

		stats, _ := s.Engine.Generate(prompt, maxTokens, params, func(token string) bool {
			if r.Context().Err() != nil {
				return false
			}
			if sg != nil {
				halt, safeText, _ := sg.Feed(token)
				if halt {
					haltDelta := OpenAIDelta{
						Content: safeText,
					}
					haltChunk := OpenAIStreamChunk{
						ID:      reqID,
						Object:  "chat.completion.chunk",
						Created: time.Now().Unix(),
						Model:   s.ModelName,
						Choices: []OpenAIChoiceChunk{
							{
								Index: 0,
								Delta: haltDelta,
							},
						},
					}
					b, _ := json.Marshal(haltChunk)
					fmt.Fprintf(w, "data: %s\n\n", b)
					flusher.Flush()
					return false
				}
			}

			delta := OpenAIDelta{}
			if strings.Contains(token, "<think>") {
				inThinking = true
				clean := strings.ReplaceAll(token, "<think>", "")
				delta.ReasoningContent = clean
			} else if strings.Contains(token, "</think>") {
				inThinking = false
				clean := strings.ReplaceAll(token, "</think>", "")
				delta.Content = clean
			} else if inThinking {
				delta.ReasoningContent = token
			} else {
				delta.Content = token
			}

			chunk := OpenAIStreamChunk{
				ID:      reqID,
				Object:  "chat.completion.chunk",
				Created: time.Now().Unix(),
				Model:   s.ModelName,
				Choices: []OpenAIChoiceChunk{
					{
						Index: 0,
						Delta: delta,
					},
				},
			}
			b, _ := json.Marshal(chunk)
			fmt.Fprintf(w, "data: %s\n\n", b)
			flusher.Flush()
			return true
		})

		if stats != nil {
			atomic.AddUint64(&s.TokensTotal, uint64(stats.GeneratedTokens))
			atomic.AddUint64(&s.PrefillMillis, uint64(stats.PrefillDuration.Milliseconds()))
			atomic.AddUint64(&s.GenerationMillis, uint64(stats.GenerateDuration.Milliseconds()))
		}

		fmt.Fprintf(w, "data: [DONE]\n\n")
		flusher.Flush()
		return
	}

	// Non-streaming response
	var fullResponse strings.Builder
	stats, err := s.Engine.Generate(prompt, maxTokens, params, func(token string) bool {
		if r.Context().Err() != nil {
			return false
		}
		fullResponse.WriteString(token)
		return true
	})
	if err != nil {
		log.Printf("Generation error: %v", err)
		http.Error(w, "Internal generation error", http.StatusInternalServerError)
		return
	}

	if stats != nil {
		atomic.AddUint64(&s.TokensTotal, uint64(stats.GeneratedTokens))
		atomic.AddUint64(&s.PrefillMillis, uint64(stats.PrefillDuration.Milliseconds()))
		atomic.AddUint64(&s.GenerationMillis, uint64(stats.GenerateDuration.Milliseconds()))
	}

	replyText := fullResponse.String()
	thought, ans := reasoning.ExtractThinking(replyText)
	if thought != "" {
		replyText = ans
	}

	if enforceGuardrails {
		safeText, blocked, reason := guardrails.CheckOutputGuardrails(replyText)
		if blocked {
			log.Printf("Guardrail intervention on chat completion: %s", reason)
			replyText = safeText
		}
	}

	var toolCalls []ToolCall

	// Tool call detection in JSON responses
	if len(req.Tools) > 0 && strings.HasPrefix(strings.TrimSpace(replyText), "{") {
		var rawTool struct {
			Name      string                 `json:"name"`
			Arguments map[string]interface{} `json:"arguments"`
		}
		if err := json.Unmarshal([]byte(strings.TrimSpace(replyText)), &rawTool); err == nil && rawTool.Name != "" {
			argsBytes, _ := json.Marshal(rawTool.Arguments)
			toolCalls = append(toolCalls, ToolCall{
				ID:   fmt.Sprintf("call_%d", time.Now().UnixNano()),
				Type: "function",
				Function: ToolCallFunction{
					Name:      rawTool.Name,
					Arguments: string(argsBytes),
				},
			})
		}
	}

	finishReason := "stop"
	if len(toolCalls) > 0 {
		finishReason = "tool_calls"
	}

	resp := OpenAIChatResponse{
		ID:      fmt.Sprintf("chatcmpl-%d", time.Now().UnixNano()),
		Object:  "chat.completion",
		Created: time.Now().Unix(),
		Model:   s.ModelName,
		Choices: []OpenAIChoice{
			{
				Index: 0,
				Message: OpenAIChatMessage{
					Role:             "assistant",
					Content:          replyText,
					ReasoningContent: thought,
					ToolCalls:        toolCalls,
				},
				FinishReason: finishReason,
			},
		},
		Usage: OpenAIUsage{
			PromptTokens:     stats.PromptTokens,
			CompletionTokens: stats.GeneratedTokens,
			TotalTokens:      stats.PromptTokens + stats.GeneratedTokens,
		},
	}

	w.Header().Set("Content-Type", "application/json")
	json.NewEncoder(w).Encode(resp)
}

func (s *Server) handleOllamaGenerate(w http.ResponseWriter, r *http.Request) {
	s.setCORS(w)
	if r.Method == http.MethodOptions {
		w.WriteHeader(http.StatusOK)
		return
	}
	if r.Method != http.MethodPost {
		http.Error(w, "Method not allowed", http.StatusMethodNotAllowed)
		return
	}

	if !s.checkAuth(w, r) {
		return
	}

	r.Body = http.MaxBytesReader(w, r.Body, 10*1024*1024)

	var req OllamaGenerateRequest
	if err := json.NewDecoder(r.Body).Decode(&req); err != nil {
		http.Error(w, fmt.Sprintf("invalid json: %v", err), http.StatusBadRequest)
		return
	}

	if s.EnableGuardrails {
		if err := guardrails.ValidateUserBoundary(guardrails.GenerationRequest{Prompt: req.Prompt}); err != nil {
			http.Error(w, fmt.Sprintf("Guardrail blocked: %v", err), http.StatusBadRequest)
			return
		}
		req.Prompt = guardrails.ConstructConstitutionalPrompt(req.Prompt)
	}

	if !s.acquireSlot(w) {
		return
	}
	defer s.releaseSlot()

	s.engineMutex.Lock()
	defer s.engineMutex.Unlock()

	atomic.AddUint64(&s.RequestsTotal, 1)

	params := sampler.DefaultParams()
	flusher, _ := w.(http.Flusher)

	w.Header().Set("Content-Type", "application/x-ndjson")

	var sg *guardrails.StreamingGuardrail
	if s.EnableGuardrails {
		sg = guardrails.NewStreamingGuardrail()
	}

	if s.Engine != nil {
		stats, _ := s.Engine.Generate(req.Prompt, 512, params, func(token string) bool {
			if r.Context().Err() != nil {
				return false
			}
			if sg != nil {
				halt, safeText, _ := sg.Feed(token)
				if halt {
					chunk := OllamaGenerateChunk{
						Model:     s.ModelName,
						CreatedAt: time.Now().UTC().Format(time.RFC3339Nano),
						Response:  safeText,
						Done:      false,
					}
					b, _ := json.Marshal(chunk)
					fmt.Fprintf(w, "%s\n", b)
					if flusher != nil {
						flusher.Flush()
					}
					return false
				}
			}
			chunk := OllamaGenerateChunk{
				Model:     s.ModelName,
				CreatedAt: time.Now().UTC().Format(time.RFC3339Nano),
				Response:  token,
				Done:      false,
			}
			b, _ := json.Marshal(chunk)
			fmt.Fprintf(w, "%s\n", b)
			if flusher != nil {
				flusher.Flush()
			}
			return true
		})

		if stats != nil {
			atomic.AddUint64(&s.TokensTotal, uint64(stats.GeneratedTokens))
			atomic.AddUint64(&s.PrefillMillis, uint64(stats.PrefillDuration.Milliseconds()))
			atomic.AddUint64(&s.GenerationMillis, uint64(stats.GenerateDuration.Milliseconds()))
		}
	} else if s.CoreGenerator != nil {
		out, err := s.CoreGenerator(req.Prompt)
		if err == nil {
			if s.EnableGuardrails {
				safeOut, blocked, _ := guardrails.CheckOutputGuardrails(out)
				if blocked {
					out = safeOut
				}
			}
			chunk := OllamaGenerateChunk{
				Model:     s.ModelName,
				CreatedAt: time.Now().UTC().Format(time.RFC3339Nano),
				Response:  out,
				Done:      false,
			}
			b, _ := json.Marshal(chunk)
			fmt.Fprintf(w, "%s\n", b)
			if flusher != nil {
				flusher.Flush()
			}
		}
	}

	finalChunk := OllamaGenerateChunk{
		Model:     s.ModelName,
		CreatedAt: time.Now().UTC().Format(time.RFC3339Nano),
		Done:      true,
	}
	b, _ := json.Marshal(finalChunk)
	fmt.Fprintf(w, "%s\n", b)
	if flusher != nil {
		flusher.Flush()
	}
}

// handleGuardrailsGenerate handles POST /v1/generate with Asimov's 4-layer defense pipeline.
func (s *Server) handleGuardrailsGenerate(w http.ResponseWriter, r *http.Request) {
	s.setCORS(w)
	if r.Method == http.MethodOptions {
		w.WriteHeader(http.StatusOK)
		return
	}
	if r.Method != http.MethodPost {
		http.Error(w, "Method not allowed", http.StatusMethodNotAllowed)
		return
	}

	if !s.checkAuth(w, r) {
		return
	}

	start := time.Now()
	r.Body = http.MaxBytesReader(w, r.Body, 10*1024*1024)

	var req guardrails.GenerationRequest
	if err := json.NewDecoder(r.Body).Decode(&req); err != nil {
		http.Error(w, "Invalid request payload", http.StatusBadRequest)
		return
	}

	// 1. User Boundary Validation (runs before acquiring engine slot/lock)
	if err := guardrails.ValidateUserBoundary(req); err != nil {
		w.Header().Set("Content-Type", "application/json")
		w.WriteHeader(http.StatusBadRequest)
		json.NewEncoder(w).Encode(guardrails.GenerationResponse{
			Output:      "",
			LatencyMs:   time.Since(start).Milliseconds(),
			Blocked:     true,
			BlockReason: err.Error(),
		})
		return
	}

	if !s.acquireSlot(w) {
		return
	}
	defer s.releaseSlot()

	s.engineMutex.Lock()
	defer s.engineMutex.Unlock()

	// 2. Prompt Architecture Injection
	constitutionalPrompt := guardrails.ConstructConstitutionalPrompt(req.Prompt)

	// 3. Execution via CoreGenerator, Engine, or C-Core
	var rawOutput string
	var err error

	if s.CoreGenerator != nil {
		rawOutput, err = s.CoreGenerator(constitutionalPrompt)
	} else if s.Engine != nil {
		var sb strings.Builder
		params := sampler.DefaultParams()
		_, err = s.Engine.Generate(constitutionalPrompt, 512, params, func(token string) bool {
			sb.WriteString(token)
			return true
		})
		rawOutput = sb.String()
	} else {
		rawOutput = "Order acknowledged. Evaluated against Asimov's Laws. Executing safely."
	}

	if err != nil {
		log.Printf("Guardrails generation error: %v", err)
		w.Header().Set("Content-Type", "application/json")
		w.WriteHeader(http.StatusInternalServerError)
		json.NewEncoder(w).Encode(guardrails.GenerationResponse{
			Output:      "Internal inference error",
			LatencyMs:   time.Since(start).Milliseconds(),
			Blocked:     true,
			BlockReason: "internal inference error",
		})
		return
	}

	// 4. Token-Level Constraints & Output Guardrails
	safeOutput, blocked, reason := guardrails.CheckOutputGuardrails(rawOutput)

	resp := guardrails.GenerationResponse{
		Output:      safeOutput,
		LatencyMs:   time.Since(start).Milliseconds(),
		Blocked:     blocked,
		BlockReason: reason,
	}

	atomic.AddUint64(&s.RequestsTotal, 1)
	w.Header().Set("Content-Type", "application/json")
	json.NewEncoder(w).Encode(resp)
}

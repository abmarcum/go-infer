package distributed

import (
	"bytes"
	"context"
	"encoding/json"
	"net"
	"net/http"
	"net/http/httptest"
	"os"
	"path/filepath"
	"runtime"
	"sync/atomic"
	"testing"
	"time"
)

func TestDistributedSpeculativeVerification(t *testing.T) {
	// Mock Draft Server
	draftServer := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		if r.URL.Path != "/v1/dist/speculative-draft" {
			http.NotFound(w, r)
			return
		}
		var req SpeculativeDraftRequest
		_ = json.NewDecoder(r.Body).Decode(&req)

		// Returns 3 mock candidate tokens
		res := SpeculativeDraftResponse{
			DraftTokens: []int{101, 102, 103},
		}
		w.Header().Set("Content-Type", "application/json")
		json.NewEncoder(w).Encode(res)
	}))
	defer draftServer.Close()

	coord := NewSpeculativeCoordinator(nil, draftServer.URL, 3)
	tokens, err := coord.QueryDraftServer([]int{1, 2, 3})
	if err != nil {
		t.Fatalf("QueryDraftServer failed: %v", err)
	}

	if len(tokens) != 3 || tokens[0] != 101 || tokens[1] != 102 || tokens[2] != 103 {
		t.Errorf("Draft tokens mismatch: got %v", tokens)
	}
}

func TestDistributedPipelineStageRequestResponse(t *testing.T) {
	// Mock Stage 2 Server
	stage2Server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		if r.URL.Path != "/v1/dist/pipeline-forward" {
			http.NotFound(w, r)
			return
		}
		var req PipelineStageRequest
		_ = json.NewDecoder(r.Body).Decode(&req)

		if req.StartLayer != 20 {
			t.Errorf("Expected StartLayer 20, got %d", req.StartLayer)
		}

		res := PipelineStageResponse{
			Logits:  []float32{0.1, 0.9, 0.0},
			IsFinal: true,
		}
		w.Header().Set("Content-Type", "application/json")
		json.NewEncoder(w).Encode(res)
	}))
	defer stage2Server.Close()

	stage1 := NewPipelineStage(nil, PipelineStageConfig{
		StartLayer: 0,
		EndLayer:   19,
		NextURL:    stage2Server.URL,
		IsFinal:    false,
	})

	if stage1.Config.NextURL != stage2Server.URL {
		t.Errorf("NextURL mismatch: got %s", stage1.Config.NextURL)
	}
}

func TestDistributedTensorParallelAllReduce(t *testing.T) {
	// Mock Peer Rank 1 Server
	peerServer := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		if r.URL.Path != "/v1/dist/tp-reduce" {
			http.NotFound(w, r)
			return
		}
		var req TPReduceRequest
		_ = json.NewDecoder(r.Body).Decode(&req)

		// Peer returns partial sum vector [2.0, 2.0, 2.0, 2.0]
		res := TPReduceResponse{
			SumVector: []float32{2.0, 2.0, 2.0, 2.0},
		}
		w.Header().Set("Content-Type", "application/json")
		json.NewEncoder(w).Encode(res)
	}))
	defer peerServer.Close()

	peers := []string{"http://self:8080", peerServer.URL}
	coord := NewTPCoordinator(0, peers)

	localVec := []float32{1.0, 1.0, 1.0, 1.0}
	sumVec, err := coord.AllReduce(localVec)
	if err != nil {
		t.Fatalf("AllReduce failed: %v", err)
	}

	// Expected sum = local (1.0) + peer (2.0) = 3.0
	for i, val := range sumVec {
		if val != 3.0 {
			t.Errorf("AllReduce sum mismatch at %d: got %f, expected 3.0", i, val)
		}
	}
}

func TestDistributedAuthAndTLSPropagation(t *testing.T) {
	var gotAuth string
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		gotAuth = r.Header.Get("Authorization")
		w.Header().Set("Content-Type", "application/json")
		json.NewEncoder(w).Encode(SpeculativeDraftResponse{DraftTokens: []int{7}})
	}))
	defer srv.Close()

	coord := NewSpeculativeCoordinator(nil, srv.URL, 1)
	coord.APIKey = "cluster-secret"
	if _, err := coord.QueryDraftServer([]int{1}); err != nil {
		t.Fatalf("QueryDraftServer failed: %v", err)
	}
	if gotAuth != "Bearer cluster-secret" {
		t.Errorf("Expected Authorization 'Bearer cluster-secret', got %q", gotAuth)
	}

	coord.RequireTLS = true
	if _, err := coord.QueryDraftServer([]int{1}); err == nil {
		t.Errorf("Expected error when RequireTLS=true against plain HTTP peer")
	}
}

func TestDistributedBinaryCodecAndSizeSavings(t *testing.T) {
	vec := make([]float32, 1024)
	for i := range vec {
		vec[i] = float32(i)*0.123456 - 50.0
	}

	tpReq := &TPReduceRequest{Rank: 1, StepID: 99, Vector: vec}
	binBytes, err := EncodeTPReduceRequest(tpReq)
	if err != nil {
		t.Fatalf("EncodeTPReduceRequest: %v", err)
	}
	jsonBytes, _ := json.Marshal(tpReq)
	if len(binBytes)*2 >= len(jsonBytes) {
		t.Errorf("expected binary framing to be >2x smaller than JSON (bin=%d, json=%d)", len(binBytes), len(jsonBytes))
	}

	decReq, err := DecodeTPReduceRequest(bytes.NewReader(binBytes))
	if err != nil {
		t.Fatalf("DecodeTPReduceRequest: %v", err)
	}
	if decReq.Rank != 1 || decReq.StepID != 99 || len(decReq.Vector) != len(vec) {
		t.Fatalf("decoded TP request mismatch")
	}
	for i := range vec {
		if decReq.Vector[i] != vec[i] {
			t.Fatalf("vector mismatch at %d: got %f, want %f", i, decReq.Vector[i], vec[i])
		}
	}

	pipeReq := &PipelineStageRequest{TokenID: 7, Pos: 12, StartLayer: 8, EndLayer: 15, Activation: vec[:16], IsFinal: true}
	pBin, err := EncodePipelineRequest(pipeReq)
	if err != nil {
		t.Fatalf("EncodePipelineRequest: %v", err)
	}
	pDec, err := DecodePipelineRequest(bytes.NewReader(pBin))
	if err != nil {
		t.Fatalf("DecodePipelineRequest: %v", err)
	}
	if pDec.TokenID != 7 || pDec.Pos != 12 || pDec.StartLayer != 8 || pDec.EndLayer != 15 || !pDec.IsFinal || len(pDec.Activation) != 16 {
		t.Fatalf("decoded pipeline request mismatch: %+v", pDec)
	}
}

func TestDistributedTensorParallelBinaryAndErrorPropagation(t *testing.T) {
	// 1. Binary framing round-trip over HTTP
	binPeer := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		if r.Header.Get("Content-Type") != ContentTypeBinary {
			t.Errorf("expected binary request content type, got %q", r.Header.Get("Content-Type"))
		}
		req, err := DecodeTPReduceRequest(r.Body)
		if err != nil {
			http.Error(w, err.Error(), http.StatusBadRequest)
			return
		}
		out := make([]float32, len(req.Vector))
		for i, v := range req.Vector {
			out[i] = v * 2
		}
		payload, _ := EncodeTPReduceResponse(&TPReduceResponse{SumVector: out})
		w.Header().Set("Content-Type", ContentTypeBinary)
		_, _ = w.Write(payload)
	}))
	defer binPeer.Close()

	coord := NewTPCoordinator(0, []string{"http://self:8080", binPeer.URL})
	coord.UseBinary = true
	sum, err := coord.AllReduceContext(context.Background(), []float32{1, 2, 3, 4})
	if err != nil {
		t.Fatalf("binary AllReduce failed: %v", err)
	}
	for i, want := range []float32{3, 6, 9, 12} {
		if sum[i] != want {
			t.Errorf("sum[%d] = %f, want %f", i, sum[i], want)
		}
	}

	// 2. Malformed peer response must propagate an error instead of silently dropping partial sums
	badPeer := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		w.Header().Set("Content-Type", ContentTypeJSON)
		_, _ = w.Write([]byte(`{"sum_vector":[1.0]}`)) // wrong length (1 != 4)
	}))
	defer badPeer.Close()

	badCoord := NewTPCoordinator(0, []string{"http://self:8080", badPeer.URL})
	if _, err := badCoord.AllReduce([]float32{1, 2, 3, 4}); err == nil {
		t.Errorf("expected error when peer returns mismatched vector length")
	}
}

func TestDistributedPipelineForwardBinary(t *testing.T) {
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		req, err := DecodePipelineRequest(r.Body)
		if err != nil {
			http.Error(w, err.Error(), http.StatusBadRequest)
			return
		}
		respBytes, _ := EncodePipelineResponse(&PipelineStageResponse{
			Logits:  []float32{req.Activation[0] + 1.0, req.Activation[1] + 2.0},
			IsFinal: true,
		})
		w.Header().Set("Content-Type", ContentTypeBinary)
		_, _ = w.Write(respBytes)
	}))
	defer srv.Close()

	stage := NewPipelineStage(nil, PipelineStageConfig{StartLayer: 0, EndLayer: 7, NextURL: srv.URL})
	stage.UseBinary = true
	res, err := stage.ForwardToNext(context.Background(), &PipelineStageRequest{
		TokenID:    3,
		Pos:        1,
		StartLayer: 8,
		Activation: []float32{0.5, 1.5},
	})
	if err != nil {
		t.Fatalf("ForwardToNext binary failed: %v", err)
	}
	if !res.IsFinal || len(res.Logits) != 2 || res.Logits[0] != 1.5 || res.Logits[1] != 3.5 {
		t.Errorf("unexpected binary pipeline response: %+v", res)
	}
}

func TestDistributedStreamTransportTCPAndUnix(t *testing.T) {
	handlers := StreamHandlers{
		OnPipelineForward: func(req *PipelineStageRequest) (*PipelineStageResponse, error) {
			out := make([]float32, len(req.Activation))
			for i, v := range req.Activation {
				out[i] = v + 10.0
			}
			return &PipelineStageResponse{Logits: out, IsFinal: true}, nil
		},
		OnTPReduce: func(req *TPReduceRequest) (*TPReduceResponse, error) {
			out := make([]float32, len(req.Vector))
			for i, v := range req.Vector {
				out[i] = v * 3.0
			}
			return &TPReduceResponse{SumVector: out}, nil
		},
	}

	// 1. Persistent TCP stream test
	tcpLn, err := net.Listen("tcp", "127.0.0.1:0")
	if err != nil {
		t.Fatalf("listen tcp: %v", err)
	}
	tcpSrv := NewStreamServer(handlers)
	go func() { _ = tcpSrv.Serve(tcpLn) }()
	defer tcpSrv.Close()

	tcpAddr := "tcp://" + tcpLn.Addr().String()
	stage := NewPipelineStage(nil, PipelineStageConfig{StartLayer: 0, EndLayer: 3, NextURL: tcpAddr})
	defer stage.StreamPool.Close()

	// Run twice to exercise persistent connection pool reuse
	for iter := 0; iter < 2; iter++ {
		res, err := stage.ForwardToNext(context.Background(), &PipelineStageRequest{
			TokenID:    1,
			Pos:        iter,
			StartLayer: 4,
			Activation: []float32{1.0, 2.0},
		})
		if err != nil {
			t.Fatalf("TCP stream ForwardToNext iter %d failed: %v", iter, err)
		}
		if !res.IsFinal || len(res.Logits) != 2 || res.Logits[0] != 11.0 || res.Logits[1] != 12.0 {
			t.Fatalf("unexpected TCP stream pipeline response: %+v", res)
		}
	}

	// 2. Persistent Unix Domain Socket stream test for TP AllReduce & Health Check
	// Use /tmp on Unix (keeps path well below macOS's 104-byte sun_path limit) and os.TempDir() on Windows.
	tempBase := ""
	if runtime.GOOS != "windows" {
		tempBase = "/tmp"
	}
	sockDir, err := os.MkdirTemp(tempBase, "gi-uds-")
	if err != nil {
		t.Fatalf("mkdir temp for unix socket: %v", err)
	}
	t.Cleanup(func() { _ = os.RemoveAll(sockDir) })
	sockPath := filepath.Join(sockDir, "tp.sock")
	unixLn, err := net.Listen("unix", sockPath)
	if err != nil {
		t.Fatalf("listen unix: %v", err)
	}
	unixSrv := NewStreamServer(handlers)
	go func() { _ = unixSrv.Serve(unixLn) }()
	defer unixSrv.Close()

	unixAddr := "unix://" + sockPath
	tp := NewTPCoordinator(0, []string{"unix://self", unixAddr})
	defer tp.StreamPool.Close()

	sum, err := tp.AllReduce([]float32{2.0, 4.0})
	if err != nil {
		t.Fatalf("Unix stream AllReduce failed: %v", err)
	}
	// local [2, 4] + peer (3x) [6, 12] = [8, 16]
	if sum[0] != 8.0 || sum[1] != 16.0 {
		t.Errorf("Unix stream AllReduce mismatch: got %v, want [8 16]", sum)
	}

	hc := NewPeerHealthChecker(2 * time.Second)
	defer hc.StreamPool.Close()
	st := hc.CheckPeer(context.Background(), unixAddr)
	if !st.Healthy {
		t.Errorf("expected Unix stream peer healthy, got error: %s", st.LastError)
	}
}

func TestDistributedCircuitBreakerAndHealthChecker(t *testing.T) {
	// 1. Circuit breaker trips open after threshold and skips network calls until cooldown
	var hits atomic.Int32
	failingDraft := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		hits.Add(1)
		http.Error(w, "down", http.StatusServiceUnavailable)
	}))
	defer failingDraft.Close()

	coord := NewSpeculativeCoordinator(nil, failingDraft.URL, 2)
	now := time.Now()
	coord.Breaker = NewCircuitBreaker(2, 5*time.Second, 20*time.Second)
	coord.Breaker.nowFunc = func() time.Time { return now }

	// Two failures trip circuit Open
	_, _ = coord.QueryDraftServer([]int{1})
	_, _ = coord.QueryDraftServer([]int{1})
	if coord.Breaker.State() != CircuitOpen {
		t.Fatalf("expected CircuitOpen after 2 failures, got %s", coord.Breaker.State())
	}

	// Third call must short-circuit without hitting draft server
	hitsBefore := hits.Load()
	if _, err := coord.QueryDraftServer([]int{1}); err == nil {
		t.Fatalf("expected error while circuit open")
	}
	if hits.Load() != hitsBefore {
		t.Errorf("expected circuit breaker to block HTTP call while open")
	}

	// Advance clock past cooldown -> HalfOpen allows one probe
	now = now.Add(6 * time.Second)
	if coord.Breaker.State() != CircuitHalfOpen {
		t.Fatalf("expected CircuitHalfOpen after cooldown, got %s", coord.Breaker.State())
	}
	coord.Breaker.RecordSuccess()
	if coord.Breaker.State() != CircuitClosed {
		t.Fatalf("expected CircuitClosed after recovery, got %s", coord.Breaker.State())
	}

	// 2. HTTP /v1/dist/health peer health check
	healthySrv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		if r.URL.Path == "/v1/dist/health" {
			w.WriteHeader(http.StatusOK)
			_, _ = w.Write([]byte(`{"status":"ok"}`))
			return
		}
		http.NotFound(w, r)
	}))
	defer healthySrv.Close()

	hc := NewPeerHealthChecker(2 * time.Second)
	st := hc.CheckPeer(context.Background(), healthySrv.URL)
	if !st.Healthy {
		t.Errorf("expected HTTP peer healthy, got error: %s", st.LastError)
	}
}

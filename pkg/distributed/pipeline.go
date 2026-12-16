package distributed

import (
	"context"
	"encoding/json"
	"fmt"
	"go-inference/pkg/engine"
	"io"
	"net/http"
	"strings"
	"time"
)

// PipelineStageConfig holds pipeline stage partitioning configuration.
type PipelineStageConfig struct {
	StartLayer int    `json:"start_layer"`
	EndLayer   int    `json:"end_layer"`
	NextURL    string `json:"next_url,omitempty"` // empty if this is the final stage
	IsFinal    bool   `json:"is_final"`
}

// PipelineStage executes a contiguous range of transformer layers and routes to downstream nodes.
type PipelineStage struct {
	Engine     *engine.Engine
	Config     PipelineStageConfig
	HTTPClient *http.Client
	StreamPool *StreamConnPool
	Breaker    *CircuitBreaker
	APIKey     string
	RequireTLS bool
	UseBinary  bool // Use compact IEEE-754 binary framing (~3x smaller, ~20x faster than JSON)
}

// NewPipelineStage creates a pipeline parallel stage worker.
func NewPipelineStage(eng *engine.Engine, cfg PipelineStageConfig) *PipelineStage {
	return &PipelineStage{
		Engine:     eng,
		Config:     cfg,
		HTTPClient: newClusterHTTPClient(10 * time.Second),
		StreamPool: NewStreamConnPool(10 * time.Second),
		Breaker:    NewCircuitBreaker(3, 2*time.Second, 30*time.Second),
	}
}

// ProcessStage executes this node's assigned layer range on the activation vector.
func (s *PipelineStage) ProcessStage(req *PipelineStageRequest, kv *engine.KVCache) (*PipelineStageResponse, error) {
	return s.ProcessStageContext(context.Background(), req, kv)
}

// ProcessStageContext executes this node's assigned layer range with context propagation for downstream RPCs.
func (s *PipelineStage) ProcessStageContext(ctx context.Context, req *PipelineStageRequest, kv *engine.KVCache) (*PipelineStageResponse, error) {
	var inputActivation []float32
	if len(req.Activation) > 0 {
		inputActivation = req.Activation
	} else {
		// First stage: perform embedding lookup
		inputActivation = make([]float32, s.Engine.Config.Dim)
		s.Engine.Weights.ExtractEmbedding(req.TokenID, inputActivation, s.Engine.Config.Dim)
	}

	// Forward through assigned layer partition
	outAct := s.Engine.ForwardLayerRange(inputActivation, s.Config.StartLayer, s.Config.EndLayer, req.Pos, kv)

	if s.Config.IsFinal || s.Config.NextURL == "" {
		// Final stage computes output norm and logits
		logits := s.Engine.ForwardLogits(outAct)
		return &PipelineStageResponse{
			Logits:  logits,
			IsFinal: true,
		}, nil
	}

	// Send intermediate activation to downstream pipeline node
	nextReq := PipelineStageRequest{
		TokenID:    req.TokenID,
		Pos:        req.Pos,
		StartLayer: s.Config.EndLayer + 1,
		Activation: outAct,
		IsFinal:    false,
	}

	return s.ForwardToNext(ctx, &nextReq)
}

// ForwardToNext sends a PipelineStageRequest to NextURL using persistent TCP/UDS streams,
// binary HTTP framing, or JSON HTTP framing with circuit-breaker protection.
func (s *PipelineStage) ForwardToNext(ctx context.Context, nextReq *PipelineStageRequest) (*PipelineStageResponse, error) {
	if s.Breaker != nil && !s.Breaker.Allow() {
		return nil, fmt.Errorf("circuit breaker open for downstream pipeline stage %s", s.Config.NextURL)
	}

	if isStreamPeer(s.Config.NextURL) {
		pool := s.StreamPool
		if pool == nil {
			pool = NewStreamConnPool(10 * time.Second)
			s.StreamPool = pool
		}
		payload, err := EncodePipelineRequest(nextReq)
		if err != nil {
			return nil, fmt.Errorf("encode binary pipeline request: %w", err)
		}
		respBytes, err := pool.Call(ctx, s.Config.NextURL, OpPipelineForward, payload)
		if err != nil {
			s.Breaker.RecordFailure()
			return nil, fmt.Errorf("stream forward to next pipeline stage (%s): %w", s.Config.NextURL, err)
		}
		res, err := DecodePipelineResponse(newByteReader(respBytes))
		if err != nil {
			s.Breaker.RecordFailure()
			return nil, fmt.Errorf("decode stream pipeline response: %w", err)
		}
		s.Breaker.RecordSuccess()
		return res, nil
	}

	var (
		data        []byte
		err         error
		contentType = ContentTypeJSON
		accept      = ContentTypeJSON
	)
	if s.UseBinary {
		data, err = EncodePipelineRequest(nextReq)
		contentType = ContentTypeBinary
		accept = ContentTypeBinary + ", " + ContentTypeJSON
	} else {
		data, err = json.Marshal(nextReq)
	}
	if err != nil {
		return nil, fmt.Errorf("marshal pipeline request: %w", err)
	}

	httpReq, err := newClusterRequest(ctx, s.Config.NextURL, "/v1/dist/pipeline-forward", contentType, accept, data, s.APIKey, s.RequireTLS)
	if err != nil {
		return nil, fmt.Errorf("build pipeline request (%s): %w", s.Config.NextURL, err)
	}
	resp, err := s.HTTPClient.Do(httpReq)
	if err != nil {
		s.Breaker.RecordFailure()
		return nil, fmt.Errorf("forward to next pipeline stage (%s): %w", s.Config.NextURL, err)
	}
	defer drainAndClose(resp.Body)

	if resp.StatusCode != http.StatusOK {
		s.Breaker.RecordFailure()
		return nil, fmt.Errorf("next pipeline stage returned HTTP %s", resp.Status)
	}

	limited := io.LimitReader(resp.Body, maxDistResponseBytes)
	if strings.HasPrefix(resp.Header.Get("Content-Type"), ContentTypeBinary) {
		res, err := DecodePipelineResponse(limited)
		if err != nil {
			s.Breaker.RecordFailure()
			return nil, fmt.Errorf("decode binary pipeline response: %w", err)
		}
		s.Breaker.RecordSuccess()
		return res, nil
	}

	var res PipelineStageResponse
	if err := json.NewDecoder(limited).Decode(&res); err != nil {
		s.Breaker.RecordFailure()
		return nil, fmt.Errorf("decode pipeline response: %w", err)
	}
	s.Breaker.RecordSuccess()
	return &res, nil
}

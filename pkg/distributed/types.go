package distributed

import (
	"bytes"
	"context"
	"crypto/tls"
	"fmt"
	"io"
	"net"
	"net/http"
	"net/url"
	"os"
	"strings"
	"time"
)

const (
	// maxDistResponseBytes bounds peer RPC responses to prevent memory exhaustion.
	maxDistResponseBytes = 32 * 1024 * 1024 // 32 MiB
	maxDrainBytes        = 4096
)

// DistMode defines the multi-server coordination strategy.
type DistMode string

const (
	DistModeNone           DistMode = "none"
	DistModeSpeculative    DistMode = "speculative"
	DistModePipeline       DistMode = "pipeline"
	DistModeTensorParallel DistMode = "tensor-parallel"
)

// PipelineStageRequest transfers intermediate hidden activations between pipeline nodes.
type PipelineStageRequest struct {
	TokenID    int       `json:"token_id"`
	Pos        int       `json:"pos"`
	StartLayer int       `json:"start_layer"`
	EndLayer   int       `json:"end_layer"`
	Activation []float32 `json:"activation"`
	IsFinal    bool      `json:"is_final"`
}

// PipelineStageResponse returns the processed activation or final logits.
type PipelineStageResponse struct {
	Activation []float32 `json:"activation,omitempty"`
	Logits     []float32 `json:"logits,omitempty"`
	IsFinal    bool      `json:"is_final"`
}

// SpeculativeDraftRequest requests draft tokens from a lightweight draft server.
type SpeculativeDraftRequest struct {
	Tokens    []int `json:"tokens"`
	NumTokens int   `json:"num_tokens"`
}

// SpeculativeDraftResponse returns the generated speculative candidate tokens.
type SpeculativeDraftResponse struct {
	DraftTokens []int `json:"draft_tokens"`
}

// TPReduceRequest sends a partial matrix dot product vector for AllReduce summation.
type TPReduceRequest struct {
	Rank   int       `json:"rank"`
	StepID uint64    `json:"step_id"`
	Vector []float32 `json:"vector"`
}

// TPReduceResponse returns the globally summed vector across all peer ranks.
type TPReduceResponse struct {
	SumVector []float32 `json:"sum_vector"`
}

// NewClusterHTTPClientWithTLS creates a tuned HTTP/2 cluster client with custom TLS/mTLS config.
func NewClusterHTTPClientWithTLS(timeout time.Duration, tlsCfg *tls.Config) *http.Client {
	dialer := &net.Dialer{
		Timeout:   5 * time.Second,
		KeepAlive: 30 * time.Second,
	}
	if tlsCfg == nil {
		tlsCfg = &tls.Config{MinVersion: tls.VersionTLS12}
	} else {
		tlsCfg = tlsCfg.Clone()
		if tlsCfg.MinVersion < tls.VersionTLS12 {
			tlsCfg.MinVersion = tls.VersionTLS12
		}
	}
	return &http.Client{
		Timeout: timeout,
		Transport: &http.Transport{
			DialContext:         dialer.DialContext,
			ForceAttemptHTTP2:   true,
			MaxIdleConns:        64,
			MaxIdleConnsPerHost: 32,
			MaxConnsPerHost:     32,
			IdleConnTimeout:     90 * time.Second,
			TLSHandshakeTimeout: 5 * time.Second,
			DisableCompression:  true, // Avoid gzip CPU/header overhead on LAN float32 vectors
			TLSClientConfig:     tlsCfg,
		},
	}
}

func newClusterHTTPClient(timeout time.Duration) *http.Client {
	return NewClusterHTTPClientWithTLS(timeout, nil)
}

// drainAndClose discards small remaining response bytes so Go's http.Transport
// can reliably reuse the underlying TCP/TLS keep-alive connection.
func drainAndClose(body io.ReadCloser) {
	if body == nil {
		return
	}
	_, _ = io.Copy(io.Discard, io.LimitReader(body, maxDrainBytes))
	_ = body.Close()
}

func newClusterRequest(ctx context.Context, baseURL, endpoint, contentType, accept string, body []byte, apiKey string, requireTLS bool) (*http.Request, error) {
	if ctx == nil {
		ctx = context.Background()
	}
	parsed, err := url.Parse(strings.TrimRight(baseURL, "/") + endpoint)
	if err != nil {
		return nil, fmt.Errorf("invalid peer URL %q: %w", baseURL, err)
	}
	if parsed.Scheme != "http" && parsed.Scheme != "https" {
		return nil, fmt.Errorf("unsupported peer URL scheme %q (expected http or https)", parsed.Scheme)
	}
	if requireTLS && parsed.Scheme != "https" {
		return nil, fmt.Errorf("TLS required for distributed peer %q", baseURL)
	}

	req, err := http.NewRequestWithContext(ctx, http.MethodPost, parsed.String(), bytes.NewReader(body))
	if err != nil {
		return nil, err
	}
	req.Header.Set("Content-Type", contentType)
	if accept != "" {
		req.Header.Set("Accept", accept)
	}
	if apiKey == "" {
		apiKey = os.Getenv("GO_INFER_API_KEY")
	}
	if apiKey != "" {
		req.Header.Set("Authorization", "Bearer "+apiKey)
	}
	return req, nil
}

func newClusterJSONRequest(baseURL, endpoint string, body []byte, apiKey string, requireTLS bool) (*http.Request, error) {
	return newClusterRequest(context.Background(), baseURL, endpoint, ContentTypeJSON, ContentTypeJSON, body, apiKey, requireTLS)
}

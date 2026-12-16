package distributed

import (
	"context"
	"fmt"
	"io"
	"net/http"
	"strings"
	"sync"
	"time"
)

// CircuitState represents the state of a per-peer circuit breaker.
type CircuitState int

const (
	CircuitClosed CircuitState = iota
	CircuitOpen
	CircuitHalfOpen
)

func (s CircuitState) String() string {
	switch s {
	case CircuitClosed:
		return "closed"
	case CircuitOpen:
		return "open"
	case CircuitHalfOpen:
		return "half-open"
	default:
		return "unknown"
	}
}

// CircuitBreaker prevents repeated timeout stalls when a distributed peer is unreachable.
type CircuitBreaker struct {
	mu               sync.Mutex
	state            CircuitState
	failures         int
	failureThreshold int
	baseCooldown     time.Duration
	maxCooldown      time.Duration
	currentCooldown  time.Duration
	nextAttempt      time.Time
	halfOpenInFlight bool
	nowFunc          func() time.Time
}

// NewCircuitBreaker creates a circuit breaker with exponential backoff.
func NewCircuitBreaker(failureThreshold int, baseCooldown, maxCooldown time.Duration) *CircuitBreaker {
	if failureThreshold <= 0 {
		failureThreshold = 3
	}
	if baseCooldown <= 0 {
		baseCooldown = 2 * time.Second
	}
	if maxCooldown < baseCooldown {
		maxCooldown = 30 * time.Second
	}
	return &CircuitBreaker{
		state:            CircuitClosed,
		failureThreshold: failureThreshold,
		baseCooldown:     baseCooldown,
		maxCooldown:      maxCooldown,
		currentCooldown:  baseCooldown,
		nowFunc:          time.Now,
	}
}

// Allow reports whether a request to the peer should be attempted right now.
func (cb *CircuitBreaker) Allow() bool {
	if cb == nil {
		return true
	}
	cb.mu.Lock()
	defer cb.mu.Unlock()

	switch cb.state {
	case CircuitClosed:
		return true
	case CircuitOpen:
		if !cb.nowFunc().Before(cb.nextAttempt) {
			cb.state = CircuitHalfOpen
			cb.halfOpenInFlight = true
			return true
		}
		return false
	case CircuitHalfOpen:
		if cb.halfOpenInFlight {
			return false
		}
		cb.halfOpenInFlight = true
		return true
	default:
		return true
	}
}

// RecordSuccess resets the breaker to Closed after a successful peer call.
func (cb *CircuitBreaker) RecordSuccess() {
	if cb == nil {
		return
	}
	cb.mu.Lock()
	defer cb.mu.Unlock()
	cb.state = CircuitClosed
	cb.failures = 0
	cb.currentCooldown = cb.baseCooldown
	cb.halfOpenInFlight = false
}

// RecordFailure records a failed peer call, tripping to Open with exponential backoff.
func (cb *CircuitBreaker) RecordFailure() {
	if cb == nil {
		return
	}
	cb.mu.Lock()
	defer cb.mu.Unlock()

	now := cb.nowFunc()
	if cb.state == CircuitHalfOpen {
		cb.state = CircuitOpen
		cb.halfOpenInFlight = false
		cb.currentCooldown *= 2
		if cb.currentCooldown > cb.maxCooldown {
			cb.currentCooldown = cb.maxCooldown
		}
		cb.nextAttempt = now.Add(cb.currentCooldown)
		return
	}

	cb.failures++
	if cb.failures >= cb.failureThreshold {
		cb.state = CircuitOpen
		cb.currentCooldown = cb.baseCooldown
		cb.nextAttempt = now.Add(cb.currentCooldown)
	}
}

// State returns the current circuit state.
func (cb *CircuitBreaker) State() CircuitState {
	if cb == nil {
		return CircuitClosed
	}
	cb.mu.Lock()
	defer cb.mu.Unlock()
	if cb.state == CircuitOpen && !cb.nowFunc().Before(cb.nextAttempt) {
		return CircuitHalfOpen
	}
	return cb.state
}

// PeerStatus describes the last observed health check state of a cluster peer.
type PeerStatus struct {
	URL                 string        `json:"url"`
	Healthy             bool          `json:"healthy"`
	Latency             time.Duration `json:"latency_ns"`
	LastChecked         time.Time     `json:"last_checked"`
	LastError           string        `json:"last_error,omitempty"`
	ConsecutiveFailures int           `json:"consecutive_failures"`
}

// PeerHealthChecker probes HTTP/HTTPS or TCP/UDS cluster peers via /v1/dist/health (or OpHealth).
type PeerHealthChecker struct {
	HTTPClient *http.Client
	StreamPool *StreamConnPool
	APIKey     string
	RequireTLS bool

	mu       sync.RWMutex
	statuses map[string]PeerStatus
}

// NewPeerHealthChecker initializes a health checker for distributed cluster peers.
func NewPeerHealthChecker(timeout time.Duration) *PeerHealthChecker {
	if timeout <= 0 {
		timeout = 3 * time.Second
	}
	return &PeerHealthChecker{
		HTTPClient: newClusterHTTPClient(timeout),
		StreamPool: NewStreamConnPool(timeout),
		statuses:   make(map[string]PeerStatus),
	}
}

// CheckPeer probes a single peer and updates its recorded health status.
func (h *PeerHealthChecker) CheckPeer(ctx context.Context, peerURL string) PeerStatus {
	start := time.Now()
	var err error

	if isStreamPeer(peerURL) {
		err = h.StreamPool.Ping(ctx, peerURL)
	} else {
		err = h.checkHTTPPeer(ctx, peerURL)
	}

	h.mu.Lock()
	prev := h.statuses[peerURL]
	status := PeerStatus{
		URL:         peerURL,
		Healthy:     err == nil,
		Latency:     time.Since(start),
		LastChecked: time.Now(),
	}
	if err != nil {
		status.LastError = err.Error()
		status.ConsecutiveFailures = prev.ConsecutiveFailures + 1
	}
	h.statuses[peerURL] = status
	h.mu.Unlock()
	return status
}

func (h *PeerHealthChecker) checkHTTPPeer(ctx context.Context, peerURL string) error {
	if ctx == nil {
		ctx = context.Background()
	}
	target := strings.TrimRight(peerURL, "/") + "/v1/dist/health"
	if h.RequireTLS && !strings.HasPrefix(strings.ToLower(target), "https://") {
		return fmt.Errorf("TLS required for distributed peer %q", peerURL)
	}
	req, err := http.NewRequestWithContext(ctx, http.MethodGet, target, nil)
	if err != nil {
		return err
	}
	if h.APIKey != "" {
		req.Header.Set("Authorization", "Bearer "+h.APIKey)
	}
	resp, err := h.HTTPClient.Do(req)
	if err != nil {
		return err
	}
	defer drainAndClose(resp.Body)
	_, _ = io.Copy(io.Discard, io.LimitReader(resp.Body, 4096))
	if resp.StatusCode != http.StatusOK {
		return fmt.Errorf("health check returned HTTP %s", resp.Status)
	}
	return nil
}

// Status returns the last known PeerStatus for peerURL.
func (h *PeerHealthChecker) Status(peerURL string) (PeerStatus, bool) {
	h.mu.RLock()
	defer h.mu.RUnlock()
	st, ok := h.statuses[peerURL]
	return st, ok
}

// StartBackgroundLoop periodically checks all peers until ctx is canceled.
func (h *PeerHealthChecker) StartBackgroundLoop(ctx context.Context, peers []string, interval time.Duration) {
	if interval <= 0 {
		interval = 10 * time.Second
	}
	go func() {
		ticker := time.NewTicker(interval)
		defer ticker.Stop()
		for {
			for _, p := range peers {
				if ctx.Err() != nil {
					return
				}
				h.CheckPeer(ctx, p)
			}
			select {
			case <-ctx.Done():
				return
			case <-ticker.C:
			}
		}
	}()
}

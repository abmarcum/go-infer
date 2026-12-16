package server

import (
	"context"
	"crypto/rand"
	"encoding/hex"
	"fmt"
	"io"
	"math"
	"net/http"
	"strconv"
	"strings"
	"sync"
	"sync/atomic"
	"time"
)

type reqIDContextKey struct{}

// RequestIDFromContext retrieves the X-Request-ID attached to a request context.
func RequestIDFromContext(ctx context.Context) string {
	if ctx == nil {
		return ""
	}
	if v, ok := ctx.Value(reqIDContextKey{}).(string); ok {
		return v
	}
	return ""
}

var reqIDFallbackSeq uint64

func resolveRequestID(r *http.Request) string {
	if raw := strings.TrimSpace(r.Header.Get("X-Request-ID")); raw != "" && len(raw) <= 128 && isSafeRequestID(raw) {
		return raw
	}
	var b [8]byte
	if _, err := rand.Read(b[:]); err == nil {
		return "req-" + hex.EncodeToString(b[:])
	}
	return fmt.Sprintf("req-%d-%d", time.Now().UnixNano(), atomic.AddUint64(&reqIDFallbackSeq, 1))
}

func isSafeRequestID(s string) bool {
	for i := 0; i < len(s); i++ {
		c := s[i]
		if !((c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z') || (c >= '0' && c <= '9') || c == '-' || c == '_' || c == '.') {
			return false
		}
	}
	return true
}

var defaultLatencyBuckets = []float64{
	0.005, 0.01, 0.025, 0.05, 0.1, 0.25, 0.5, 1.0, 2.5, 5.0, 10.0, 30.0, 60.0,
}

// atomicHistogram is a lock-free Prometheus histogram using atomic bucket counters.
type atomicHistogram struct {
	bounds  []float64
	buckets []atomic.Uint64
	count   atomic.Uint64
	sumBits atomic.Uint64 // IEEE-754 float64 bits updated via CAS
}

func newAtomicHistogram(bounds []float64) *atomicHistogram {
	cp := make([]float64, len(bounds))
	copy(cp, bounds)
	return &atomicHistogram{
		bounds:  cp,
		buckets: make([]atomic.Uint64, len(cp)),
	}
}

func (h *atomicHistogram) Observe(seconds float64) {
	if h == nil || seconds < 0 || math.IsNaN(seconds) {
		return
	}
	for i, b := range h.bounds {
		if seconds <= b {
			h.buckets[i].Add(1)
		}
	}
	h.count.Add(1)
	for {
		oldBits := h.sumBits.Load()
		newBits := math.Float64bits(math.Float64frombits(oldBits) + seconds)
		if h.sumBits.CompareAndSwap(oldBits, newBits) {
			break
		}
	}
}

func (h *atomicHistogram) WritePrometheus(w io.Writer, name, help string) {
	if h == nil {
		return
	}
	fmt.Fprintf(w, "# HELP %s %s\n", name, help)
	fmt.Fprintf(w, "# TYPE %s histogram\n", name)
	for i, b := range h.bounds {
		fmt.Fprintf(w, "%s_bucket{le=\"%s\"} %d\n", name, strconv.FormatFloat(b, 'g', -1, 64), h.buckets[i].Load())
	}
	total := h.count.Load()
	fmt.Fprintf(w, "%s_bucket{le=\"+Inf\"} %d\n", name, total)
	fmt.Fprintf(w, "%s_sum %.6f\n", name, math.Float64frombits(h.sumBits.Load()))
	fmt.Fprintf(w, "%s_count %d\n", name, total)
}

// statusCapturingWriter wraps http.ResponseWriter to track HTTP status codes while preserving http.Flusher.
type statusCapturingWriter struct {
	http.ResponseWriter
	status      int
	wroteHeader bool
}

func (w *statusCapturingWriter) WriteHeader(code int) {
	if !w.wroteHeader {
		w.status = code
		w.wroteHeader = true
	}
	w.ResponseWriter.WriteHeader(code)
}

func (w *statusCapturingWriter) Write(p []byte) (int, error) {
	if !w.wroteHeader {
		w.status = http.StatusOK
		w.wroteHeader = true
	}
	return w.ResponseWriter.Write(p)
}

func (w *statusCapturingWriter) Flush() {
	if f, ok := w.ResponseWriter.(http.Flusher); ok {
		f.Flush()
	}
}

func (w *statusCapturingWriter) Unwrap() http.ResponseWriter {
	return w.ResponseWriter
}

// parseStopSequences extracts OpenAI-style stop sequences (string or []string, max 4 per OpenAI spec).
func parseStopSequences(raw interface{}) []string {
	if raw == nil {
		return nil
	}
	var out []string
	switch v := raw.(type) {
	case string:
		if v != "" {
			out = append(out, v)
		}
	case []string:
		for _, s := range v {
			if s != "" {
				out = append(out, s)
			}
		}
	case []interface{}:
		for _, item := range v {
			if s, ok := item.(string); ok && s != "" {
				out = append(out, s)
			}
		}
	}
	if len(out) > 8 {
		out = out[:8]
	}
	return out
}

// stopSequenceFilter buffers just enough trailing bytes to guarantee stop sequences are never leaked
// during token streaming, while emitting safe prefixes immediately.
type stopSequenceFilter struct {
	stops    []string
	maxLen   int
	pending  string
	stopped  bool
}

func newStopSequenceFilter(stops []string) *stopSequenceFilter {
	if len(stops) == 0 {
		return nil
	}
	maxLen := 0
	for _, s := range stops {
		if len(s) > maxLen {
			maxLen = len(s)
		}
	}
	return &stopSequenceFilter{
		stops:  stops,
		maxLen: maxLen,
	}
}

// Feed appends token text and returns (safeToEmit, stopMatched).
func (f *stopSequenceFilter) Feed(tok string) (string, bool) {
	if f == nil {
		return tok, false
	}
	f.pending += tok

	// Check for earliest full match of any stop sequence
	earliestIdx := -1
	for _, stop := range f.stops {
		if idx := strings.Index(f.pending, stop); idx >= 0 {
			if earliestIdx < 0 || idx < earliestIdx {
				earliestIdx = idx
			}
		}
	}
	if earliestIdx >= 0 {
		emit := f.pending[:earliestIdx]
		f.pending = ""
		f.stopped = true
		return emit, true
	}

	// Keep only the longest suffix that could be a prefix of any stop sequence
	keep := 0
	maxCheck := f.maxLen - 1
	if len(f.pending) < maxCheck {
		maxCheck = len(f.pending)
	}
	for l := maxCheck; l >= 1; l-- {
		suffix := f.pending[len(f.pending)-l:]
		for _, stop := range f.stops {
			if len(stop) > l && strings.HasPrefix(stop, suffix) {
				keep = l
				break
			}
		}
		if keep > 0 {
			break
		}
	}

	emitLen := len(f.pending) - keep
	if emitLen <= 0 {
		return "", false
	}
	emit := f.pending[:emitLen]
	f.pending = f.pending[emitLen:]
	return emit, false
}

// Flush returns any buffered trailing text when generation ends without hitting a stop sequence.
func (f *stopSequenceFilter) Flush() string {
	if f == nil || f.stopped {
		return ""
	}
	out := f.pending
	f.pending = ""
	return out
}

// trimAtStopSequence truncates text at the earliest matching stop sequence and reports whether one matched.
func trimAtStopSequence(text string, stops []string) (string, bool) {
	if len(stops) == 0 {
		return text, false
	}
	earliest := -1
	for _, stop := range stops {
		if idx := strings.Index(text, stop); idx >= 0 {
			if earliest < 0 || idx < earliest {
				earliest = idx
			}
		}
	}
	if earliest >= 0 {
		return text[:earliest], true
	}
	return text, false
}

// sseWriter serializes SSE frame writes and periodic ": keep-alive\n\n" heartbeats
// so reverse proxies do not drop idle connections during long prompt prefills.
type sseWriter struct {
	mu      sync.Mutex
	w       http.ResponseWriter
	flusher http.Flusher
	lastAct atomic.Int64
}

func newSSEWriter(w http.ResponseWriter, flusher http.Flusher) *sseWriter {
	sw := &sseWriter{w: w, flusher: flusher}
	sw.lastAct.Store(time.Now().UnixNano())
	return sw
}

func (sw *sseWriter) Write(p []byte) error {
	sw.mu.Lock()
	defer sw.mu.Unlock()
	_, err := sw.w.Write(p)
	if err == nil && sw.flusher != nil {
		sw.flusher.Flush()
	}
	sw.lastAct.Store(time.Now().UnixNano())
	return err
}

// StartHeartbeat emits ": keep-alive\n\n" comments when idle for interval.
// The returned stop function blocks until the heartbeat goroutine has exited.
func (sw *sseWriter) StartHeartbeat(ctx context.Context, interval time.Duration) func() {
	if interval <= 0 {
		return func() {}
	}
	done := make(chan struct{})
	exited := make(chan struct{})
	go func() {
		defer close(exited)
		ticker := time.NewTicker(interval)
		defer ticker.Stop()
		for {
			select {
			case <-done:
				return
			case <-ctx.Done():
				return
			case now := <-ticker.C:
				if now.UnixNano()-sw.lastAct.Load() >= interval.Nanoseconds() {
					if err := sw.Write([]byte(": keep-alive\n\n")); err != nil {
						return
					}
				}
			}
		}
	}()
	var once sync.Once
	return func() {
		once.Do(func() {
			close(done)
			<-exited
		})
	}
}

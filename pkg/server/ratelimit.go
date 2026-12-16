package server

import (
	"crypto/sha256"
	"encoding/hex"
	"math"
	"net"
	"net/http"
	"strings"
	"sync"
	"time"
)

type tokenBucket struct {
	tokens   float64
	lastTime time.Time
}

// RateLimiter implements a pure-stdlib per-client (API key or IP) token-bucket rate limiter
// with bounded memory eviction.
type RateLimiter struct {
	mu           sync.Mutex
	rps          float64
	burst        float64
	buckets      map[string]*tokenBucket
	lastCleanup  time.Time
	staleTTL     time.Duration
	maxBuckets   int
	nowFunc      func() time.Time
}

// NewRateLimiter creates a per-key token bucket limiter allowing rps requests/sec with burst capacity.
func NewRateLimiter(rps float64, burst int) *RateLimiter {
	if rps <= 0 {
		return nil
	}
	if burst <= 0 {
		burst = int(math.Ceil(rps))
		if burst < 1 {
			burst = 1
		}
	}
	return &RateLimiter{
		rps:        rps,
		burst:      float64(burst),
		buckets:    make(map[string]*tokenBucket),
		staleTTL:   10 * time.Minute,
		maxBuckets: 10000,
		nowFunc:    time.Now,
	}
}

// Allow consumes one token for key, returning (true, 0) if allowed or (false, retryAfterSeconds) if limited.
func (rl *RateLimiter) Allow(key string) (bool, int) {
	if rl == nil || rl.rps <= 0 {
		return true, 0
	}

	rl.mu.Lock()
	defer rl.mu.Unlock()

	now := rl.nowFunc()
	if rl.lastCleanup.IsZero() {
		rl.lastCleanup = now
	}
	if now.Sub(rl.lastCleanup) >= time.Minute || len(rl.buckets) > rl.maxBuckets {
		rl.evictStaleLocked(now)
	}

	b, ok := rl.buckets[key]
	if !ok {
		b = &tokenBucket{
			tokens:   rl.burst,
			lastTime: now,
		}
		rl.buckets[key] = b
	} else {
		elapsed := now.Sub(b.lastTime).Seconds()
		if elapsed > 0 {
			b.tokens += elapsed * rl.rps
			if b.tokens > rl.burst {
				b.tokens = rl.burst
			}
			b.lastTime = now
		}
	}

	if b.tokens >= 1.0 {
		b.tokens -= 1.0
		return true, 0
	}

	deficit := 1.0 - b.tokens
	retrySec := int(math.Ceil(deficit / rl.rps))
	if retrySec < 1 {
		retrySec = 1
	}
	return false, retrySec
}

func (rl *RateLimiter) evictStaleLocked(now time.Time) {
	for k, b := range rl.buckets {
		if now.Sub(b.lastTime) > rl.staleTTL {
			delete(rl.buckets, k)
		}
	}
	// Hard cap eviction if still above maxBuckets under IP flood
	if len(rl.buckets) > rl.maxBuckets {
		excess := len(rl.buckets) - rl.maxBuckets/2
		for k := range rl.buckets {
			delete(rl.buckets, k)
			excess--
			if excess <= 0 {
				break
			}
		}
	}
	rl.lastCleanup = now
}

// clientRateKey derives a stable rate-limit identity from Bearer API key (hashed) or remote IP.
func clientRateKey(r *http.Request) string {
	auth := strings.TrimSpace(r.Header.Get("Authorization"))
	if len(auth) > 7 && strings.EqualFold(auth[:7], "Bearer ") {
		tok := strings.TrimSpace(auth[7:])
		if tok != "" {
			sum := sha256.Sum256([]byte(tok))
			return "key:" + hex.EncodeToString(sum[:8])
		}
	}
	host, _, err := net.SplitHostPort(strings.TrimSpace(r.RemoteAddr))
	if err == nil && host != "" {
		return "ip:" + host
	}
	if r.RemoteAddr != "" {
		return "ip:" + strings.TrimSpace(r.RemoteAddr)
	}
	return "ip:unknown"
}

package distributed

import (
	"context"
	"encoding/json"
	"fmt"
	"io"
	"net/http"
	"strings"
	"sync"
	"time"
)

// TPCoordinator coordinates Tensor Parallelism AllReduce operations across distributed workers.
type TPCoordinator struct {
	Rank       int
	WorldSize  int
	Peers      []string // URLs of all peer nodes (http://, https://, tcp://, or unix://)
	HTTPClient *http.Client
	StreamPool *StreamConnPool
	APIKey     string
	RequireTLS bool
	UseBinary  bool // Use compact IEEE-754 binary framing (~3x smaller, ~20x faster than JSON)
	mu         sync.Mutex
	stepSeq    uint64
}

// NewTPCoordinator creates a new Tensor Parallelism coordinator for rank i out of N peers.
func NewTPCoordinator(rank int, peers []string) *TPCoordinator {
	return &TPCoordinator{
		Rank:       rank,
		WorldSize:  len(peers),
		Peers:      peers,
		HTTPClient: newClusterHTTPClient(5 * time.Second),
		StreamPool: NewStreamConnPool(5 * time.Second),
	}
}

// AllReduce sums partial result vectors from all peer ranks and returns the synchronized total.
func (c *TPCoordinator) AllReduce(localVec []float32) ([]float32, error) {
	return c.AllReduceContext(context.Background(), localVec)
}

// AllReduceContext sums partial result vectors across all peer ranks with context cancellation support.
func (c *TPCoordinator) AllReduceContext(ctx context.Context, localVec []float32) ([]float32, error) {
	if c.WorldSize <= 1 {
		return localVec, nil
	}

	c.mu.Lock()
	c.stepSeq++
	step := c.stepSeq
	c.mu.Unlock()

	// Serialize once before fan-out instead of re-encoding the same vector per peer.
	reqBody := TPReduceRequest{
		Rank:   c.Rank,
		StepID: step,
		Vector: localVec,
	}

	var (
		binPayload  []byte
		httpPayload []byte
		err         error
		contentType = ContentTypeJSON
		accept      = ContentTypeJSON
		hasStream   bool
		hasHTTP     bool
	)
	for i, peerURL := range c.Peers {
		if i == c.Rank {
			continue
		}
		if isStreamPeer(peerURL) {
			hasStream = true
		} else {
			hasHTTP = true
		}
	}
	if hasStream || c.UseBinary {
		binPayload, err = EncodeTPReduceRequest(&reqBody)
		if err != nil {
			return nil, fmt.Errorf("encode binary tp reduce request: %w", err)
		}
	}
	if hasHTTP {
		if c.UseBinary {
			httpPayload = binPayload
			contentType = ContentTypeBinary
			accept = ContentTypeBinary + ", " + ContentTypeJSON
		} else {
			httpPayload, err = json.Marshal(reqBody)
			if err != nil {
				return nil, fmt.Errorf("marshal tp reduce request: %w", err)
			}
		}
	}

	if hasStream && c.StreamPool == nil {
		c.StreamPool = NewStreamConnPool(5 * time.Second)
	}

	result := make([]float32, len(localVec))
	copy(result, localVec)

	var wg sync.WaitGroup
	var errMu sync.Mutex
	var firstErr error
	recordErr := func(e error) {
		errMu.Lock()
		if firstErr == nil {
			firstErr = e
		}
		errMu.Unlock()
	}

	// Broadcast local partial vector to all other peer ranks
	for i, peerURL := range c.Peers {
		if i == c.Rank {
			continue
		}

		wg.Add(1)
		go func(url string, peerRank int) {
			defer wg.Done()

			var sumVec []float32
			if isStreamPeer(url) {
				respBytes, err := c.StreamPool.Call(ctx, url, OpTPReduce, binPayload)
				if err != nil {
					recordErr(fmt.Errorf("peer %s stream error: %w", url, err))
					return
				}
				res, err := DecodeTPReduceResponse(newByteReader(respBytes))
				if err != nil {
					recordErr(fmt.Errorf("peer %s decode stream response error: %w", url, err))
					return
				}
				sumVec = res.SumVector
			} else {
				httpReq, err := newClusterRequest(ctx, url, "/v1/dist/tp-reduce", contentType, accept, httpPayload, c.APIKey, c.RequireTLS)
				if err != nil {
					recordErr(fmt.Errorf("peer %s request error: %w", url, err))
					return
				}
				resp, err := c.HTTPClient.Do(httpReq)
				if err != nil {
					recordErr(fmt.Errorf("peer %s error: %w", url, err))
					return
				}
				defer drainAndClose(resp.Body)

				if resp.StatusCode != http.StatusOK {
					recordErr(fmt.Errorf("peer %s returned HTTP %s", url, resp.Status))
					return
				}

				limited := io.LimitReader(resp.Body, maxDistResponseBytes)
				if strings.HasPrefix(resp.Header.Get("Content-Type"), ContentTypeBinary) {
					res, err := DecodeTPReduceResponse(limited)
					if err != nil {
						recordErr(fmt.Errorf("peer %s decode binary response error: %w", url, err))
						return
					}
					sumVec = res.SumVector
				} else {
					var res TPReduceResponse
					if err := json.NewDecoder(limited).Decode(&res); err != nil {
						recordErr(fmt.Errorf("peer %s decode response error: %w", url, err))
						return
					}
					sumVec = res.SumVector
				}
			}

			if len(sumVec) != len(result) {
				recordErr(fmt.Errorf("peer %s vector length mismatch: got %d, want %d", url, len(sumVec), len(result)))
				return
			}

			errMu.Lock()
			for j := range result {
				result[j] += sumVec[j]
			}
			errMu.Unlock()
		}(peerURL, i)
	}

	wg.Wait()
	if firstErr != nil {
		return nil, firstErr
	}

	return result, nil
}

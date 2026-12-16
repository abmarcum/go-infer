package engine

import (
	"testing"
)

func TestPrefixCacheLookupAndStore(t *testing.T) {
	pc := NewPrefixCache(10)
	kv := NewKVCache(4, 128, 64)

	// Simulate populating KV cache with non-zero activations
	for l := 0; l < 4; l++ {
		for i := 0; i < 64*10; i++ {
			kv.Key[l][i] = float32(i + 1)
			kv.Value[l][i] = float32(i + 2)
		}
	}

	tokens := []int{101, 202, 303, 404, 505}
	pc.Store(tokens, kv)

	// Exact match search for a longer extension of tokens
	queryTokens := []int{101, 202, 303, 404, 505, 606, 707}
	matchedLen, clonedKV := pc.FindLongestPrefix(queryTokens)

	if matchedLen != 5 {
		t.Fatalf("Expected matched length 5, got %d", matchedLen)
	}
	if clonedKV == nil {
		t.Fatalf("Expected non-nil cloned KV cache")
	}

	// Verify cloned contents match
	if clonedKV.Key[0][0] != kv.Key[0][0] {
		t.Errorf("Cloned KV data mismatch: got %f, want %f", clonedKV.Key[0][0], kv.Key[0][0])
	}
}

func TestPrefixCacheMiss(t *testing.T) {
	pc := NewPrefixCache(10)
	queryTokens := []int{999, 888, 777}
	matchedLen, clonedKV := pc.FindLongestPrefix(queryTokens)

	if matchedLen != 0 || clonedKV != nil {
		t.Errorf("Expected miss (0, nil), got (%d, %v)", matchedLen, clonedKV)
	}
}

func TestPrefixCacheLRUEvictionAndPartialSnapshot(t *testing.T) {
	pc := NewPrefixCache(2)
	kv := NewQuantizedKVCache(2, 256, 32, KVTypeQ8_0)
	kVec := make([]float32, 32)
	vVec := make([]float32, 32)
	for i := range kVec {
		kVec[i] = float32(i + 1)
		vVec[i] = float32(i + 2)
	}
	kv.Write(0, 0, kVec, vVec)

	pc.Store([]int{1, 2, 3, 4}, kv)
	pc.Store([]int{5, 6, 7, 8}, kv)
	// Touch first entry so [5,6,7,8] becomes LRU
	if n, got := pc.FindLongestPrefix([]int{1, 2, 3, 4, 9}); n != 4 || got == nil || got.Type != KVTypeQ8_0 {
		t.Fatalf("Expected hit of length 4 with Q8_0 cache, got (%d, %v)", n, got)
	}
	// Adding third entry should evict [5,6,7,8]
	pc.Store([]int{10, 11, 12, 13}, kv)
	if n, _ := pc.FindLongestPrefix([]int{5, 6, 7, 8, 9}); n != 0 {
		t.Errorf("Expected LRU entry [5,6,7,8] to be evicted, got hit len %d", n)
	}
	if n, _ := pc.FindLongestPrefix([]int{1, 2, 3, 4, 9}); n != 4 {
		t.Errorf("Expected recently-used entry [1,2,3,4] to remain cached, got %d", n)
	}
}

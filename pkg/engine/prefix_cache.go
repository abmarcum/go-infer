package engine

import (
	"container/list"
	"sync"
)

// compactKVSnapshot stores only the populated [0, len) prefix slots of a KVCache
// instead of full MaxSeq capacity, cutting PrefixCache memory consumption dramatically.
type compactKVSnapshot struct {
	Type    KVCacheType
	MaxSeq  int
	KVDim   int
	Slots   int
	Key     [][]float32
	Value   [][]float32
	KeyQ8   [][]byte
	ValueQ8 [][]byte
	KeyQ4   [][]byte
	ValueQ4 [][]byte
}

func captureKVSnapshot(src *KVCache, slots int) *compactKVSnapshot {
	if src == nil || slots <= 0 {
		return nil
	}
	if slots > src.MaxSeq {
		slots = src.MaxSeq
	}
	snap := &compactKVSnapshot{
		Type:   src.Type,
		MaxSeq: src.MaxSeq,
		KVDim:  src.KVDim,
		Slots:  slots,
	}

	switch src.Type {
	case KVTypeQ8_0:
		numLayers := len(src.KeyQ8)
		bytesPerVec := ((src.KVDim + 31) / 32) * 34
		nBytes := slots * bytesPerVec
		snap.KeyQ8 = make([][]byte, numLayers)
		snap.ValueQ8 = make([][]byte, numLayers)
		for l := 0; l < numLayers; l++ {
			c := nBytes
			if c > len(src.KeyQ8[l]) {
				c = len(src.KeyQ8[l])
			}
			snap.KeyQ8[l] = make([]byte, c)
			snap.ValueQ8[l] = make([]byte, c)
			copy(snap.KeyQ8[l], src.KeyQ8[l][:c])
			copy(snap.ValueQ8[l], src.ValueQ8[l][:c])
		}
	case KVTypeQ4_0:
		numLayers := len(src.KeyQ4)
		bytesPerVec := ((src.KVDim + 31) / 32) * 18
		nBytes := slots * bytesPerVec
		snap.KeyQ4 = make([][]byte, numLayers)
		snap.ValueQ4 = make([][]byte, numLayers)
		for l := 0; l < numLayers; l++ {
			c := nBytes
			if c > len(src.KeyQ4[l]) {
				c = len(src.KeyQ4[l])
			}
			snap.KeyQ4[l] = make([]byte, c)
			snap.ValueQ4[l] = make([]byte, c)
			copy(snap.KeyQ4[l], src.KeyQ4[l][:c])
			copy(snap.ValueQ4[l], src.ValueQ4[l][:c])
		}
	default:
		numLayers := len(src.Key)
		nFloats := slots * src.KVDim
		snap.Key = make([][]float32, numLayers)
		snap.Value = make([][]float32, numLayers)
		for l := 0; l < numLayers; l++ {
			c := nFloats
			if c > len(src.Key[l]) {
				c = len(src.Key[l])
			}
			snap.Key[l] = make([]float32, c)
			snap.Value[l] = make([]float32, c)
			copy(snap.Key[l], src.Key[l][:c])
			copy(snap.Value[l], src.Value[l][:c])
		}
	}
	return snap
}

func (s *compactKVSnapshot) restoreToKVCache() *KVCache {
	if s == nil {
		return nil
	}
	numLayers := len(s.Key)
	if numLayers == 0 {
		numLayers = len(s.KeyQ8)
	}
	if numLayers == 0 {
		numLayers = len(s.KeyQ4)
	}
	dst := NewQuantizedKVCache(numLayers, s.MaxSeq, s.KVDim, s.Type)
	dst.CurPos = s.Slots

	switch s.Type {
	case KVTypeQ8_0:
		for l := 0; l < numLayers; l++ {
			copy(dst.KeyQ8[l], s.KeyQ8[l])
			copy(dst.ValueQ8[l], s.ValueQ8[l])
		}
	case KVTypeQ4_0:
		for l := 0; l < numLayers; l++ {
			copy(dst.KeyQ4[l], s.KeyQ4[l])
			copy(dst.ValueQ4[l], s.ValueQ4[l])
		}
	default:
		for l := 0; l < numLayers; l++ {
			copy(dst.Key[l], s.Key[l])
			copy(dst.Value[l], s.Value[l])
		}
	}
	return dst
}

type trieNode struct {
	children map[int]*trieNode
	parent   *trieNode
	token    int
	entry    *KVCacheEntry
}

// KVCacheEntry holds a cached compact KV-cache snapshot and its associated token sequence.
type KVCacheEntry struct {
	Tokens   []int
	snapshot *compactKVSnapshot
	node     *trieNode
	lruElem  *list.Element
}

// PrefixCache stores reusable KV-cache states in a token trie with O(N) zero-alloc lookup and LRU eviction.
type PrefixCache struct {
	mu      sync.Mutex
	root    *trieNode
	lru     *list.List
	maxSize int
}

// NewPrefixCache creates a thread-safe prefix cache with a maximum entry capacity.
func NewPrefixCache(maxSize int) *PrefixCache {
	if maxSize <= 0 {
		maxSize = 32
	}
	return &PrefixCache{
		root:    &trieNode{children: make(map[int]*trieNode)},
		lru:     list.New(),
		maxSize: maxSize,
	}
}

// FindLongestPrefix searches the token trie in O(N) time for the longest matching cached prefix.
// Returns the matched length and a freshly restored KVCache copy, or (0, nil) on miss.
func (pc *PrefixCache) FindLongestPrefix(tokens []int) (int, *KVCache) {
	if pc == nil || len(tokens) < 2 {
		return 0, nil
	}

	pc.mu.Lock()
	defer pc.mu.Unlock()

	cur := pc.root
	var bestEntry *KVCacheEntry
	bestLen := 0

	// Walk strict prefixes tokens[:1] .. tokens[:len(tokens)-1]
	limit := len(tokens) - 1
	for i := 0; i < limit; i++ {
		next, ok := cur.children[tokens[i]]
		if !ok {
			break
		}
		cur = next
		if cur.entry != nil {
			bestEntry = cur.entry
			bestLen = i + 1
		}
	}

	if bestEntry == nil || bestEntry.snapshot == nil {
		return 0, nil
	}

	pc.lru.MoveToFront(bestEntry.lruElem)
	return bestLen, bestEntry.snapshot.restoreToKVCache()
}

// Store inserts a completed prompt's compact KV-cache snapshot into the prefix trie.
func (pc *PrefixCache) Store(tokens []int, kv *KVCache) {
	if pc == nil || len(tokens) < 4 || kv == nil {
		return
	}

	snap := captureKVSnapshot(kv, len(tokens))
	if snap == nil {
		return
	}

	pc.mu.Lock()
	defer pc.mu.Unlock()

	cur := pc.root
	for _, tok := range tokens {
		if cur.children == nil {
			cur.children = make(map[int]*trieNode)
		}
		next, ok := cur.children[tok]
		if !ok {
			next = &trieNode{parent: cur, token: tok}
			cur.children[tok] = next
		}
		cur = next
	}

	if cur.entry != nil {
		cur.entry.snapshot = snap
		pc.lru.MoveToFront(cur.entry.lruElem)
		return
	}

	// Evict least-recently-used entry if at capacity
	for pc.lru.Len() >= pc.maxSize {
		oldest := pc.lru.Back()
		if oldest == nil {
			break
		}
		pc.lru.Remove(oldest)
		evicted := oldest.Value.(*KVCacheEntry)
		if evicted.node != nil {
			evicted.node.entry = nil
			pc.pruneEmptyNodes(evicted.node)
		}
	}

	entry := &KVCacheEntry{
		Tokens:   append([]int(nil), tokens...),
		snapshot: snap,
		node:     cur,
	}
	entry.lruElem = pc.lru.PushFront(entry)
	cur.entry = entry
}

func (pc *PrefixCache) pruneEmptyNodes(node *trieNode) {
	for node != nil && node != pc.root && node.entry == nil && len(node.children) == 0 {
		parent := node.parent
		if parent != nil {
			delete(parent.children, node.token)
		}
		node = parent
	}
}

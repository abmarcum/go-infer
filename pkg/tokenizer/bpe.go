package tokenizer

import (
	"container/heap"
	"fmt"
	"strconv"
	"strings"
	"sync"
)

var (
	byteToUnicode [256]string
	unicodeToByte map[rune]byte
	gpt2Once      sync.Once
)

func initGPT2ByteMap() {
	unicodeToByte = make(map[rune]byte, 256)
	isDirect := func(b int) bool {
		return (b >= int('!') && b <= int('~')) || (b >= 0xA1 && b <= 0xAC) || (b >= 0xAE && b <= 0xFF)
	}

	n := 0
	for b := 0; b < 256; b++ {
		if isDirect(b) {
			r := rune(b)
			byteToUnicode[b] = string(r)
			unicodeToByte[r] = byte(b)
		} else {
			r := rune(256 + n)
			byteToUnicode[b] = string(r)
			unicodeToByte[r] = byte(b)
			n++
		}
	}
}

type mergePair struct {
	left  int
	right int
}

type mergeEntry struct {
	rank     int
	mergedID int
}

type specialTrieNode struct {
	children map[byte]*specialTrieNode
	hasToken bool
	tokenID  int
	tokenStr string
}

// Tokenizer implements a Byte-Pair Encoding (BPE) tokenizer compatible with GGUF models.
type Tokenizer struct {
	Vocab         []string
	TokenToID     map[string]int
	Merges        map[string]int
	Scores        []float32
	BosTokenID    int
	EosTokenID    int
	EotTokenID    int
	SpecialTokens       map[string]int
	ByteFallback        bool
	IsByteBPE           bool
	UseQwenPreTokenizer bool

	// Precomputed O(1) lookup structures for fast BPE encoding
	pairMerges  map[mergePair]mergeEntry
	specialTrie *specialTrieNode
}

// NewTokenizer constructs a Tokenizer instance from vocabulary and merge rules.
func NewTokenizer(vocab []string, merges []string, bosID, eosID int) *Tokenizer {
	gpt2Once.Do(initGPT2ByteMap)

	t2i := make(map[string]int, len(vocab))
	special := make(map[string]int)

	for id, token := range vocab {
		t2i[token] = id
		if strings.HasPrefix(token, "<|") && strings.HasSuffix(token, "|>") {
			special[token] = id
		} else if strings.HasPrefix(token, "<") && strings.HasSuffix(token, ">") && !strings.HasPrefix(token, "<0x") {
			special[token] = id
		}
	}

	mergeMap := make(map[string]int, len(merges))
	pairMerges := make(map[mergePair]mergeEntry, len(merges))
	for rank, m := range merges {
		mergeMap[m] = rank
		if sp := strings.IndexByte(m, ' '); sp > 0 && sp < len(m)-1 {
			p1 := m[:sp]
			p2 := m[sp+1:]
			id1, ok1 := t2i[p1]
			id2, ok2 := t2i[p2]
			if ok1 && ok2 {
				if mergedID, okM := t2i[p1+p2]; okM {
					pair := mergePair{left: id1, right: id2}
					if existing, exists := pairMerges[pair]; !exists || rank < existing.rank {
						pairMerges[pair] = mergeEntry{rank: rank, mergedID: mergedID}
					}
				}
			}
		}
	}

	var specialRoot *specialTrieNode
	if len(special) > 0 {
		specialRoot = &specialTrieNode{}
		for tokStr, id := range special {
			if len(tokStr) == 0 {
				continue
			}
			cur := specialRoot
			for i := 0; i < len(tokStr); i++ {
				b := tokStr[i]
				if cur.children == nil {
					cur.children = make(map[byte]*specialTrieNode)
				}
				nxt, ok := cur.children[b]
				if !ok {
					nxt = &specialTrieNode{}
					cur.children[b] = nxt
				}
				cur = nxt
			}
			cur.hasToken = true
			cur.tokenID = id
			cur.tokenStr = tokStr
		}
	}

	eotID := -1
	if id, ok := t2i["<|eot_id|>"]; ok {
		eotID = id
	} else if id, ok := t2i["<|im_end|>"]; ok {
		eotID = id
	} else {
		eotID = eosID
	}

	isByteBPE := false
	checkLen := len(vocab)
	if checkLen > 1000 {
		checkLen = 1000
	}
	for _, v := range vocab[:checkLen] {
		if strings.Contains(v, "Ġ") || strings.Contains(v, "Ċ") {
			isByteBPE = true
			break
		}
	}

	return &Tokenizer{
		Vocab:         vocab,
		TokenToID:     t2i,
		Merges:        mergeMap,
		BosTokenID:    bosID,
		EosTokenID:    eosID,
		EotTokenID:    eotID,
		SpecialTokens: special,
		ByteFallback:  true,
		IsByteBPE:     isByteBPE,
		pairMerges:    pairMerges,
		specialTrie:   specialRoot,
	}
}

// Encode converts raw text into token IDs via BPE merges.
func (t *Tokenizer) Encode(text string, addBos bool) []int {
	var tokens []int
	if addBos && t.BosTokenID >= 0 {
		tokens = append(tokens, t.BosTokenID)
	}

	if len(text) == 0 {
		return tokens
	}

	// Split text by special tokens if present
	segments := t.splitSpecialTokens(text)
	for _, seg := range segments {
		if seg.isSpecial {
			tokens = append(tokens, seg.tokenID)
			continue
		}

		if t.UseQwenPreTokenizer {
			for _, piece := range qwenPreTokenize(seg.text) {
				tokens = append(tokens, t.encodeSegment(piece)...)
			}
		} else {
			segTokens := t.encodeSegment(seg.text)
			tokens = append(tokens, segTokens...)
		}
	}

	return tokens
}

type segment struct {
	text      string
	isSpecial bool
	tokenID   int
}

// splitSpecialTokens splits text around special tokens in a single O(N) pass using the prebuilt byte trie.
func (t *Tokenizer) splitSpecialTokens(text string) []segment {
	if t.specialTrie == nil || len(t.SpecialTokens) == 0 {
		return []segment{{text: text, isSpecial: false}}
	}

	var result []segment
	segStart := 0
	i := 0
	n := len(text)

	for i < n {
		// Quick check: does any special token start with text[i]?
		node, ok := t.specialTrie.children[text[i]]
		if !ok {
			i++
			continue
		}

		// Follow trie to find the longest special token starting at i
		matchLen := 0
		var matchNode *specialTrieNode
		j := i + 1
		if node.hasToken {
			matchLen = 1
			matchNode = node
		}
		for j < n && node.children != nil {
			nextNode, exists := node.children[text[j]]
			if !exists {
				break
			}
			node = nextNode
			j++
			if node.hasToken {
				matchLen = j - i
				matchNode = node
			}
		}

		if matchNode != nil {
			if i > segStart {
				result = append(result, segment{text: text[segStart:i], isSpecial: false})
			}
			result = append(result, segment{text: matchNode.tokenStr, isSpecial: true, tokenID: matchNode.tokenID})
			i += matchLen
			segStart = i
		} else {
			i++
		}
	}

	if segStart < n {
		result = append(result, segment{text: text[segStart:], isSpecial: false})
	}
	return result
}

type bpeMergeCandidate struct {
	rank  int
	left  int
	right int
}

type bpeMinHeap []bpeMergeCandidate

func (h bpeMinHeap) Len() int { return len(h) }
func (h bpeMinHeap) Less(i, j int) bool {
	if h[i].rank != h[j].rank {
		return h[i].rank < h[j].rank
	}
	return h[i].left < h[j].left
}
func (h bpeMinHeap) Swap(i, j int)       { h[i], h[j] = h[j], h[i] }
func (h *bpeMinHeap) Push(x interface{}) { *h = append(*h, x.(bpeMergeCandidate)) }
func (h *bpeMinHeap) Pop() interface{} {
	old := *h
	n := len(old)
	item := old[n-1]
	*h = old[:n-1]
	return item
}

func (t *Tokenizer) lookupMerge(id1, id2 int) (mergeEntry, bool) {
	if t.pairMerges != nil {
		e, ok := t.pairMerges[mergePair{left: id1, right: id2}]
		return e, ok
	}
	if id1 < 0 || id1 >= len(t.Vocab) || id2 < 0 || id2 >= len(t.Vocab) {
		return mergeEntry{}, false
	}
	t1 := t.Vocab[id1]
	t2 := t.Vocab[id2]
	if rank, exists := t.Merges[t1+" "+t2]; exists {
		if mergedID, ok := t.TokenToID[t1+t2]; ok {
			return mergeEntry{rank: rank, mergedID: mergedID}, true
		}
	}
	return mergeEntry{}, false
}

func (t *Tokenizer) encodeSegment(text string) []int {
	if len(text) == 0 {
		return nil
	}

	tokens := make([]int, 0, len(text))
	if t.IsByteBPE {
		var mapped strings.Builder
		mapped.Grow(len(text))
		for i := 0; i < len(text); i++ {
			mapped.WriteString(byteToUnicode[text[i]])
		}
		for _, r := range mapped.String() {
			ch := string(r)
			if id, ok := t.TokenToID[ch]; ok {
				tokens = append(tokens, id)
			} else if id, ok := t.TokenToID[fmt.Sprintf("<0x%02X>", unicodeToByte[r])]; ok {
				tokens = append(tokens, id)
			}
		}
	} else {
		// Initial tokenization at byte level or individual characters
		for i := 0; i < len(text); i++ {
			b := text[i : i+1]
			if id, ok := t.TokenToID[b]; ok {
				tokens = append(tokens, id)
			} else if t.ByteFallback {
				byteToken := fmt.Sprintf("<0x%02X>", text[i])
				if id, ok := t.TokenToID[byteToken]; ok {
					tokens = append(tokens, id)
				} else {
					tokens = append(tokens, int(text[i]))
				}
			}
		}
	}

	n := len(tokens)
	if n < 2 || (len(t.pairMerges) == 0 && len(t.Merges) == 0) {
		return tokens
	}

	// O(N log N) BPE merge using doubly-linked node arrays + min-heap on merge rank
	prev := make([]int, n)
	next := make([]int, n)
	alive := make([]bool, n)
	for i := 0; i < n; i++ {
		prev[i] = i - 1
		next[i] = i + 1
		alive[i] = true
	}
	next[n-1] = -1

	h := make(bpeMinHeap, 0, n)
	for i := 0; i < n-1; i++ {
		if entry, ok := t.lookupMerge(tokens[i], tokens[i+1]); ok {
			h = append(h, bpeMergeCandidate{rank: entry.rank, left: i, right: i + 1})
		}
	}
	heap.Init(&h)

	for len(h) > 0 {
		cand := heap.Pop(&h).(bpeMergeCandidate)
		l, r := cand.left, cand.right
		if !alive[l] || !alive[r] || next[l] != r {
			continue
		}
		entry, ok := t.lookupMerge(tokens[l], tokens[r])
		if !ok || entry.rank != cand.rank {
			continue
		}

		// Merge right node into left node in O(1)
		tokens[l] = entry.mergedID
		alive[r] = false
		nr := next[r]
		next[l] = nr
		if nr != -1 {
			prev[nr] = l
			if nxtEntry, ok := t.lookupMerge(tokens[l], tokens[nr]); ok {
				heap.Push(&h, bpeMergeCandidate{rank: nxtEntry.rank, left: l, right: nr})
			}
		}
		pl := prev[l]
		if pl != -1 {
			if prevEntry, ok := t.lookupMerge(tokens[pl], tokens[l]); ok {
				heap.Push(&h, bpeMergeCandidate{rank: prevEntry.rank, left: pl, right: l})
			}
		}
	}

	out := make([]int, 0, n)
	for idx := 0; idx != -1; idx = next[idx] {
		if alive[idx] {
			out = append(out, tokens[idx])
		}
	}
	return out
}

// Decode converts token IDs back to a readable UTF-8 string.
func (t *Tokenizer) Decode(tokens []int) string {
	var rawBytes []byte
	for _, tok := range tokens {
		if tok < 0 || tok >= len(t.Vocab) {
			continue
		}
		piece := t.Vocab[tok]

		// Handle byte tokens <0xXX>
		if strings.HasPrefix(piece, "<0x") && strings.HasSuffix(piece, ">") && len(piece) == 6 {
			if hexVal, err := strconv.ParseUint(piece[3:5], 16, 8); err == nil {
				rawBytes = append(rawBytes, byte(hexVal))
				continue
			}
		}

		if t.IsByteBPE {
			for _, r := range piece {
				if b, ok := unicodeToByte[r]; ok {
					rawBytes = append(rawBytes, b)
				} else {
					rawBytes = append(rawBytes, []byte(string(r))...)
				}
			}
		} else {
			// Replace special space symbols: ' ' (\u2581) or 'Ġ' (\u0120)
			cleaned := strings.ReplaceAll(piece, " ", " ")
			cleaned = strings.ReplaceAll(cleaned, "Ġ", " ")
			rawBytes = append(rawBytes, []byte(cleaned)...)
		}
	}

	return string(rawBytes)
}

// DecodeToken decodes a single token into its string representation.
func (t *Tokenizer) DecodeToken(tok int) string {
	return t.Decode([]int{tok})
}

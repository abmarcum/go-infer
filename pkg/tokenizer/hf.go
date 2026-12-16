package tokenizer

import (
	"encoding/json"
	"fmt"
	"strings"
	"unicode"
	"unicode/utf8"
)

type hfTokenizerFile struct {
	AddedTokens []struct {
		ID      int    `json:"id"`
		Content string `json:"content"`
		Special bool   `json:"special"`
	} `json:"added_tokens"`
	Model struct {
		Type   string            `json:"type"`
		Vocab  map[string]int    `json:"vocab"`
		Merges []json.RawMessage `json:"merges"`
	} `json:"model"`
}

// NewFromHFTokenizerJSON builds a ByteLevel BPE Tokenizer from a HuggingFace tokenizer.json payload.
func NewFromHFTokenizerJSON(data []byte, bosID, eosID int) (*Tokenizer, error) {
	var hf hfTokenizerFile
	if err := json.Unmarshal(data, &hf); err != nil {
		return nil, fmt.Errorf("parse HuggingFace tokenizer.json: %w", err)
	}
	if len(hf.Model.Vocab) == 0 {
		return nil, fmt.Errorf("HuggingFace tokenizer.json has empty vocab")
	}

	maxID := 0
	for _, id := range hf.Model.Vocab {
		if id > maxID {
			maxID = id
		}
	}
	for _, at := range hf.AddedTokens {
		if at.ID > maxID {
			maxID = at.ID
		}
	}

	vocab := make([]string, maxID+1)
	for tok, id := range hf.Model.Vocab {
		if id >= 0 && id < len(vocab) {
			vocab[id] = tok
		}
	}
	for _, at := range hf.AddedTokens {
		if at.ID >= 0 && at.ID < len(vocab) {
			vocab[at.ID] = at.Content
		}
	}

	merges := make([]string, 0, len(hf.Model.Merges))
	for _, raw := range hf.Model.Merges {
		var s string
		if err := json.Unmarshal(raw, &s); err == nil {
			merges = append(merges, s)
			continue
		}
		var pair []string
		if err := json.Unmarshal(raw, &pair); err == nil && len(pair) == 2 {
			merges = append(merges, pair[0]+" "+pair[1])
		}
	}

	tok := NewTokenizer(vocab, merges, bosID, eosID)
	tok.IsByteBPE = true
	tok.UseQwenPreTokenizer = true

	// Register every added_token as a special token so exact matches (e.g. <|im_start|>, <think>) bypass BPE.
	rebuildTrie := false
	for _, at := range hf.AddedTokens {
		if at.Content == "" {
			continue
		}
		if _, exists := tok.SpecialTokens[at.Content]; !exists {
			tok.SpecialTokens[at.Content] = at.ID
			rebuildTrie = true
		}
		tok.TokenToID[at.Content] = at.ID
	}
	if rebuildTrie {
		root := &specialTrieNode{}
		for tokStr, id := range tok.SpecialTokens {
			if len(tokStr) == 0 {
				continue
			}
			cur := root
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
		tok.specialTrie = root
	}

	return tok, nil
}

func isLetterOrMark(r rune) bool {
	return unicode.IsLetter(r) || unicode.IsMark(r)
}

func isPunctSym(r rune) bool {
	return !unicode.IsSpace(r) && !unicode.IsLetter(r) && !unicode.IsMark(r) && !unicode.IsNumber(r)
}

func matchContraction(s string, i int) int {
	if s[i] != '\'' || i+1 >= len(s) {
		return 0
	}
	rem := len(s) - i
	if rem >= 3 {
		two := strings.ToLower(s[i+1 : i+3])
		if two == "re" || two == "ve" || two == "ll" {
			return 3
		}
	}
	c := s[i+1]
	if c >= 'A' && c <= 'Z' {
		c += 'a' - 'A'
	}
	if c == 's' || c == 't' || c == 'm' || c == 'd' {
		return 2
	}
	return 0
}

// qwenPreTokenize splits text using the exact Qwen2/Qwen3/Qwen4 ByteLevel BPE pre-tokenization pattern:
// (?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?[\p{L}\p{M}]+|\p{N}| ?[^\s\p{L}\p{M}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+
func qwenPreTokenize(s string) []string {
	if len(s) == 0 {
		return nil
	}
	out := make([]string, 0, len(s)/4+1)
	n := len(s)
	i := 0
	for i < n {
		// 1. Contractions: (?i:'s|'t|'re|'ve|'m|'ll|'d)
		if clen := matchContraction(s, i); clen > 0 {
			out = append(out, s[i:i+clen])
			i += clen
			continue
		}

		r0, sz0 := utf8.DecodeRuneInString(s[i:])

		// 2. [^\r\n\p{L}\p{N}]?[\p{L}\p{M}]+
		if isLetterOrMark(r0) {
			j := i + sz0
			for j < n {
				r, sz := utf8.DecodeRuneInString(s[j:])
				if !isLetterOrMark(r) {
					break
				}
				j += sz
			}
			out = append(out, s[i:j])
			i = j
			continue
		}
		if r0 != '\r' && r0 != '\n' && !unicode.IsNumber(r0) && i+sz0 < n {
			r1, sz1 := utf8.DecodeRuneInString(s[i+sz0:])
			if isLetterOrMark(r1) {
				j := i + sz0 + sz1
				for j < n {
					r, sz := utf8.DecodeRuneInString(s[j:])
					if !isLetterOrMark(r) {
						break
					}
					j += sz
				}
				out = append(out, s[i:j])
				i = j
				continue
			}
		}

		// 3. \p{N}
		if unicode.IsNumber(r0) {
			out = append(out, s[i:i+sz0])
			i += sz0
			continue
		}

		// 4.  ?[^\s\p{L}\p{M}\p{N}]+[\r\n]*
		punctStart := i
		if r0 == ' ' && i+1 < n {
			r1, _ := utf8.DecodeRuneInString(s[i+1:])
			if isPunctSym(r1) {
				punctStart = i + 1
			}
		}
		if punctStart > i || isPunctSym(r0) {
			j := punctStart
			for j < n {
				r, sz := utf8.DecodeRuneInString(s[j:])
				if !isPunctSym(r) {
					break
				}
				j += sz
			}
			if j > punctStart {
				for j < n && (s[j] == '\r' || s[j] == '\n') {
					j++
				}
				out = append(out, s[i:j])
				i = j
				continue
			}
		}

		// 5, 6, 7. Whitespace branches: \s*[\r\n]+ | \s+(?!\S) | \s+
		if unicode.IsSpace(r0) {
			j := i
			lastNL := -1
			lastSpaceStart := i
			for j < n {
				r, sz := utf8.DecodeRuneInString(s[j:])
				if !unicode.IsSpace(r) {
					break
				}
				if r == '\r' || r == '\n' {
					lastNL = j + sz
				}
				lastSpaceStart = j
				j += sz
			}
			if lastNL != -1 {
				// \s*[\r\n]+
				out = append(out, s[i:lastNL])
				i = lastNL
				continue
			}
			if j < n && lastSpaceStart > i {
				// \s+(?!\S): leave the last whitespace rune to attach to the next token
				out = append(out, s[i:lastSpaceStart])
				i = lastSpaceStart
				continue
			}
			// \s+
			out = append(out, s[i:j])
			i = j
			continue
		}

		// Fallback: single rune
		out = append(out, s[i:i+sz0])
		i += sz0
	}
	return out
}

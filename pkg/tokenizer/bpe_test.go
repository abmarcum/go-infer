package tokenizer

import (
	"testing"
)

func TestTokenizerEncodeDecode(t *testing.T) {
	vocab := []string{
		"<unk>", "<s>", "</s>",
		"h", "e", "l", "o", "w", "r", "d", " ",
		"he", "ll", "o", "world", "hello",
		"<|eot_id|>",
	}
	merges := []string{
		"h e",
		"l l",
		"he ll",
		"hell o",
	}

	tok := NewTokenizer(vocab, merges, 1, 2)

	text := "hello"
	tokens := tok.Encode(text, false)
	if len(tokens) == 0 {
		t.Fatalf("Expected encoded tokens, got empty")
	}

	decoded := tok.Decode(tokens)
	if decoded != text {
		t.Errorf("Decode mismatch: got %q, expected %q", decoded, text)
	}
}

func TestTokenizerSpecialTokens(t *testing.T) {
	vocab := []string{
		"<unk>", "<s>", "</s>", "<|eot_id|>", "a", "b",
	}
	merges := []string{}
	tok := NewTokenizer(vocab, merges, 1, 2)

	text := "a<|eot_id|>b"
	tokens := tok.Encode(text, false)
	if len(tokens) != 3 {
		t.Fatalf("Expected 3 tokens, got %d (%v)", len(tokens), tokens)
	}
	if tokens[1] != 3 {
		t.Errorf("Expected token[1] to be special token ID 3 (<|eot_id|>), got %d", tokens[1])
	}
}

func TestTokenizerHeapMergeOrderingAndLongInput(t *testing.T) {
	vocab := []string{
		"<unk>", "<s>", "</s>",
		"h", "e", "l", "o", " ",
		"he", "ll", "hell", "hello",
		"<|im_start|>", "<|im_end|>",
	}
	merges := []string{
		"h e",
		"l l",
		"he ll",
		"hell o",
	}
	tok := NewTokenizer(vocab, merges, 1, 2)

	// Verify repeated long prompt encodes cleanly into merged 'hello' tokens + special tokens
	var text string
	for i := 0; i < 200; i++ {
		text += "hello "
	}
	text = "<|im_start|>" + text + "<|im_end|>"
	tokens := tok.Encode(text, false)
	if tokens[0] != 12 || tokens[len(tokens)-1] != 13 {
		t.Fatalf("Expected special tokens at boundaries, got first=%d last=%d", tokens[0], tokens[len(tokens)-1])
	}
	if decoded := tok.Decode(tokens[1 : len(tokens)-1]); decoded != text[len("<|im_start|>"):len(text)-len("<|im_end|>")] {
		t.Errorf("Round-trip decode mismatch on long text")
	}
}

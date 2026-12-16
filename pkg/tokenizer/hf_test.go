package tokenizer

import (
	"reflect"
	"testing"
)

func TestQwenPreTokenize(t *testing.T) {
	tests := []struct {
		in   string
		want []string
	}{
		{
			in:   "Explain goroutines in Go.",
			want: []string{"Explain", " goroutines", " in", " Go", "."},
		},
		{
			in:   "I'm 2026!",
			want: []string{"I", "'m", " ", "2", "0", "2", "6", "!"},
		},
		{
			in:   "Hello   world\n\nFoo",
			want: []string{"Hello", "  ", " world", "\n\n", "Foo"},
		},
	}

	for _, tc := range tests {
		got := qwenPreTokenize(tc.in)
		if !reflect.DeepEqual(got, tc.want) {
			t.Errorf("qwenPreTokenize(%q) = %#v, want %#v", tc.in, got, tc.want)
		}
	}
}

func TestNewFromHFTokenizerJSON(t *testing.T) {
	raw := `{
		"added_tokens": [
			{"id": 10, "content": "<|im_start|>", "special": true},
			{"id": 11, "content": "<|im_end|>", "special": true},
			{"id": 12, "content": "<think>", "special": true}
		],
		"model": {
			"type": "BPE",
			"vocab": {
				"h": 0, "i": 1, "hi": 2, "Ġ": 3, "!": 4, "Ġhi": 5
			},
			"merges": [
				"h i",
				["Ġ", "hi"]
			]
		}
	}`
	tok, err := NewFromHFTokenizerJSON([]byte(raw), 10, 11)
	if err != nil {
		t.Fatalf("NewFromHFTokenizerJSON failed: %v", err)
	}
	if !tok.IsByteBPE || !tok.UseQwenPreTokenizer {
		t.Fatalf("expected ByteBPE and Qwen pre-tokenizer enabled")
	}
	ids := tok.Encode("<|im_start|>hi hi!<|im_end|>", false)
	want := []int{10, 2, 5, 4, 11}
	if !reflect.DeepEqual(ids, want) {
		t.Fatalf("Encode = %v, want %v", ids, want)
	}
	if dec := tok.Decode([]int{2, 5, 4}); dec != "hi hi!" {
		t.Fatalf("Decode = %q, want %q", dec, "hi hi!")
	}
}

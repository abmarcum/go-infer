package safetensors

import (
	"encoding/binary"
	"encoding/json"
	"os"
	"path/filepath"
	"testing"
)

func buildTestSafetensors(t *testing.T, tensors map[string]struct {
	dtype string
	shape []int64
	data  []byte
}) []byte {
	t.Helper()
	hdr := make(map[string]any, len(tensors))
	var payload []byte
	for name, spec := range tensors {
		start := len(payload)
		payload = append(payload, spec.data...)
		end := len(payload)
		hdr[name] = map[string]any{
			"dtype":        spec.dtype,
			"shape":        spec.shape,
			"data_offsets": [2]int{start, end},
		}
	}
	hdrBytes, err := json.Marshal(hdr)
	if err != nil {
		t.Fatal(err)
	}
	out := make([]byte, 8+len(hdrBytes)+len(payload))
	binary.LittleEndian.PutUint64(out[:8], uint64(len(hdrBytes)))
	copy(out[8:8+len(hdrBytes)], hdrBytes)
	copy(out[8+len(hdrBytes):], payload)
	return out
}

func TestOpenDirectoryAndFilter(t *testing.T) {
	dir := t.TempDir()
	if err := os.WriteFile(filepath.Join(dir, "config.json"), []byte(`{"model_type":"qwen4_moe"}`), 0o600); err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(filepath.Join(dir, "tokenizer.json"), []byte(`{"model":{"vocab":{"a":0}}}`), 0o600); err != nil {
		t.Fatal(err)
	}

	stBytes := buildTestSafetensors(t, map[string]struct {
		dtype string
		shape []int64
		data  []byte
	}{
		"model.language_model.embed_tokens.weight": {dtype: "BF16", shape: []int64{1, 2}, data: []byte{0x00, 0x3F, 0x80, 0x3F}},
		"model.visual.patch_embed.weight":          {dtype: "BF16", shape: []int64{1, 2}, data: []byte{0x00, 0x40, 0x00, 0x40}},
	})
	if err := os.WriteFile(filepath.Join(dir, "model.safetensors"), stBytes, 0o600); err != nil {
		t.Fatal(err)
	}

	if !IsSafetensorsSource(dir) {
		t.Fatalf("expected IsSafetensorsSource(%q) == true", dir)
	}

	store, err := Open(dir, func(name string) bool {
		return name != "model.visual.patch_embed.weight"
	})
	if err != nil {
		t.Fatalf("Open dir failed: %v", err)
	}
	defer store.Close()

	if ent := store.Get("model.language_model.embed_tokens.weight"); ent == nil {
		t.Fatalf("expected embed_tokens tensor")
	} else if ent.DType != "BF16" || len(ent.Data) != 4 || ent.Offset <= 8 {
		t.Fatalf("unexpected tensor entry: %+v", ent)
	}
	if store.Get("model.visual.patch_embed.weight") != nil {
		t.Fatalf("expected filtered visual tensor to be skipped")
	}
}

func TestOpenOllamaManifestAndDigestValidation(t *testing.T) {
	root := t.TempDir()
	blobsDir := filepath.Join(root, "blobs")
	mfDir := filepath.Join(root, "manifests", "registry.ollama.ai", "library", "qwen4")
	if err := os.MkdirAll(blobsDir, 0o700); err != nil {
		t.Fatal(err)
	}
	if err := os.MkdirAll(mfDir, 0o700); err != nil {
		t.Fatal(err)
	}

	cfgDigest := "sha256:1111111111111111"
	tokDigest := "sha256:2222222222222222"
	tenDigest := "sha256:3333333333333333"

	if err := os.WriteFile(filepath.Join(blobsDir, "sha256-1111111111111111"), []byte(`{"model_type":"qwen4_moe"}`), 0o600); err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(filepath.Join(blobsDir, "sha256-2222222222222222"), []byte(`{"model":{"vocab":{"x":0}}}`), 0o600); err != nil {
		t.Fatal(err)
	}
	stBytes := buildTestSafetensors(t, map[string]struct {
		dtype string
		shape []int64
		data  []byte
	}{
		"lm_head.weight": {dtype: "U32", shape: []int64{1, 1}, data: []byte{1, 2, 3, 4}},
	})
	if err := os.WriteFile(filepath.Join(blobsDir, "sha256-3333333333333333"), stBytes, 0o600); err != nil {
		t.Fatal(err)
	}

	mfPath := filepath.Join(mfDir, "latest")
	mfJSON := `{
		"schemaVersion": 2,
		"format": "safetensors",
		"runner": "mlx",
		"layers": [
			{"mediaType":"application/vnd.ollama.image.json","name":"config.json","digest":"` + cfgDigest + `","size":26},
			{"mediaType":"application/vnd.ollama.image.json","name":"tokenizer-compat/tokenizer.json","digest":"` + tokDigest + `","size":28},
			{"mediaType":"application/vnd.ollama.image.tensor","name":"lm_head.weight","digest":"` + tenDigest + `","size":128}
		]
	}`
	if err := os.WriteFile(mfPath, []byte(mfJSON), 0o600); err != nil {
		t.Fatal(err)
	}

	if !IsSafetensorsSource(mfPath) {
		t.Fatalf("expected IsSafetensorsSource on Ollama manifest")
	}
	store, err := Open(mfPath, nil)
	if err != nil {
		t.Fatalf("Open manifest failed: %v", err)
	}
	defer store.Close()
	if ent := store.Get("lm_head.weight"); ent == nil || len(ent.Data) != 4 {
		t.Fatalf("expected lm_head.weight from manifest, got %+v", ent)
	}

	// Verify invalid digest traversal is rejected
	badMf := filepath.Join(mfDir, "bad")
	badJSON := `{"format":"safetensors","layers":[{"mediaType":"application/vnd.ollama.image.json","name":"config.json","digest":"sha256:../../etc/passwd"}]}`
	if err := os.WriteFile(badMf, []byte(badJSON), 0o600); err != nil {
		t.Fatal(err)
	}
	if _, err := Open(badMf, nil); err == nil {
		t.Fatalf("expected traversal digest to be rejected")
	}
}

package downloader

import (
	"encoding/json"
	"os"
	"path/filepath"
	"testing"
)

func TestResolveModelPathDirectFile(t *testing.T) {
	tmpDir := t.TempDir()
	filePath := filepath.Join(tmpDir, "test.gguf")
	if err := os.WriteFile(filePath, []byte("GGUF"), 0644); err != nil {
		t.Fatalf("failed to write dummy file: %v", err)
	}

	resolved, err := ResolveModelPath(filePath)
	if err != nil {
		t.Fatalf("ResolveModelPath failed on direct file: %v", err)
	}
	if resolved != filePath {
		t.Errorf("got %q, want %q", resolved, filePath)
	}
}

func TestResolveModelPathOllamaManifest(t *testing.T) {
	tmpDir := t.TempDir()
	homeDir := filepath.Join(tmpDir, "home")
	t.Setenv("HOME", homeDir)
	t.Setenv("USERPROFILE", homeDir)

	modelsDir := filepath.Join(homeDir, ".ollama", "models")
	manifestDir := filepath.Join(modelsDir, "manifests", "registry.ollama.ai", "library", "qwen3.6")
	blobsDir := filepath.Join(modelsDir, "blobs")
	if err := os.MkdirAll(manifestDir, 0755); err != nil {
		t.Fatal(err)
	}
	if err := os.MkdirAll(blobsDir, 0755); err != nil {
		t.Fatal(err)
	}

	blobPath := filepath.Join(blobsDir, "sha256-1234567890abcdef")
	if err := os.WriteFile(blobPath, []byte("GGUF_DATA"), 0644); err != nil {
		t.Fatal(err)
	}

	mf := ollamaManifest{
		Layers: []ollamaLayer{
			{
				MediaType: "application/vnd.ollama.image.model",
				Digest:    "sha256:1234567890abcdef",
				Size:      1000,
			},
		},
	}
	mfBytes, _ := json.Marshal(mf)
	if err := os.WriteFile(filepath.Join(manifestDir, "27b"), mfBytes, 0644); err != nil {
		t.Fatal(err)
	}

	resolved, err := ResolveModelPath("qwen3.6:27b")
	if err != nil {
		t.Fatalf("ResolveModelPath failed to resolve tag: %v", err)
	}
	if resolved != blobPath {
		t.Errorf("got %q, want %q", resolved, blobPath)
	}
}

func TestResolveModelPathOllamaSafetensorsManifest(t *testing.T) {
	tmpDir := t.TempDir()
	homeDir := filepath.Join(tmpDir, "home")
	t.Setenv("HOME", homeDir)
	t.Setenv("USERPROFILE", homeDir)

	modelsDir := filepath.Join(homeDir, ".ollama", "models")
	manifestDir := filepath.Join(modelsDir, "manifests", "registry.ollama.ai", "library", "qwen4")
	if err := os.MkdirAll(manifestDir, 0755); err != nil {
		t.Fatal(err)
	}
	mfPath := filepath.Join(manifestDir, "latest")
	mf := ollamaManifest{
		Format: "safetensors",
		Runner: "mlx",
		Layers: []ollamaLayer{
			{
				MediaType: "application/vnd.ollama.image.tensor",
				Digest:    "sha256:abcdef0123456789",
				Size:      2048,
				Name:      "lm_head.weight",
			},
		},
	}
	mfBytes, _ := json.Marshal(mf)
	if err := os.WriteFile(mfPath, mfBytes, 0644); err != nil {
		t.Fatal(err)
	}

	resolved, err := ResolveModelPath("qwen4:latest")
	if err != nil {
		t.Fatalf("ResolveModelPath failed on safetensors manifest: %v", err)
	}
	if resolved != mfPath {
		t.Errorf("got %q, want manifest path %q", resolved, mfPath)
	}
}

func TestResolveModelPathRejectsTraversal(t *testing.T) {
	if _, err := ResolveModelPath("../../etc/passwd:latest"); err == nil {
		t.Errorf("Expected error for path traversal in Ollama model tag")
	}
}

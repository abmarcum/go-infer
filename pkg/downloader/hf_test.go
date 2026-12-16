package downloader

import (
	"crypto/sha256"
	"encoding/hex"
	"fmt"
	"net/http"
	"net/http/httptest"
	"os"
	"path/filepath"
	"strconv"
	"strings"
	"sync/atomic"
	"testing"
)

func TestResolveHFRepoAndFile(t *testing.T) {
	// 1. Direct repo and file specified
	repo, file, err := resolveHFRepoAndFile("TheBloke/Llama-2-7B-Chat-GGUF/llama-2-7b-chat.Q4_K_M.gguf")
	if err != nil {
		t.Fatalf("Failed to parse repo/file: %v", err)
	}
	if repo != "TheBloke/Llama-2-7B-Chat-GGUF" {
		t.Errorf("Expected repo 'TheBloke/Llama-2-7B-Chat-GGUF', got %s", repo)
	}
	if file != "llama-2-7b-chat.Q4_K_M.gguf" {
		t.Errorf("Expected file 'llama-2-7b-chat.Q4_K_M.gguf', got %s", file)
	}

	// 2. Full URL format
	repo, file, err = resolveHFRepoAndFile("https://huggingface.co/unsloth/Llama-3.2-1B-Instruct-GGUF/llama-3.2-1b-instruct.Q4_K_M.gguf")
	if err != nil {
		t.Fatalf("Failed to parse full URL: %v", err)
	}
	if repo != "unsloth/Llama-3.2-1B-Instruct-GGUF" {
		t.Errorf("Expected repo 'unsloth/Llama-3.2-1B-Instruct-GGUF', got %s", repo)
	}
	if file != "llama-3.2-1b-instruct.Q4_K_M.gguf" {
		t.Errorf("Expected file 'llama-3.2-1b-instruct.Q4_K_M.gguf', got %s", file)
	}

	// 3. Reject path traversal or query injection in repo identifier
	if _, _, err := resolveHFRepoAndFile("../evil/model.gguf"); err == nil {
		t.Errorf("Expected error for path traversal in HF repo")
	}
	if _, _, err := resolveHFRepoAndFile("owner/repo?foo=bar/model.gguf"); err == nil {
		t.Errorf("Expected error for query injection in HF repo")
	}
}

func TestDownloadFileWithResumeAndSHA256(t *testing.T) {
	fullContent := []byte(strings.Repeat("GGUF-MODEL-BYTES-0123456789abcdef", 256))
	sum := sha256.Sum256(fullContent)
	wantHash := hex.EncodeToString(sum[:])

	var sawRange bool
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		w.Header().Set("X-Linked-Etag", fmt.Sprintf("%q", wantHash))
		rng := r.Header.Get("Range")
		if strings.HasPrefix(rng, "bytes=") {
			sawRange = true
			var start int
			_, _ = fmt.Sscanf(rng, "bytes=%d-", &start)
			if start >= len(fullContent) {
				w.WriteHeader(http.StatusRequestedRangeNotSatisfiable)
				return
			}
			w.Header().Set("Content-Range", fmt.Sprintf("bytes %d-%d/%d", start, len(fullContent)-1, len(fullContent)))
			w.WriteHeader(http.StatusPartialContent)
			_, _ = w.Write(fullContent[start:])
			return
		}
		w.WriteHeader(http.StatusOK)
		_, _ = w.Write(fullContent)
	}))
	defer srv.Close()

	// 1. Pre-create a partial .part file and verify 206 resume + SHA-256 verification
	tmpDir := t.TempDir()
	destPath := filepath.Join(tmpDir, "model.gguf")
	partPath := destPath + ".part"
	splitAt := len(fullContent) / 3
	if err := os.WriteFile(partPath, fullContent[:splitAt], 0644); err != nil {
		t.Fatalf("write partial file: %v", err)
	}

	if err := downloadFileWithResume(srv.URL+"/model.gguf", destPath, srv.Client(), nil); err != nil {
		t.Fatalf("downloadFileWithResume failed: %v", err)
	}
	if !sawRange {
		t.Errorf("expected HTTP Range header when resuming .part file")
	}
	got, err := os.ReadFile(destPath)
	if err != nil {
		t.Fatalf("read finalized file: %v", err)
	}
	if string(got) != string(fullContent) {
		t.Errorf("resumed file content mismatch (got %d bytes, want %d)", len(got), len(fullContent))
	}

	// 2. Corrupted .part file must fail SHA-256 check and delete stale .part
	badDest := filepath.Join(tmpDir, "bad.gguf")
	badPart := badDest + ".part"
	corruptedPrefix := make([]byte, splitAt)
	copy(corruptedPrefix, fullContent[:splitAt])
	corruptedPrefix[0] ^= 0xff
	if err := os.WriteFile(badPart, corruptedPrefix, 0644); err != nil {
		t.Fatalf("write corrupted part: %v", err)
	}
	if err := downloadFileWithResume(srv.URL+"/model.gguf", badDest, srv.Client(), nil); err == nil {
		t.Fatalf("expected SHA-256 mismatch error on corrupted resumed file")
	}
	if _, err := os.Stat(badPart); !os.IsNotExist(err) {
		t.Errorf("expected corrupted .part file to be removed after SHA-256 mismatch")
	}
}

func TestDownloadFileParallelRangeAndSHA256(t *testing.T) {
	fullContent := make([]byte, 256*1024+137) // non-aligned size across 4 chunks
	for i := range fullContent {
		fullContent[i] = byte((i*31 + 7) & 0xff)
	}
	sum := sha256.Sum256(fullContent)
	wantHash := hex.EncodeToString(sum[:])

	var rangeReqs atomic.Int32
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		w.Header().Set("Accept-Ranges", "bytes")
		w.Header().Set("X-Linked-Etag", fmt.Sprintf("%q", wantHash))
		if r.Method == http.MethodHead {
			w.Header().Set("Content-Length", strconv.Itoa(len(fullContent)))
			w.WriteHeader(http.StatusOK)
			return
		}
		rng := r.Header.Get("Range")
		if strings.HasPrefix(rng, "bytes=") {
			rangeReqs.Add(1)
			var start, end int
			_, _ = fmt.Sscanf(rng, "bytes=%d-%d", &start, &end)
			if end >= len(fullContent) {
				end = len(fullContent) - 1
			}
			slice := fullContent[start : end+1]
			w.Header().Set("Content-Range", fmt.Sprintf("bytes %d-%d/%d", start, end, len(fullContent)))
			w.Header().Set("Content-Length", strconv.Itoa(len(slice)))
			w.WriteHeader(http.StatusPartialContent)
			_, _ = w.Write(slice)
			return
		}
		w.WriteHeader(http.StatusOK)
		_, _ = w.Write(fullContent)
	}))
	defer srv.Close()

	size, sha, ok := probeParallelRangeSupport(srv.URL+"/model.gguf", srv.Client())
	if !ok || size != int64(len(fullContent)) || sha != wantHash {
		t.Fatalf("probeParallelRangeSupport = (%d, %q, %v), want (%d, %q, true)", size, sha, ok, len(fullContent), wantHash)
	}

	destPath := filepath.Join(t.TempDir(), "parallel.gguf")
	if err := downloadFileParallel(srv.URL+"/model.gguf", destPath, size, sha, 4, srv.Client(), nil); err != nil {
		t.Fatalf("downloadFileParallel failed: %v", err)
	}
	if rangeReqs.Load() != 4 {
		t.Errorf("expected 4 parallel Range requests, got %d", rangeReqs.Load())
	}
	got, err := os.ReadFile(destPath)
	if err != nil {
		t.Fatalf("read parallel file: %v", err)
	}
	if string(got) != string(fullContent) {
		t.Errorf("parallel downloaded file mismatch (got %d bytes, want %d)", len(got), len(fullContent))
	}
}

package downloader

import (
	"bufio"
	"crypto/sha256"
	"crypto/tls"
	"encoding/hex"
	"encoding/json"
	"fmt"
	"io"
	"net"
	"net/http"
	"net/url"
	"os"
	"path/filepath"
	"regexp"
	"strconv"
	"strings"
	"sync"
	"sync/atomic"
	"time"
)

const (
	maxMetadataBytes           = 4 * 1024 * 1024 // 4 MiB cap on HF API metadata JSON
	maxDownloadTries           = 3
	DefaultDownloadConcurrency = 4
)

var (
	hfSegmentRe = regexp.MustCompile(`^[A-Za-z0-9._-]+$`)
	sha256HexRe = regexp.MustCompile(`^[0-9a-fA-F]{64}$`)

	// Minimum file size to engage multi-connection parallel Range downloads (16 MiB).
	parallelMinSize int64 = 16 * 1024 * 1024

	sharedDownloadTransport = &http.Transport{
		DialContext: (&net.Dialer{
			Timeout:   30 * time.Second,
			KeepAlive: 30 * time.Second,
		}).DialContext,
		ForceAttemptHTTP2:     true,
		MaxIdleConns:          16,
		MaxIdleConnsPerHost:   8,
		IdleConnTimeout:       90 * time.Second,
		TLSHandshakeTimeout:   15 * time.Second,
		ResponseHeaderTimeout: 30 * time.Second,
		TLSClientConfig: &tls.Config{
			MinVersion: tls.VersionTLS12,
		},
	}

	sharedDownloadClient = &http.Client{
		Timeout:   0, // Multi-GB model downloads rely on transport-level dial/header timeouts
		Transport: sharedDownloadTransport,
	}

	sharedMetadataClient = &http.Client{
		Timeout:   15 * time.Second,
		Transport: sharedDownloadTransport,
	}
)

// HFModelInfo contains Hugging Face Model API metadata.
type HFModelInfo struct {
	Siblings []struct {
		RFilename string `json:"rfilename"`
	} `json:"siblings"`
}

// ProgressFunc reports download metrics.
type ProgressFunc func(downloaded, total int64, percent float64, speedMBps float64)

func hfAuthToken() string {
	if tok := strings.TrimSpace(os.Getenv("HF_TOKEN")); tok != "" {
		return tok
	}
	return strings.TrimSpace(os.Getenv("HUGGING_FACE_HUB_TOKEN"))
}

func isHuggingFaceHost(rawURL string) bool {
	u, err := url.Parse(rawURL)
	if err != nil {
		return false
	}
	host := strings.ToLower(u.Hostname())
	return host == "huggingface.co" || strings.HasSuffix(host, ".huggingface.co")
}

func attachHFHeaders(req *http.Request) {
	req.Header.Set("User-Agent", "go-infer/1.0")
	if tok := hfAuthToken(); tok != "" && isHuggingFaceHost(req.URL.String()) {
		req.Header.Set("Authorization", "Bearer "+tok)
	}
}

func isRetryableStatus(code int) bool {
	switch code {
	case http.StatusTooManyRequests, http.StatusInternalServerError,
		http.StatusBadGateway, http.StatusServiceUnavailable, http.StatusGatewayTimeout:
		return true
	default:
		return false
	}
}

// parseContentRangeTotal extracts total size from "bytes start-end/total".
func parseContentRangeTotal(hdr string) int64 {
	slash := strings.LastIndexByte(hdr, '/')
	if slash < 0 || slash+1 >= len(hdr) {
		return -1
	}
	totalStr := strings.TrimSpace(hdr[slash+1:])
	if totalStr == "*" {
		return -1
	}
	n, err := strconv.ParseInt(totalStr, 10, 64)
	if err != nil || n < 0 {
		return -1
	}
	return n
}

func extractExpectedSHA256(hdr http.Header) string {
	for _, raw := range []string{hdr.Get("X-Linked-Etag"), hdr.Get("Etag")} {
		cleaned := strings.Trim(strings.TrimPrefix(strings.TrimSpace(raw), "W/"), "\"")
		if sha256HexRe.MatchString(cleaned) {
			return strings.ToLower(cleaned)
		}
	}
	return ""
}

func verifyFileSHA256(path, expected string) error {
	f, err := os.Open(path)
	if err != nil {
		return fmt.Errorf("open file for sha256 verification: %w", err)
	}
	defer f.Close()

	h := sha256.New()
	if _, err := io.CopyBuffer(h, f, make([]byte, 1024*1024)); err != nil {
		return fmt.Errorf("hash downloaded file: %w", err)
	}
	actual := hex.EncodeToString(h.Sum(nil))
	if actual != expected {
		return fmt.Errorf("integrity check failed: sha256 mismatch (got %s, want %s)", actual, expected)
	}
	return nil
}

// DownloadHuggingFaceGGUF downloads a GGUF model directly from Hugging Face Hub,
// supporting HTTP Range resume for interrupted downloads and optional HF_TOKEN auth.
func DownloadHuggingFaceGGUF(target string, destDir string, onProgress ProgressFunc) (string, error) {
	if destDir == "" {
		destDir = "models"
	}
	if err := os.MkdirAll(destDir, 0755); err != nil {
		return "", fmt.Errorf("create dest dir: %w", err)
	}

	repo, filename, err := resolveHFRepoAndFile(target)
	if err != nil {
		return "", err
	}

	// Security: Sanitize filename to prevent directory traversal
	filename = filepath.Base(filename)
	if filename == "." || filename == "/" || filename == "" || strings.Contains(filename, "..") {
		return "", fmt.Errorf("invalid filename resolved: %s", filename)
	}

	downloadURL := fmt.Sprintf("https://huggingface.co/%s/resolve/main/%s?download=true", repo, url.PathEscape(filename))
	destPath := filepath.Join(destDir, filename)
	if !isPathWithin(destDir, destPath) {
		return "", fmt.Errorf("resolved destination path escapes target directory")
	}

	// Check if already completely downloaded
	if fi, err := os.Stat(destPath); err == nil && fi.Size() > 1024*1024 {
		return destPath, nil
	}

	concurrency := downloadConcurrency()
	if concurrency > 1 {
		// Only engage parallel chunking on a fresh download (existing .part resumes sequentially).
		if _, err := os.Stat(destPath + ".part"); os.IsNotExist(err) {
			if size, sha, ok := probeParallelRangeSupport(downloadURL, sharedDownloadClient); ok && size >= parallelMinSize {
				if err := downloadFileParallel(downloadURL, destPath, size, sha, concurrency, sharedDownloadClient, onProgress); err == nil {
					return destPath, nil
				}
				// Clean up partial file before falling back to single-stream download.
				_ = os.Remove(destPath + ".part")
			}
		}
	}

	if err := downloadFileWithResume(downloadURL, destPath, sharedDownloadClient, onProgress); err != nil {
		return "", err
	}
	return destPath, nil
}

func downloadConcurrency() int {
	if raw := strings.TrimSpace(os.Getenv("GO_INFER_DOWNLOAD_CONCURRENCY")); raw != "" {
		if n, err := strconv.Atoi(raw); err == nil {
			if n < 1 {
				return 1
			}
			if n > 16 {
				return 16
			}
			return n
		}
	}
	return DefaultDownloadConcurrency
}

func probeParallelRangeSupport(downloadURL string, client *http.Client) (totalSize int64, expectedSHA256 string, supported bool) {
	if client == nil {
		client = sharedDownloadClient
	}
	req, err := http.NewRequest(http.MethodHead, downloadURL, nil)
	if err != nil {
		return 0, "", false
	}
	attachHFHeaders(req)

	resp, err := client.Do(req)
	if err != nil {
		return 0, "", false
	}
	_, _ = io.Copy(io.Discard, io.LimitReader(resp.Body, 4096))
	_ = resp.Body.Close()

	if resp.StatusCode != http.StatusOK || resp.ContentLength <= 0 {
		return 0, "", false
	}
	if !strings.EqualFold(strings.TrimSpace(resp.Header.Get("Accept-Ranges")), "bytes") {
		return 0, "", false
	}
	return resp.ContentLength, extractExpectedSHA256(resp.Header), true
}

func downloadFileParallel(downloadURL, destPath string, totalSize int64, expectedSHA256 string, concurrency int, client *http.Client, onProgress ProgressFunc) error {
	if client == nil {
		client = sharedDownloadClient
	}
	if concurrency < 2 {
		concurrency = 2
	}
	if int64(concurrency) > totalSize {
		concurrency = int(totalSize)
	}

	partPath := destPath + ".part"
	out, err := os.OpenFile(partPath, os.O_CREATE|os.O_RDWR|os.O_TRUNC, 0644)
	if err != nil {
		return fmt.Errorf("create parallel part file: %w", err)
	}
	if err := out.Truncate(totalSize); err != nil {
		_ = out.Close()
		_ = os.Remove(partPath)
		return fmt.Errorf("pre-allocate part file: %w", err)
	}

	chunkSize := (totalSize + int64(concurrency) - 1) / int64(concurrency)
	var downloaded atomic.Int64
	var firstErr error
	var errMu sync.Mutex
	var progressMu sync.Mutex
	startTime := time.Now()
	lastReport := time.Now()

	recordErr := func(e error) {
		errMu.Lock()
		if firstErr == nil {
			firstErr = e
		}
		errMu.Unlock()
	}

	var wg sync.WaitGroup
	for i := 0; i < concurrency; i++ {
		start := int64(i) * chunkSize
		if start >= totalSize {
			break
		}
		end := start + chunkSize - 1
		if end >= totalSize {
			end = totalSize - 1
		}

		wg.Add(1)
		go func(rangeStart, rangeEnd int64) {
			defer wg.Done()
			expectedLen := rangeEnd - rangeStart + 1
			buf := make([]byte, 512*1024)

			var chunkErr error
			for attempt := 0; attempt < maxDownloadTries; attempt++ {
				if attempt > 0 {
					time.Sleep(time.Duration(1<<(attempt-1)) * time.Second)
				}
				errMu.Lock()
				aborted := firstErr != nil
				errMu.Unlock()
				if aborted {
					return
				}

				req, err := http.NewRequest(http.MethodGet, downloadURL, nil)
				if err != nil {
					recordErr(err)
					return
				}
				attachHFHeaders(req)
				req.Header.Set("Range", fmt.Sprintf("bytes=%d-%d", rangeStart, rangeEnd))

				resp, err := client.Do(req)
				if err != nil {
					chunkErr = fmt.Errorf("range %d-%d connect: %w", rangeStart, rangeEnd, err)
					continue
				}
				if resp.StatusCode != http.StatusPartialContent {
					_, _ = io.Copy(io.Discard, io.LimitReader(resp.Body, 4096))
					code := resp.StatusCode
					status := resp.Status
					_ = resp.Body.Close()
					chunkErr = fmt.Errorf("range %d-%d expected 206, got HTTP %s", rangeStart, rangeEnd, status)
					if isRetryableStatus(code) {
						continue
					}
					recordErr(chunkErr)
					return
				}

				var written int64
				writePos := rangeStart
				var readErr error
				for {
					nr, er := resp.Body.Read(buf)
					if nr > 0 {
						if written+int64(nr) > expectedLen {
							nr = int(expectedLen - written)
						}
						if nr > 0 {
							nw, ew := out.WriteAt(buf[:nr], writePos)
							if ew != nil {
								readErr = fmt.Errorf("write chunk at %d: %w", writePos, ew)
								break
							}
							if nw != nr {
								readErr = io.ErrShortWrite
								break
							}
							writePos += int64(nw)
							written += int64(nw)
							cur := downloaded.Add(int64(nw))
							if onProgress != nil {
								progressMu.Lock()
								if time.Since(lastReport) > 200*time.Millisecond {
									elapsed := time.Since(startTime).Seconds()
									speed := 0.0
									if elapsed > 0 {
										speed = (float64(cur) / (1024 * 1024)) / elapsed
									}
									percent := (float64(cur) / float64(totalSize)) * 100.0
									onProgress(cur, totalSize, percent, speed)
									lastReport = time.Now()
								}
								progressMu.Unlock()
							}
						}
					}
					if er != nil {
						if er != io.EOF {
							readErr = fmt.Errorf("range %d-%d read: %w", rangeStart, rangeEnd, er)
						}
						break
					}
				}
				_ = resp.Body.Close()

				if readErr == nil && written == expectedLen {
					return
				}
				// Roll back progress counter for retried chunk bytes
				if written > 0 {
					downloaded.Add(-written)
				}
				if readErr != nil {
					chunkErr = readErr
				} else {
					chunkErr = fmt.Errorf("range %d-%d short read: got %d of %d bytes", rangeStart, rangeEnd, written, expectedLen)
				}
			}
			recordErr(chunkErr)
		}(start, end)
	}

	wg.Wait()
	closeErr := out.Close()
	if firstErr != nil {
		_ = os.Remove(partPath)
		return firstErr
	}
	if closeErr != nil {
		_ = os.Remove(partPath)
		return fmt.Errorf("close parallel part file: %w", closeErr)
	}

	if expectedSHA256 != "" {
		if err := verifyFileSHA256(partPath, expectedSHA256); err != nil {
			_ = os.Remove(partPath)
			return err
		}
	}

	if err := os.Rename(partPath, destPath); err != nil {
		return fmt.Errorf("finalize parallel download: %w", err)
	}
	return nil
}

func downloadFileWithResume(downloadURL, destPath string, client *http.Client, onProgress ProgressFunc) error {
	if client == nil {
		client = sharedDownloadClient
	}
	partPath := destPath + ".part"

	var lastErr error
	for attempt := 0; attempt < maxDownloadTries; attempt++ {
		if attempt > 0 {
			time.Sleep(time.Duration(1<<(attempt-1)) * time.Second)
		}

		var resumeOffset int64
		if fi, err := os.Stat(partPath); err == nil && fi.Size() > 0 {
			resumeOffset = fi.Size()
		}

		req, err := http.NewRequest(http.MethodGet, downloadURL, nil)
		if err != nil {
			return fmt.Errorf("create request: %w", err)
		}
		attachHFHeaders(req)
		if resumeOffset > 0 {
			req.Header.Set("Range", fmt.Sprintf("bytes=%d-", resumeOffset))
		}

		resp, err := client.Do(req)
		if err != nil {
			lastErr = fmt.Errorf("connect to download host: %w", err)
			continue
		}

		if resp.StatusCode == http.StatusRequestedRangeNotSatisfiable && resumeOffset > 0 {
			_, _ = io.Copy(io.Discard, io.LimitReader(resp.Body, 4096))
			_ = resp.Body.Close()
			_ = os.Remove(partPath)
			lastErr = fmt.Errorf("stale partial file range rejected (HTTP 416)")
			continue
		}

		if resp.StatusCode != http.StatusOK && resp.StatusCode != http.StatusPartialContent {
			_, _ = io.Copy(io.Discard, io.LimitReader(resp.Body, 4096))
			status := resp.Status
			code := resp.StatusCode
			_ = resp.Body.Close()
			lastErr = fmt.Errorf("hugging face returned HTTP %s for URL: %s", status, downloadURL)
			if isRetryableStatus(code) {
				continue
			}
			return lastErr
		}

		resumed := resp.StatusCode == http.StatusPartialContent && resumeOffset > 0
		if !resumed {
			resumeOffset = 0
		}

		expectedSHA256 := extractExpectedSHA256(resp.Header)

		totalSize := resp.ContentLength
		if resumed {
			if crTotal := parseContentRangeTotal(resp.Header.Get("Content-Range")); crTotal > 0 {
				totalSize = crTotal
			} else if resp.ContentLength > 0 {
				totalSize = resumeOffset + resp.ContentLength
			}
		}

		openFlags := os.O_CREATE | os.O_WRONLY | os.O_TRUNC
		if resumed {
			openFlags = os.O_CREATE | os.O_WRONLY | os.O_APPEND
		}
		out, err := os.OpenFile(partPath, openFlags, 0644)
		if err != nil {
			_ = resp.Body.Close()
			return fmt.Errorf("open part file: %w", err)
		}

		bw := bufio.NewWriterSize(out, 1024*1024)
		hasher := sha256.New()
		buf := make([]byte, 1024*1024) // 1MB read buffer
		downloaded := resumeOffset
		var sessionBytes int64
		startTime := time.Now()
		lastReport := time.Now()

		var readErr error
		for {
			nr, er := resp.Body.Read(buf)
			if nr > 0 {
				nw, ew := bw.Write(buf[:nr])
				if ew != nil {
					readErr = fmt.Errorf("write file: %w", ew)
					break
				}
				if nr != nw {
					readErr = io.ErrShortWrite
					break
				}
				if !resumed {
					_, _ = hasher.Write(buf[:nr])
				}
				downloaded += int64(nw)
				sessionBytes += int64(nw)

				if onProgress != nil && time.Since(lastReport) > 200*time.Millisecond {
					elapsed := time.Since(startTime).Seconds()
					speed := 0.0
					if elapsed > 0 {
						speed = (float64(sessionBytes) / (1024 * 1024)) / elapsed
					}
					percent := 0.0
					if totalSize > 0 {
						percent = (float64(downloaded) / float64(totalSize)) * 100.0
					}
					onProgress(downloaded, totalSize, percent, speed)
					lastReport = time.Now()
				}
			}
			if er != nil {
				if er != io.EOF {
					readErr = fmt.Errorf("stream read error: %w", er)
				}
				break
			}
		}

		flushErr := bw.Flush()
		closeErr := out.Close()
		_ = resp.Body.Close()

		if readErr != nil {
			lastErr = readErr
			// Keep .part file intact so the next attempt can resume via HTTP Range.
			continue
		}
		if flushErr != nil {
			return fmt.Errorf("flush part file: %w", flushErr)
		}
		if closeErr != nil {
			return fmt.Errorf("close part file: %w", closeErr)
		}

		if expectedSHA256 != "" {
			if resumed {
				if err := verifyFileSHA256(partPath, expectedSHA256); err != nil {
					_ = os.Remove(partPath)
					return err
				}
			} else {
				actualSHA256 := hex.EncodeToString(hasher.Sum(nil))
				if actualSHA256 != expectedSHA256 {
					_ = os.Remove(partPath)
					return fmt.Errorf("integrity check failed: sha256 mismatch (got %s, want %s)", actualSHA256, expectedSHA256)
				}
			}
		}

		if err := os.Rename(partPath, destPath); err != nil {
			return fmt.Errorf("finalize downloaded file: %w", err)
		}
		return nil
	}

	return lastErr
}

// resolveHFRepoAndFile parses user string (repo or repo/file) and discovers suitable GGUF file.
func resolveHFRepoAndFile(target string) (repo string, filename string, err error) {
	target = strings.TrimPrefix(target, "https://huggingface.co/")
	target = strings.Trim(target, "/")

	parts := strings.Split(target, "/")
	if len(parts) < 2 {
		return "", "", fmt.Errorf("invalid Hugging Face repository format (expected 'owner/repo' or 'owner/repo/model.gguf')")
	}
	if !hfSegmentRe.MatchString(parts[0]) || !hfSegmentRe.MatchString(parts[1]) || strings.Contains(parts[0], "..") || strings.Contains(parts[1], "..") {
		return "", "", fmt.Errorf("invalid Hugging Face repository identifier: %q", target)
	}

	repo = parts[0] + "/" + parts[1]
	if len(parts) >= 3 && strings.HasSuffix(parts[len(parts)-1], ".gguf") {
		filename = parts[len(parts)-1]
		return repo, filename, nil
	}

	// Query Hugging Face Model API to find GGUF files in repo
	apiURL := fmt.Sprintf("https://huggingface.co/api/models/%s", repo)
	req, err := http.NewRequest(http.MethodGet, apiURL, nil)
	if err != nil {
		return "", "", fmt.Errorf("build metadata request (%s): %w", repo, err)
	}
	attachHFHeaders(req)

	resp, err := sharedMetadataClient.Do(req)
	if err != nil {
		return "", "", fmt.Errorf("query repo metadata (%s): %w", repo, err)
	}
	defer func() {
		_, _ = io.Copy(io.Discard, io.LimitReader(resp.Body, 4096))
		_ = resp.Body.Close()
	}()

	if resp.StatusCode != http.StatusOK {
		return "", "", fmt.Errorf("hugging face repo not found (%s)", repo)
	}

	var info HFModelInfo
	if err := json.NewDecoder(io.LimitReader(resp.Body, maxMetadataBytes)).Decode(&info); err != nil {
		return "", "", fmt.Errorf("decode model info: %w", err)
	}

	var ggufFiles []string
	for _, s := range info.Siblings {
		if strings.HasSuffix(strings.ToLower(s.RFilename), ".gguf") {
			ggufFiles = append(ggufFiles, s.RFilename)
		}
	}

	if len(ggufFiles) == 0 {
		return "", "", fmt.Errorf("no .gguf files found in repository %s", repo)
	}

	// Prefer Q4_K_M or Q4_0 or Q8_0 or first available
	for _, pref := range []string{"q4_k_m", "q4_k", "q4_0", "q8_0"} {
		for _, f := range ggufFiles {
			if strings.Contains(strings.ToLower(f), pref) {
				return repo, f, nil
			}
		}
	}

	return repo, ggufFiles[0], nil
}

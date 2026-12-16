package downloader

import (
	"encoding/json"
	"fmt"
	"os"
	"path/filepath"
	"regexp"
	"strings"
)

var (
	ollamaNameRe   = regexp.MustCompile(`^[A-Za-z0-9._-]+(/[A-Za-z0-9._-]+)*$`)
	ollamaTagRe    = regexp.MustCompile(`^[A-Za-z0-9._-]+$`)
	ollamaDigestRe = regexp.MustCompile(`^sha256:[0-9a-fA-F]{8,64}$`)
)

func isPathWithin(base, target string) bool {
	absBase, err1 := filepath.Abs(base)
	absTarget, err2 := filepath.Abs(target)
	if err1 != nil || err2 != nil {
		return false
	}
	rel, err := filepath.Rel(absBase, absTarget)
	if err != nil {
		return false
	}
	return rel != ".." && !strings.HasPrefix(rel, ".."+string(filepath.Separator))
}

type ollamaLayer struct {
	MediaType string `json:"mediaType"`
	Digest    string `json:"digest"`
	Size      int64  `json:"size"`
	Name      string `json:"name,omitempty"`
}

type ollamaManifest struct {
	Format string        `json:"format"`
	Runner string        `json:"runner"`
	Layers []ollamaLayer `json:"layers"`
}

// ResolveModelPath returns the file path if it exists, or resolves an Ollama model tag (e.g. "qwen3.6:27b")
// into its underlying GGUF blob path (or safetensors manifest path) in ~/.ollama/models/.
func ResolveModelPath(modelPathOrTag string) (string, error) {
	// 1. Direct file or safetensors directory path check
	if info, err := os.Stat(modelPathOrTag); err == nil {
		if !info.IsDir() {
			return modelPathOrTag, nil
		}
		if _, err := os.Stat(filepath.Join(modelPathOrTag, "config.json")); err == nil {
			return modelPathOrTag, nil
		}
	}

	// 2. Check candidate Ollama model roots
	var candidateRoots []string
	if envModels := os.Getenv("OLLAMA_MODELS"); envModels != "" {
		candidateRoots = append(candidateRoots, envModels)
	}
	if home, err := os.UserHomeDir(); err == nil && home != "" {
		candidateRoots = append(candidateRoots, filepath.Join(home, ".ollama", "models"))
	}
	candidateRoots = append(candidateRoots, "/usr/share/ollama/.ollama/models")

	modelTag := modelPathOrTag
	var name, tag string
	if strings.Contains(modelTag, ":") {
		parts := strings.SplitN(modelTag, ":", 2)
		name = parts[0]
		tag = parts[1]
	} else {
		name = modelTag
		tag = "latest"
	}

	if strings.Contains(name, "..") || !ollamaNameRe.MatchString(name) || strings.Contains(tag, "..") || !ollamaTagRe.MatchString(tag) {
		return modelPathOrTag, fmt.Errorf("invalid Ollama model tag format: %q", modelPathOrTag)
	}

	for _, root := range candidateRoots {
		if _, err := os.Stat(root); err != nil {
			continue
		}

		// Look for manifest under standard registry path
		manifestPaths := []string{
			filepath.Join(root, "manifests", "registry.ollama.ai", "library", name, tag),
			filepath.Join(root, "manifests", "registry.ollama.ai", name, tag),
			filepath.Join(root, "manifests", name, tag),
		}

		for _, mp := range manifestPaths {
			if !isPathWithin(filepath.Join(root, "manifests"), mp) {
				continue
			}
			data, err := os.ReadFile(mp)
			if err != nil {
				continue
			}

			var mf ollamaManifest
			if err := json.Unmarshal(data, &mf); err != nil {
				continue
			}

			// Find model weight layer (GGUF) or detect sharded safetensors manifest
			var modelDigest string
			var maxSize int64
			hasTensorLayers := false
			hasGGUFModel := false
			for _, l := range mf.Layers {
				if l.MediaType == "application/vnd.ollama.image.model" {
					modelDigest = l.Digest
					hasGGUFModel = true
					break
				}
				if l.MediaType == "application/vnd.ollama.image.tensor" {
					hasTensorLayers = true
				}
				if l.Size > maxSize {
					maxSize = l.Size
					modelDigest = l.Digest
				}
			}

			// Sharded safetensors (e.g. Ollama MLX runner models like qwen4:latest) are loaded via the manifest itself.
			if !hasGGUFModel && (mf.Format == "safetensors" || hasTensorLayers) {
				return mp, nil
			}

			if modelDigest != "" && ollamaDigestRe.MatchString(modelDigest) {
				blobFileName := filepath.Base(strings.Replace(modelDigest, ":", "-", 1))
				blobPath := filepath.Join(root, "blobs", blobFileName)
				if !isPathWithin(filepath.Join(root, "blobs"), blobPath) {
					continue
				}
				if bInfo, err := os.Stat(blobPath); err == nil && !bInfo.IsDir() {
					return blobPath, nil
				}
			}
		}
	}

	return modelPathOrTag, fmt.Errorf("model file not found: '%s' (neither as direct path nor as installed Ollama model)", modelPathOrTag)
}

package safetensors

import (
	"encoding/binary"
	"encoding/json"
	"fmt"
	"os"
	"path/filepath"
	"regexp"
	"sort"
	"strings"
)

const maxHeaderSize = 100 * 1024 * 1024 // 100 MB safety cap

var digestRe = regexp.MustCompile(`^sha256:[0-9a-fA-F]{8,64}$`)

// TensorEntry describes a single tensor mapped from a safetensors file or Ollama shard.
type TensorEntry struct {
	Name     string
	DType    string
	Shape    []int64
	Data     []byte
	BlobData []byte // full mmap'd backing blob (page-aligned start on Unix)
	Offset   int64  // byte offset of Data[0] within BlobData
}

// Store holds memory-mapped tensors and metadata JSON files loaded from an Ollama
// sharded safetensors manifest or a HuggingFace/MLX safetensors directory.
type Store struct {
	ConfigJSON          []byte
	TokenizerJSON       []byte
	TokenizerConfigJSON []byte
	Tensors             map[string]*TensorEntry
	mappings            [][]byte
}

type ollamaManifest struct {
	Format string `json:"format"`
	Runner string `json:"runner"`
	Layers []struct {
		MediaType string `json:"mediaType"`
		Digest    string `json:"digest"`
		Size      int64  `json:"size"`
		Name      string `json:"name,omitempty"`
	} `json:"layers"`
}

type rawTensorHeader struct {
	DType       string   `json:"dtype"`
	Shape       []int64  `json:"shape"`
	DataOffsets [2]int64 `json:"data_offsets"`
}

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

// IsSafetensorsSource reports whether path points to a safetensors directory or an
// Ollama safetensors manifest JSON file.
func IsSafetensorsSource(path string) bool {
	info, err := os.Stat(path)
	if err != nil {
		return false
	}
	if info.IsDir() {
		_, err := os.Stat(filepath.Join(path, "config.json"))
		return err == nil
	}
	// Quick prefix sniff: GGUF files start with "GGUF", Ollama manifests start with '{'.
	f, err := os.Open(path)
	if err != nil {
		return false
	}
	defer f.Close()
	var prefix [4]byte
	n, _ := f.Read(prefix[:])
	if n < 1 || prefix[0] != '{' {
		return false
	}
	// Limit manifest read to 16 MB
	if info.Size() > 16*1024*1024 {
		return false
	}
	raw, err := os.ReadFile(path)
	if err != nil {
		return false
	}
	var mf ollamaManifest
	if err := json.Unmarshal(raw, &mf); err != nil {
		return false
	}
	if mf.Format == "safetensors" {
		return true
	}
	for _, l := range mf.Layers {
		if l.MediaType == "application/vnd.ollama.image.tensor" {
			return true
		}
	}
	return false
}

// Open loads a sharded Ollama safetensors manifest or a directory containing config.json
// and *.safetensors files. If filter is non-nil, tensors/blobs for which filter(name)
// returns false are skipped without mapping.
func Open(path string, filter func(name string) bool) (*Store, error) {
	info, err := os.Stat(path)
	if err != nil {
		return nil, err
	}
	store := &Store{
		Tensors: make(map[string]*TensorEntry, 1024),
	}
	if info.IsDir() {
		if err := store.loadDirectory(path, filter); err != nil {
			_ = store.Close()
			return nil, err
		}
		return store, nil
	}
	if err := store.loadOllamaManifest(path, filter); err != nil {
		_ = store.Close()
		return nil, err
	}
	return store, nil
}

// Close unmaps all memory-mapped tensor blobs.
func (s *Store) Close() error {
	var firstErr error
	for _, m := range s.mappings {
		if err := munmapData(m); err != nil && firstErr == nil {
			firstErr = err
		}
	}
	s.mappings = nil
	s.Tensors = nil
	return firstErr
}

// Get returns the TensorEntry for name, or nil if absent.
func (s *Store) Get(name string) *TensorEntry {
	return s.Tensors[name]
}

func (s *Store) loadDirectory(dir string, filter func(name string) bool) error {
	cfg, err := os.ReadFile(filepath.Join(dir, "config.json"))
	if err != nil {
		return fmt.Errorf("read config.json: %w", err)
	}
	s.ConfigJSON = cfg

	for _, cand := range []string{
		filepath.Join(dir, "tokenizer.json"),
		filepath.Join(dir, "tokenizer-compat", "tokenizer.json"),
	} {
		if b, err := os.ReadFile(cand); err == nil {
			s.TokenizerJSON = b
			break
		}
	}
	if b, err := os.ReadFile(filepath.Join(dir, "tokenizer_config.json")); err == nil {
		s.TokenizerConfigJSON = b
	}

	entries, err := os.ReadDir(dir)
	if err != nil {
		return err
	}
	var files []string
	for _, e := range entries {
		if !e.IsDir() && strings.HasSuffix(e.Name(), ".safetensors") {
			files = append(files, filepath.Join(dir, e.Name()))
		}
	}
	sort.Strings(files)
	if len(files) == 0 {
		return fmt.Errorf("no .safetensors files found in %s", dir)
	}
	for _, fp := range files {
		if err := s.mapSafetensorsBlob(fp, filter); err != nil {
			return err
		}
	}
	return nil
}

func findOllamaBlobsDir(manifestPath string) (string, error) {
	abs, err := filepath.Abs(manifestPath)
	if err != nil {
		return "", err
	}
	cur := filepath.Dir(abs)
	for i := 0; i < 8; i++ {
		if filepath.Base(cur) == "manifests" {
			blobs := filepath.Join(filepath.Dir(cur), "blobs")
			if st, err := os.Stat(blobs); err == nil && st.IsDir() {
				return blobs, nil
			}
		}
		parent := filepath.Dir(cur)
		if parent == cur {
			break
		}
		cur = parent
	}
	if envModels := os.Getenv("OLLAMA_MODELS"); envModels != "" {
		blobs := filepath.Join(envModels, "blobs")
		if st, err := os.Stat(blobs); err == nil && st.IsDir() {
			return blobs, nil
		}
	}
	if home, err := os.UserHomeDir(); err == nil && home != "" {
		blobs := filepath.Join(home, ".ollama", "models", "blobs")
		if st, err := os.Stat(blobs); err == nil && st.IsDir() {
			return blobs, nil
		}
	}
	return "", fmt.Errorf("could not locate Ollama blobs directory for manifest %s", manifestPath)
}

func (s *Store) loadOllamaManifest(manifestPath string, filter func(name string) bool) error {
	raw, err := os.ReadFile(manifestPath)
	if err != nil {
		return fmt.Errorf("read manifest: %w", err)
	}
	var mf ollamaManifest
	if err := json.Unmarshal(raw, &mf); err != nil {
		return fmt.Errorf("parse manifest JSON: %w", err)
	}

	blobsDir, err := findOllamaBlobsDir(manifestPath)
	if err != nil {
		return err
	}

	resolveBlob := func(digest string) (string, error) {
		if !digestRe.MatchString(digest) {
			return "", fmt.Errorf("invalid blob digest: %q", digest)
		}
		fileName := filepath.Base(strings.Replace(digest, ":", "-", 1))
		p := filepath.Join(blobsDir, fileName)
		if !isPathWithin(blobsDir, p) {
			return "", fmt.Errorf("blob path escapes blobs directory: %q", digest)
		}
		return p, nil
	}

	for _, layer := range mf.Layers {
		switch layer.MediaType {
		case "application/vnd.ollama.image.json":
			bp, err := resolveBlob(layer.Digest)
			if err != nil {
				return err
			}
			switch layer.Name {
			case "config.json":
				b, err := os.ReadFile(bp)
				if err != nil {
					return fmt.Errorf("read config.json blob: %w", err)
				}
				s.ConfigJSON = b
			case "tokenizer.json", "tokenizer-compat/tokenizer.json":
				if len(s.TokenizerJSON) == 0 || layer.Name == "tokenizer.json" {
					b, err := os.ReadFile(bp)
					if err != nil {
						return fmt.Errorf("read tokenizer blob: %w", err)
					}
					s.TokenizerJSON = b
				}
			case "tokenizer_config.json":
				if b, err := os.ReadFile(bp); err == nil {
					s.TokenizerConfigJSON = b
				}
			}

		case "application/vnd.ollama.image.tensor":
			if filter != nil && layer.Name != "" && !filter(layer.Name) {
				continue
			}
			bp, err := resolveBlob(layer.Digest)
			if err != nil {
				return err
			}
			if err := s.mapSafetensorsBlob(bp, filter); err != nil {
				return fmt.Errorf("map tensor blob %s (%s): %w", layer.Name, layer.Digest, err)
			}
		}
	}

	if len(s.ConfigJSON) == 0 {
		return fmt.Errorf("manifest %s does not contain config.json", manifestPath)
	}
	return nil
}

func (s *Store) mapSafetensorsBlob(path string, filter func(name string) bool) error {
	data, mapped, err := mmapFile(path)
	if err != nil {
		return err
	}
	if len(data) < 8 {
		if mapped {
			_ = munmapData(data)
		}
		return fmt.Errorf("truncated safetensors file %s (%d bytes)", path, len(data))
	}

	hdrLen := binary.LittleEndian.Uint64(data[:8])
	if hdrLen == 0 || hdrLen > maxHeaderSize || uint64(len(data)) < 8+hdrLen {
		if mapped {
			_ = munmapData(data)
		}
		return fmt.Errorf("invalid safetensors header length %d in %s", hdrLen, path)
	}

	var rawMap map[string]json.RawMessage
	if err := json.Unmarshal(data[8:8+hdrLen], &rawMap); err != nil {
		if mapped {
			_ = munmapData(data)
		}
		return fmt.Errorf("parse safetensors header JSON in %s: %w", path, err)
	}

	baseOffset := int64(8 + hdrLen)
	fileLen := int64(len(data))
	keptAny := false

	for name, rawVal := range rawMap {
		if name == "__metadata__" {
			continue
		}
		if filter != nil && !filter(name) {
			continue
		}
		var th rawTensorHeader
		if err := json.Unmarshal(rawVal, &th); err != nil {
			if mapped {
				_ = munmapData(data)
			}
			return fmt.Errorf("parse tensor header %q: %w", name, err)
		}
		start := baseOffset + th.DataOffsets[0]
		end := baseOffset + th.DataOffsets[1]
		if th.DataOffsets[0] < 0 || th.DataOffsets[1] < th.DataOffsets[0] || end > fileLen {
			if mapped {
				_ = munmapData(data)
			}
			return fmt.Errorf("tensor %q data_offsets [%d, %d] out of bounds (file size %d)", name, th.DataOffsets[0], th.DataOffsets[1], fileLen)
		}
		s.Tensors[name] = &TensorEntry{
			Name:     name,
			DType:    th.DType,
			Shape:    th.Shape,
			Data:     data[start:end],
			BlobData: data,
			Offset:   start,
		}
		keptAny = true
	}

	if keptAny {
		if mapped {
			s.mappings = append(s.mappings, data)
		}
	} else if mapped {
		_ = munmapData(data)
	}
	return nil
}

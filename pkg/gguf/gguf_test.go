package gguf

import (
	"bytes"
	"encoding/binary"
	"os"
	"path/filepath"
	"testing"
)

func TestGGUFCorruptedHeader(t *testing.T) {
	tmpDir := t.TempDir()

	// 1. Truncated File
	truncPath := filepath.Join(tmpDir, "trunc.gguf")
	_ = os.WriteFile(truncPath, []byte{0x47, 0x47, 0x55, 0x46}, 0644)
	_, err := OpenFile(truncPath)
	if err == nil {
		t.Errorf("Expected error opening truncated GGUF file")
	}

	// 2. Invalid Magic Bytes
	badMagicPath := filepath.Join(tmpDir, "badmagic.gguf")
	var buf bytes.Buffer
	binary.Write(&buf, binary.LittleEndian, uint32(0x12345678)) // bad magic
	binary.Write(&buf, binary.LittleEndian, uint32(Version3))
	binary.Write(&buf, binary.LittleEndian, uint64(0))
	binary.Write(&buf, binary.LittleEndian, uint64(0))
	_ = os.WriteFile(badMagicPath, buf.Bytes(), 0644)

	_, err = OpenFile(badMagicPath)
	if err == nil {
		t.Errorf("Expected error opening GGUF file with bad magic bytes")
	}
}

func TestGGUFMetadataHelpers(t *testing.T) {
	meta := map[string]interface{}{
		"uint_val":   uint64(42),
		"float_val":  float64(3.1415),
		"string_val": "test_string",
	}

	if GetMetadataUint(meta, "uint_val", 0) != 42 {
		t.Errorf("Expected 42 from GetMetadataUint")
	}
	if GetMetadataUint(meta, "missing_val", 99) != 99 {
		t.Errorf("Expected fallback 99 from GetMetadataUint")
	}

	if GetMetadataFloat(meta, "float_val", 0.0) != 3.1415 {
		t.Errorf("Expected 3.1415 from GetMetadataFloat")
	}
	if GetMetadataFloat(meta, "missing_val", 1.0) != 1.0 {
		t.Errorf("Expected fallback 1.0 from GetMetadataFloat")
	}

	if GetMetadataString(meta, "string_val", "") != "test_string" {
		t.Errorf("Expected 'test_string' from GetMetadataString")
	}
}

func TestGGUFMaliciousHeaderLimits(t *testing.T) {
	// 1. Huge kvCount claiming 1e12 entries in a 24-byte buffer
	var buf bytes.Buffer
	binary.Write(&buf, binary.LittleEndian, uint32(Magic))
	binary.Write(&buf, binary.LittleEndian, uint32(Version3))
	binary.Write(&buf, binary.LittleEndian, uint64(0))
	binary.Write(&buf, binary.LittleEndian, uint64(1<<40))
	if _, err := parseHeader(bytes.NewReader(buf.Bytes())); err == nil {
		t.Errorf("Expected error for huge kvCount")
	}

	// 2. Deeply nested TypeArray exceeding maxGGUFArrayDepth
	var deep bytes.Buffer
	binary.Write(&deep, binary.LittleEndian, uint32(Magic))
	binary.Write(&deep, binary.LittleEndian, uint32(Version3))
	binary.Write(&deep, binary.LittleEndian, uint64(0))
	binary.Write(&deep, binary.LittleEndian, uint64(1))
	binary.Write(&deep, binary.LittleEndian, uint64(1))
	deep.WriteString("a")
	binary.Write(&deep, binary.LittleEndian, uint32(TypeArray))
	for i := 0; i < maxGGUFArrayDepth+5; i++ {
		binary.Write(&deep, binary.LittleEndian, uint32(TypeArray))
		binary.Write(&deep, binary.LittleEndian, uint64(1))
	}
	if _, err := parseHeader(bytes.NewReader(deep.Bytes())); err == nil {
		t.Errorf("Expected error for deeply nested GGUF array")
	}

	// 3. Tensor dimension overflow
	ti := TensorInfo{
		Name:       "overflow",
		Dimensions: []uint64{1 << 35, 1 << 35},
		Type:       GGMLTypeF32,
	}
	if _, err := ti.NumElementsChecked(); err == nil {
		t.Errorf("Expected integer overflow error for oversized tensor dimensions")
	}
}

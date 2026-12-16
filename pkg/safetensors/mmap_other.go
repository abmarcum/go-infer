//go:build !unix && !darwin && !linux

package safetensors

import (
	"fmt"
	"os"
)

func mmapFile(path string) ([]byte, bool, error) {
	data, err := os.ReadFile(path)
	if err != nil {
		return nil, false, err
	}
	if len(data) == 0 {
		return nil, false, fmt.Errorf("empty safetensors file: %s", path)
	}
	return data, false, nil
}

func munmapData(_ []byte) error {
	return nil
}

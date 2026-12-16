//go:build unix || darwin || linux

package safetensors

import (
	"fmt"
	"os"
	"syscall"
)

// mmapFile memory-maps the entire file read-only and immediately closes the file descriptor.
// On POSIX systems the mapping remains valid after close() until munmap(), allowing
// thousands of sharded safetensors blobs to be mapped without exhausting RLIMIT_NOFILE.
func mmapFile(path string) ([]byte, bool, error) {
	f, err := os.Open(path)
	if err != nil {
		return nil, false, err
	}
	defer f.Close()

	info, err := f.Stat()
	if err != nil {
		return nil, false, err
	}
	size := info.Size()
	if size == 0 {
		return nil, false, fmt.Errorf("empty safetensors file: %s", path)
	}

	data, err := syscall.Mmap(int(f.Fd()), 0, int(size), syscall.PROT_READ, syscall.MAP_SHARED)
	if err != nil {
		return nil, false, fmt.Errorf("mmap %s (%d bytes): %w", path, size, err)
	}
	return data, true, nil
}

func munmapData(data []byte) error {
	if len(data) == 0 {
		return nil
	}
	return syscall.Munmap(data)
}

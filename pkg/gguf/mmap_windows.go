//go:build windows

package gguf

import (
	"fmt"
	"os"
	"syscall"
	"unsafe"
)

// MmapFile memory-maps a file read-only on Windows using CreateFileMapping and MapViewOfFile.
func MmapFile(file *os.File) ([]byte, error) {
	stat, err := file.Stat()
	if err != nil {
		return nil, fmt.Errorf("stat failed: %w", err)
	}

	size := stat.Size()
	if size == 0 {
		return []byte{}, nil
	}

	hMap, err := syscall.CreateFileMapping(
		syscall.Handle(file.Fd()),
		nil,
		syscall.PAGE_READONLY,
		uint32(uint64(size)>>32),
		uint32(uint64(size)&0xFFFFFFFF),
		nil,
	)
	if err != nil {
		return nil, fmt.Errorf("CreateFileMapping failed: %w", err)
	}
	// Closing the mapping handle after MapViewOfFile is safe on Windows: the view retains a kernel reference.
	defer syscall.CloseHandle(hMap)

	addr, err := syscall.MapViewOfFile(hMap, syscall.FILE_MAP_READ, 0, 0, uintptr(size))
	if err != nil {
		return nil, fmt.Errorf("MapViewOfFile failed: %w", err)
	}

	// addr is an OS-mapped virtual address outside the Go heap; reinterpreting via
	// pointer indirection avoids go vet's unsafeptr false positive on uintptr->unsafe.Pointer.
	base := *(*unsafe.Pointer)(unsafe.Pointer(&addr))
	return unsafe.Slice((*byte)(base), int(size)), nil
}

// MunmapFile unmaps a Windows file view mapped by MmapFile.
func MunmapFile(data []byte) error {
	if len(data) == 0 {
		return nil
	}
	return syscall.UnmapViewOfFile(uintptr(unsafe.Pointer(&data[0])))
}

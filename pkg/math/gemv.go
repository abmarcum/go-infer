package math

import (
	"go-inference/pkg/quant"
	"runtime"
	"sync"
)

type gemvTask struct {
	start int
	end   int
	fn    func(start, end int)
}

// GEMVEngine manages parallel Matrix-Vector multiplication across a persistent CPU worker pool.
type GEMVEngine struct {
	NumThreads int
	mu         sync.Mutex
	workers    []chan gemvTask
	wg         sync.WaitGroup
	closed     bool
}

// NewGEMVEngine creates a GEMVEngine with a persistent pool of worker goroutines.
// If numThreads <= 0, runtime.NumCPU() is used.
func NewGEMVEngine(numThreads int) *GEMVEngine {
	if numThreads <= 0 {
		numThreads = runtime.NumCPU()
	}
	e := &GEMVEngine{
		NumThreads: numThreads,
	}
	if numThreads > 1 {
		e.workers = make([]chan gemvTask, numThreads-1)
		for i := range e.workers {
			ch := make(chan gemvTask, 1)
			e.workers[i] = ch
			go func(tasks <-chan gemvTask) {
				for t := range tasks {
					t.fn(t.start, t.end)
					e.wg.Done()
				}
			}(ch)
		}
	}
	return e
}

// Close shuts down the persistent worker pool goroutines.
func (e *GEMVEngine) Close() {
	if e == nil {
		return
	}
	e.mu.Lock()
	defer e.mu.Unlock()
	if e.closed {
		return
	}
	e.closed = true
	for _, ch := range e.workers {
		close(ch)
	}
	e.workers = nil
}

// ParallelFor executes fn over contiguous sub-ranges of [0, n) using the persistent worker pool.
func (e *GEMVEngine) ParallelFor(n int, fn func(start, end int)) {
	if n <= 0 {
		return
	}
	if e == nil || e.NumThreads <= 1 || n == 1 {
		fn(0, n)
		return
	}

	e.mu.Lock()
	defer e.mu.Unlock()

	numWorkers := len(e.workers) + 1
	if numWorkers <= 1 || e.closed {
		fn(0, n)
		return
	}
	if n < numWorkers {
		numWorkers = n
	}

	chunkSize := (n + numWorkers - 1) / numWorkers

	dispatched := 0
	for c := 1; c < numWorkers; c++ {
		start := c * chunkSize
		if start >= n {
			break
		}
		end := start + chunkSize
		if end > n {
			end = n
		}
		e.wg.Add(1)
		e.workers[c-1] <- gemvTask{start: start, end: end, fn: fn}
		dispatched++
	}

	// Execute chunk 0 on the calling goroutine to avoid an extra wakeup
	firstEnd := chunkSize
	if firstEnd > n {
		firstEnd = n
	}
	fn(0, firstEnd)

	if dispatched > 0 {
		e.wg.Wait()
	}
}

// MatMulF32 computes y = W * x where W is rows x cols in float32.
func (e *GEMVEngine) MatMulF32(y, x, w []float32, rows, cols int) {
	e.ParallelFor(rows, func(start, end int) {
		for r := start; r < end; r++ {
			rowW := w[r*cols : (r+1)*cols]
			y[r] = quant.DotVecF32(x, rowW)
		}
	})
}

// MatMulQ4_0 computes y = W * x where W is quantized in Q4_0 format.
func (e *GEMVEngine) MatMulQ4_0(y, x []float32, rawQ4 []byte, rows, cols int) {
	bytesPerRow := (cols / 32) * 18
	e.ParallelFor(rows, func(start, end int) {
		for r := start; r < end; r++ {
			rowBytes := rawQ4[r*bytesPerRow : (r+1)*bytesPerRow]
			y[r] = quant.DotVecQ4_0(x, rowBytes, cols)
		}
	})
}

// MatMulQ8_0 computes y = W * x where W is quantized in Q8_0 format.
func (e *GEMVEngine) MatMulQ8_0(y, x []float32, rawQ8 []byte, rows, cols int) {
	bytesPerRow := (cols / 32) * 34
	e.ParallelFor(rows, func(start, end int) {
		for r := start; r < end; r++ {
			rowBytes := rawQ8[r*bytesPerRow : (r+1)*bytesPerRow]
			y[r] = quant.DotVecQ8_0(x, rowBytes, cols)
		}
	})
}

// MatMulQ4_K computes y = W * x where W is quantized in Q4_K format.
func (e *GEMVEngine) MatMulQ4_K(y, x []float32, rawQ4K []byte, rows, cols int) {
	bytesPerRow := (cols / 256) * 144
	e.ParallelFor(rows, func(start, end int) {
		for r := start; r < end; r++ {
			rowBytes := rawQ4K[r*bytesPerRow : (r+1)*bytesPerRow]
			y[r] = quant.DotVecQ4_K(x, rowBytes, cols)
		}
	})
}

// MatMulQ6_K computes y = W * x where W is quantized in Q6_K format.
func (e *GEMVEngine) MatMulQ6_K(y, x []float32, rawQ6K []byte, rows, cols int) {
	bytesPerRow := (cols / 256) * 210
	e.ParallelFor(rows, func(start, end int) {
		for r := start; r < end; r++ {
			rowBytes := rawQ6K[r*bytesPerRow : (r+1)*bytesPerRow]
			y[r] = quant.DotVecQ6_K(x, rowBytes, cols)
		}
	})
}

// MatMulF16 computes y = W * x where W is FP16.
func (e *GEMVEngine) MatMulF16(y, x []float32, rawF16 []byte, rows, cols int) {
	bytesPerRow := cols * 2
	e.ParallelFor(rows, func(start, end int) {
		for r := start; r < end; r++ {
			rowBytes := rawF16[r*bytesPerRow : (r+1)*bytesPerRow]
			y[r] = quant.DotVecF16(x, rowBytes, cols)
		}
	})
}

// MatMulBF16 computes y = W * x where W is BF16.
func (e *GEMVEngine) MatMulBF16(y, x []float32, rawBF16 []byte, rows, cols int) {
	bytesPerRow := cols * 2
	e.ParallelFor(rows, func(start, end int) {
		for r := start; r < end; r++ {
			rowBytes := rawBF16[r*bytesPerRow : (r+1)*bytesPerRow]
			y[r] = quant.DotVecBF16(x, rowBytes, cols)
		}
	})
}

// MatMulQ2_K computes y = W * x where W is Q2_K format.
func (e *GEMVEngine) MatMulQ2_K(y, x []float32, rawQ2K []byte, rows, cols int) {
	bytesPerRow := (cols / 256) * 84
	e.ParallelFor(rows, func(start, end int) {
		for r := start; r < end; r++ {
			rowBytes := rawQ2K[r*bytesPerRow : (r+1)*bytesPerRow]
			y[r] = quant.DotVecQ2_K(x, rowBytes, cols)
		}
	})
}

// MatMulQ3_K computes y = W * x where W is Q3_K format.
func (e *GEMVEngine) MatMulQ3_K(y, x []float32, rawQ3K []byte, rows, cols int) {
	bytesPerRow := (cols / 256) * 110
	e.ParallelFor(rows, func(start, end int) {
		for r := start; r < end; r++ {
			rowBytes := rawQ3K[r*bytesPerRow : (r+1)*bytesPerRow]
			y[r] = quant.DotVecQ3_K(x, rowBytes, cols)
		}
	})
}

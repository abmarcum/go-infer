package engine

import (
	"encoding/binary"
	"fmt"
	"go-inference/pkg/safetensors"
	stdmath "math"
	"runtime"
	"sync"
	"unsafe"
)

type q4Kind uint8

const (
	q4BF16 q4Kind = iota
	q4F32
	q4F16
	q4MXFP8 // group_size=32, FP8 E4M3FN elements packed in U32/bytes, E8M0 U8 scales
	q4NVFP4 // group_size=16, FP4 E2M1 nibbles packed in U32/bytes, FP8 E4M3FN U8 scales, F32 global_scale
)

var (
	fp4E2M1LUT = [16]float32{
		+0.0, +0.5, +1.0, +1.5, +2.0, +3.0, +4.0, +6.0,
		-0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0,
	}
	fp8E4M3LUT [256]float32
	e8m0LUT    [256]float32
)

func init() {
	// IEEE/OCP FP8 E4M3FN (bias=7, no inf, 0x7F/0xFF=NaN -> 0 for safe accumulation)
	for i := 0; i < 256; i++ {
		sign := float32(1.0)
		if i&0x80 != 0 {
			sign = -1.0
		}
		exp := (i >> 3) & 0xF
		man := i & 0x7
		if exp == 15 && man == 7 {
			fp8E4M3LUT[i] = 0
		} else if exp == 0 {
			fp8E4M3LUT[i] = sign * float32(stdmath.Ldexp(float64(man)/8.0, -6))
		} else {
			fp8E4M3LUT[i] = sign * float32(stdmath.Ldexp(1.0+float64(man)/8.0, exp-7))
		}
	}

	// OCP MX E8M0 unsigned exponent-only scale (bias=127)
	for i := 0; i < 256; i++ {
		if i == 0 {
			e8m0LUT[i] = float32(stdmath.Ldexp(1.0, -127))
		} else if i == 255 {
			e8m0LUT[i] = 0
		} else {
			e8m0LUT[i] = stdmath.Float32frombits(uint32(i) << 23)
		}
	}
}

func bf16ToF32(u uint16) float32 {
	return stdmath.Float32frombits(uint32(u) << 16)
}

func f16ToF32(h uint16) float32 {
	sign := uint32(h>>15) & 1
	exp := uint32(h>>10) & 0x1F
	man := uint32(h) & 0x3FF
	switch exp {
	case 0:
		if man == 0 {
			return stdmath.Float32frombits(sign << 31)
		}
		val := float32(stdmath.Ldexp(float64(man), -24))
		if sign != 0 {
			return -val
		}
		return val
	case 31:
		return 0
	default:
		bits := (sign << 31) | ((exp + 112) << 23) | (man << 13)
		return stdmath.Float32frombits(bits)
	}
}

// q4Pool is a reusable worker pool for parallel row-wise MatVec without goroutine churn.
type q4Pool struct {
	workers int
	tasks   chan func()
	wg      sync.WaitGroup
}

func newQ4Pool(workers int) *q4Pool {
	if workers <= 0 {
		workers = runtime.NumCPU()
	}
	if workers < 1 {
		workers = 1
	}
	p := &q4Pool{
		workers: workers,
		tasks:   make(chan func(), workers*4),
	}
	if workers > 1 {
		for i := 0; i < workers; i++ {
			go func() {
				for fn := range p.tasks {
					fn()
				}
			}()
		}
	}
	return p
}

func (p *q4Pool) Close() {
	if p != nil && p.workers > 1 && p.tasks != nil {
		close(p.tasks)
		p.tasks = nil
	}
}

func (p *q4Pool) parallelFor(n int, fn func(start, end int)) {
	if p == nil || p.workers <= 1 || n < 64 {
		fn(0, n)
		return
	}
	chunks := p.workers
	if chunks > n {
		chunks = n
	}
	chunkSize := (n + chunks - 1) / chunks
	var wg sync.WaitGroup
	wg.Add(chunks)
	for c := 0; c < chunks; c++ {
		s := c * chunkSize
		e := s + chunkSize
		if e > n {
			e = n
		}
		if s >= e {
			wg.Done()
			continue
		}
		p.tasks <- func() {
			defer wg.Done()
			fn(s, e)
		}
	}
	wg.Wait()
}

// q4Linear represents a 2D weight matrix [Rows, Cols] in BF16, F16, F32, MXFP8, or NVFP4.
type q4Linear struct {
	Kind        q4Kind
	Rows        int
	Cols        int
	Data        []byte
	Scales      []byte
	GlobalScale float32

	// Backing mmap blob metadata for zero-copy Metal buffer binding
	WBlob        []byte
	WOffset      int64
	ScaleBlob    []byte
	ScaleOffset  int64

	// Optional persistent Metal GPU buffers (nil when running CPU-only)
	GPUW      unsafe.Pointer
	GPUScales unsafe.Pointer
}

// q4ExpertLinear represents a 3D stacked MoE weight tensor [NumExperts, Rows, Cols].
type q4ExpertLinear struct {
	Kind         q4Kind
	NumExperts   int
	Rows         int
	Cols         int
	RowBytes     int
	ScaleBytes   int
	Data         []byte
	Scales       []byte
	GlobalScales []float32

	// Backing mmap blob metadata for zero-copy Metal buffer binding
	WBlob       []byte
	WOffset     int64
	ScaleBlob   []byte
	ScaleOffset int64
	GSBlob      []byte
	GSOffset    int64

	// Optional persistent Metal GPU buffers for the entire stacked tensor
	GPUW      unsafe.Pointer
	GPUScales unsafe.Pointer
}

func (e *q4ExpertLinear) Expert(idx int) q4Linear {
	wStride := e.Rows * e.RowBytes
	sStride := e.Rows * e.ScaleBytes
	var sc []byte
	if len(e.Scales) > 0 {
		sc = e.Scales[idx*sStride : (idx+1)*sStride]
	}
	gs := float32(1.0)
	if idx < len(e.GlobalScales) {
		gs = e.GlobalScales[idx]
	}
	return q4Linear{
		Kind:        e.Kind,
		Rows:        e.Rows,
		Cols:        e.Cols,
		Data:        e.Data[idx*wStride : (idx+1)*wStride],
		Scales:      sc,
		GlobalScale: gs,
	}
}

func loadQ4Linear(store *safetensors.Store, baseName string) (q4Linear, error) {
	wEnt := store.Get(baseName)
	if wEnt == nil {
		return q4Linear{}, fmt.Errorf("missing tensor %q", baseName)
	}
	if len(wEnt.Shape) != 2 {
		return q4Linear{}, fmt.Errorf("tensor %q expected 2D shape, got %v", baseName, wEnt.Shape)
	}
	rows := int(wEnt.Shape[0])
	rawCols := int(wEnt.Shape[1])

	scEnt := store.Get(baseName + ".scale")
	gsEnt := store.Get(baseName + ".global_scale")

	if wEnt.DType == "U32" && scEnt != nil {
		if gsEnt != nil {
			// NVFP4: 8x 4-bit nibbles per U32, group_size=16
			cols := rawCols * 8
			gs := float32(1.0)
			if len(gsEnt.Data) >= 4 {
				gs = stdmath.Float32frombits(binary.LittleEndian.Uint32(gsEnt.Data[:4]))
			}
			return q4Linear{
				Kind:        q4NVFP4,
				Rows:        rows,
				Cols:        cols,
				Data:        wEnt.Data,
				Scales:      scEnt.Data,
				GlobalScale: gs,
				WBlob:       wEnt.BlobData,
				WOffset:     wEnt.Offset,
				ScaleBlob:   scEnt.BlobData,
				ScaleOffset: scEnt.Offset,
			}, nil
		}
		// MXFP8: 4x 8-bit FP8 values per U32, group_size=32
		cols := rawCols * 4
		return q4Linear{
			Kind:        q4MXFP8,
			Rows:        rows,
			Cols:        cols,
			Data:        wEnt.Data,
			Scales:      scEnt.Data,
			GlobalScale: 1.0,
			WBlob:       wEnt.BlobData,
			WOffset:     wEnt.Offset,
			ScaleBlob:   scEnt.BlobData,
			ScaleOffset: scEnt.Offset,
		}, nil
	}

	switch wEnt.DType {
	case "BF16":
		return q4Linear{Kind: q4BF16, Rows: rows, Cols: rawCols, Data: wEnt.Data, WBlob: wEnt.BlobData, WOffset: wEnt.Offset}, nil
	case "F16":
		return q4Linear{Kind: q4F16, Rows: rows, Cols: rawCols, Data: wEnt.Data, WBlob: wEnt.BlobData, WOffset: wEnt.Offset}, nil
	case "F32":
		return q4Linear{Kind: q4F32, Rows: rows, Cols: rawCols, Data: wEnt.Data, WBlob: wEnt.BlobData, WOffset: wEnt.Offset}, nil
	default:
		return q4Linear{}, fmt.Errorf("unsupported dtype %q for linear tensor %q", wEnt.DType, baseName)
	}
}

func loadQ4ExpertLinear(store *safetensors.Store, baseName string) (q4ExpertLinear, error) {
	wEnt := store.Get(baseName)
	if wEnt == nil {
		return q4ExpertLinear{}, fmt.Errorf("missing expert tensor %q", baseName)
	}
	if len(wEnt.Shape) != 3 {
		return q4ExpertLinear{}, fmt.Errorf("expert tensor %q expected 3D shape, got %v", baseName, wEnt.Shape)
	}
	numExperts := int(wEnt.Shape[0])
	rows := int(wEnt.Shape[1])
	rawCols := int(wEnt.Shape[2])

	scEnt := store.Get(baseName + ".scale")
	gsEnt := store.Get(baseName + ".global_scale")

	if wEnt.DType == "U32" && scEnt != nil && gsEnt != nil {
		cols := rawCols * 8
		gs := make([]float32, numExperts)
		for i := 0; i < numExperts && (i+1)*4 <= len(gsEnt.Data); i++ {
			gs[i] = stdmath.Float32frombits(binary.LittleEndian.Uint32(gsEnt.Data[i*4:]))
		}
		return q4ExpertLinear{
			Kind:         q4NVFP4,
			NumExperts:   numExperts,
			Rows:         rows,
			Cols:         cols,
			RowBytes:     cols / 2,
			ScaleBytes:   cols / 16,
			Data:         wEnt.Data,
			Scales:       scEnt.Data,
			GlobalScales: gs,
			WBlob:        wEnt.BlobData,
			WOffset:      wEnt.Offset,
			ScaleBlob:    scEnt.BlobData,
			ScaleOffset:  scEnt.Offset,
			GSBlob:       gsEnt.BlobData,
			GSOffset:     gsEnt.Offset,
		}, nil
	}
	if wEnt.DType == "U32" && scEnt != nil {
		cols := rawCols * 4
		return q4ExpertLinear{
			Kind:       q4MXFP8,
			NumExperts: numExperts,
			Rows:       rows,
			Cols:       cols,
			RowBytes:   cols,
			ScaleBytes: cols / 32,
			Data:       wEnt.Data,
			Scales:     scEnt.Data,
		}, nil
	}
	if wEnt.DType == "BF16" {
		return q4ExpertLinear{
			Kind:       q4BF16,
			NumExperts: numExperts,
			Rows:       rows,
			Cols:       rawCols,
			RowBytes:   rawCols * 2,
			Data:       wEnt.Data,
		}, nil
	}
	return q4ExpertLinear{}, fmt.Errorf("unsupported expert tensor %q dtype=%s", baseName, wEnt.DType)
}

func loadF32Slice(store *safetensors.Store, name string, foldOne bool) ([]float32, error) {
	ent := store.Get(name)
	if ent == nil {
		return nil, fmt.Errorf("missing tensor %q", name)
	}
	var count int
	switch ent.DType {
	case "BF16", "F16":
		count = len(ent.Data) / 2
	case "F32":
		count = len(ent.Data) / 4
	default:
		return nil, fmt.Errorf("unsupported 1D/ND float dtype %q for %q", ent.DType, name)
	}
	out := make([]float32, count)
	add := float32(0.0)
	if foldOne {
		add = 1.0
	}
	switch ent.DType {
	case "BF16":
		for i := 0; i < count; i++ {
			u := binary.LittleEndian.Uint16(ent.Data[i*2:])
			out[i] = bf16ToF32(u) + add
		}
	case "F16":
		for i := 0; i < count; i++ {
			u := binary.LittleEndian.Uint16(ent.Data[i*2:])
			out[i] = f16ToF32(u) + add
		}
	case "F32":
		for i := 0; i < count; i++ {
			out[i] = stdmath.Float32frombits(binary.LittleEndian.Uint32(ent.Data[i*4:])) + add
		}
	}
	return out, nil
}

func loadI64Slice(store *safetensors.Store, name string) ([]int64, error) {
	ent := store.Get(name)
	if ent == nil {
		return nil, fmt.Errorf("missing int64 tensor %q", name)
	}
	switch ent.DType {
	case "I64":
		n := len(ent.Data) / 8
		out := make([]int64, n)
		for i := 0; i < n; i++ {
			out[i] = int64(binary.LittleEndian.Uint64(ent.Data[i*8:]))
		}
		return out, nil
	case "I32":
		n := len(ent.Data) / 4
		out := make([]int64, n)
		for i := 0; i < n; i++ {
			out[i] = int64(int32(binary.LittleEndian.Uint32(ent.Data[i*4:])))
		}
		return out, nil
	default:
		return nil, fmt.Errorf("unsupported int dtype %q for %q", ent.DType, name)
	}
}

// DequantRow writes row r of matrix m into dst (length m.Cols).
func (m *q4Linear) DequantRow(dst []float32, row int) {
	cols := m.Cols
	switch m.Kind {
	case q4BF16:
		off := row * cols * 2
		src := m.Data[off : off+cols*2]
		for k := 0; k < cols; k++ {
			dst[k] = bf16ToF32(binary.LittleEndian.Uint16(src[k*2:]))
		}
	case q4F16:
		off := row * cols * 2
		src := m.Data[off : off+cols*2]
		for k := 0; k < cols; k++ {
			dst[k] = f16ToF32(binary.LittleEndian.Uint16(src[k*2:]))
		}
	case q4F32:
		off := row * cols * 4
		src := m.Data[off : off+cols*4]
		for k := 0; k < cols; k++ {
			dst[k] = stdmath.Float32frombits(binary.LittleEndian.Uint32(src[k*4:]))
		}
	case q4MXFP8:
		wRow := m.Data[row*cols : (row+1)*cols]
		nGroups := cols / 32
		sRow := m.Scales[row*nGroups : (row+1)*nGroups]
		for g := 0; g < nGroups; g++ {
			sc := e8m0LUT[sRow[g]]
			base := g * 32
			for i := 0; i < 32; i++ {
				dst[base+i] = fp8E4M3LUT[wRow[base+i]] * sc
			}
		}
	case q4NVFP4:
		rowBytes := cols / 2
		wRow := m.Data[row*rowBytes : (row+1)*rowBytes]
		nGroups := cols / 16
		sRow := m.Scales[row*nGroups : (row+1)*nGroups]
		gs := m.GlobalScale
		for g := 0; g < nGroups; g++ {
			sc := fp8E4M3LUT[sRow[g]] * gs
			bBase := g * 8
			kBase := g * 16
			for i := 0; i < 8; i++ {
				b := wRow[bBase+i]
				dst[kBase+i*2] = fp4E2M1LUT[b&0x0F] * sc
				dst[kBase+i*2+1] = fp4E2M1LUT[b>>4] * sc
			}
		}
	}
}

// MatVec computes dst = m @ x for rows [0, m.Rows).
func (m *q4Linear) MatVec(dst, x []float32, pool *q4Pool) {
	m.MatVecRange(dst, x, 0, m.Rows, pool)
}

// MatVecRange computes dst[0 : rowEnd-rowStart] = m[rowStart:rowEnd] @ x.
func (m *q4Linear) MatVecRange(dst, x []float32, rowStart, rowEnd int, pool *q4Pool) {
	nRows := rowEnd - rowStart
	if nRows <= 0 {
		return
	}
	cols := m.Cols

	runSlice := func(s, e int) {
		switch m.Kind {
		case q4MXFP8:
			nGroups := cols / 32
			data := m.Data
			scales := m.Scales
			for r := s; r < e; r++ {
				row := rowStart + r
				wRow := data[row*cols : (row+1)*cols]
				sRow := scales[row*nGroups : (row+1)*nGroups]
				var total float32
				for g := 0; g < nGroups; g++ {
					sc := e8m0LUT[sRow[g]]
					base := g * 32
					wb := wRow[base : base+32]
					xb := x[base : base+32]
					var gsum float32
					for i := 0; i < 32; i += 4 {
						gsum += xb[i]*fp8E4M3LUT[wb[i]] +
							xb[i+1]*fp8E4M3LUT[wb[i+1]] +
							xb[i+2]*fp8E4M3LUT[wb[i+2]] +
							xb[i+3]*fp8E4M3LUT[wb[i+3]]
					}
					total += sc * gsum
				}
				dst[r] = total
			}
		case q4NVFP4:
			rowBytes := cols / 2
			nGroups := cols / 16
			data := m.Data
			scales := m.Scales
			gs := m.GlobalScale
			for r := s; r < e; r++ {
				row := rowStart + r
				wRow := data[row*rowBytes : (row+1)*rowBytes]
				sRow := scales[row*nGroups : (row+1)*nGroups]
				var total float32
				for g := 0; g < nGroups; g++ {
					sc := fp8E4M3LUT[sRow[g]] * gs
					wb := wRow[g*8 : g*8+8]
					xb := x[g*16 : g*16+16]
					var gsum float32
					for i := 0; i < 8; i++ {
						b := wb[i]
						gsum += xb[i*2]*fp4E2M1LUT[b&0x0F] + xb[i*2+1]*fp4E2M1LUT[b>>4]
					}
					total += sc * gsum
				}
				dst[r] = total
			}
		case q4BF16:
			rowBytes := cols * 2
			data := m.Data
			for r := s; r < e; r++ {
				row := rowStart + r
				wRow := data[row*rowBytes : (row+1)*rowBytes]
				var total float32
				for k := 0; k < cols; k++ {
					u := uint16(wRow[k*2]) | uint16(wRow[k*2+1])<<8
					total += x[k] * bf16ToF32(u)
				}
				dst[r] = total
			}
		case q4F16:
			rowBytes := cols * 2
			data := m.Data
			for r := s; r < e; r++ {
				row := rowStart + r
				wRow := data[row*rowBytes : (row+1)*rowBytes]
				var total float32
				for k := 0; k < cols; k++ {
					u := uint16(wRow[k*2]) | uint16(wRow[k*2+1])<<8
					total += x[k] * f16ToF32(u)
				}
				dst[r] = total
			}
		case q4F32:
			rowBytes := cols * 4
			data := m.Data
			for r := s; r < e; r++ {
				row := rowStart + r
				wRow := data[row*rowBytes : (row+1)*rowBytes]
				var total float32
				for k := 0; k < cols; k++ {
					total += x[k] * stdmath.Float32frombits(binary.LittleEndian.Uint32(wRow[k*4:]))
				}
				dst[r] = total
			}
		}
	}

	if pool != nil && nRows*cols >= 65536 {
		pool.parallelFor(nRows, runSlice)
	} else {
		runSlice(0, nRows)
	}
}

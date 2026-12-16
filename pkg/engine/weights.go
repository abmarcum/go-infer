package engine

import (
	"fmt"
	"go-inference/pkg/gguf"
	"go-inference/pkg/math"
	"go-inference/pkg/metal"
	"go-inference/pkg/quant"
	"unsafe"
)

// Weights manages loaded model tensor weights and dispatching for matrix operations.
type Weights struct {
	F32Weights map[string][]float32
	RawWeights map[string][]byte
	GPUBufs    map[string]unsafe.Pointer
	Meta       map[string]gguf.TensorInfo
	tokenEmbd  ResolvedTensor
}

// NewWeights initializes weights from a GGUF reader.
func NewWeights(reader *gguf.Reader) (*Weights, error) {
	f32Map := make(map[string][]float32)
	rawMap := make(map[string][]byte)
	metaMap := make(map[string]gguf.TensorInfo)
	gpuMap := make(map[string]unsafe.Pointer)

	for name, info := range reader.Header.Tensors {
		metaMap[name] = info
		raw, _, err := reader.GetTensorData(name)
		if err != nil {
			return nil, fmt.Errorf("read tensor %s: %w", name, err)
		}
		rawMap[name] = raw

		// Pre-wrap raw tensor byte slices into persistent GPU buffers if Metal is active
		if metal.IsAvailable() && len(raw) > 0 {
			gpuMap[name] = metal.CreateBuffer(unsafe.Pointer(&raw[0]), len(raw))
		}

		// If it's a 1D normalization weight or bias, cache as F32 for fast direct access
		if len(info.Dimensions) == 1 {
			switch info.Type {
			case gguf.GGMLTypeF32:
				f32Map[name] = quant.DequantizeF32(raw, info.NumElements())
			case gguf.GGMLTypeF16:
				f32Map[name] = quant.DequantizeF16(raw, info.NumElements())
			case gguf.GGMLTypeBF16:
				f32Map[name] = quant.DequantizeBF16(raw, info.NumElements())
			case gguf.GGMLTypeQ4_0:
				f32Map[name] = quant.DequantizeQ4_0(raw, info.NumElements())
			case gguf.GGMLTypeQ4_1:
				f32Map[name] = quant.DequantizeQ4_1(raw, info.NumElements())
			case gguf.GGMLTypeQ5_0:
				f32Map[name] = quant.DequantizeQ5_0(raw, info.NumElements())
			case gguf.GGMLTypeQ5_1:
				f32Map[name] = quant.DequantizeQ5_1(raw, info.NumElements())
			case gguf.GGMLTypeQ8_0:
				f32Map[name] = quant.DequantizeQ8_0(raw, info.NumElements())
			case gguf.GGMLTypeQ4_K:
				f32Map[name] = quant.DequantizeQ4_K(raw, info.NumElements())
			case gguf.GGMLTypeQ6_K:
				f32Map[name] = quant.DequantizeQ6_K(raw, info.NumElements())
			default:
				f32Map[name] = quant.DequantizeF32(raw, info.NumElements())
			}
		} else if info.Type == gguf.GGMLTypeF32 {
			// Zero-copy view over aligned mmap F32 weights avoids doubling RAM footprint
			f32Map[name] = quant.ViewF32(raw, info.NumElements())
		}
	}

	weights := &Weights{
		F32Weights: f32Map,
		RawWeights: rawMap,
		GPUBufs:    gpuMap,
		Meta:       metaMap,
	}
	weights.tokenEmbd = weights.ResolveTensor("token_embd.weight")
	return weights, nil
}

// ResolvedTensor holds pre-resolved tensor metadata and raw/GPU pointers to avoid per-token map lookups.
type ResolvedTensor struct {
	Name   string
	Raw    []byte
	F32    []float32
	GPUBuf unsafe.Pointer
	Type   uint32
	Valid  bool
}

// LayerWeightsCache holds pre-resolved tensor references for a standard transformer layer.
type LayerWeightsCache struct {
	AttnNorm []float32
	FFNNorm  []float32
	BQ       []float32
	BK       []float32
	BV       []float32
	WQ       ResolvedTensor
	WK       ResolvedTensor
	WV       ResolvedTensor
	WO       ResolvedTensor
	FFNGate  ResolvedTensor
	FFNUp    ResolvedTensor
	FFNDown  ResolvedTensor
}

var tensorNameAliases = map[string][]string{
	"output_norm.weight": {"norm.weight", "model.norm.weight", "output.norm.weight"},
	"output.weight":      {"token_embd.weight", "model.embed_tokens.weight"},
	"token_embd.weight":  {"model.embed_tokens.weight", "tok_embeddings.weight", "embd.weight"},
}

// ResolveTensorName checks for common GGUF naming variations.
func (w *Weights) ResolveTensorName(name string) (string, bool) {
	if _, ok := w.Meta[name]; ok {
		return name, true
	}

	if candidates, ok := tensorNameAliases[name]; ok {
		for _, cand := range candidates {
			if _, ok := w.Meta[cand]; ok {
				return cand, true
			}
		}
	}

	return name, false
}

// ResolveTensor returns a pre-resolved tensor descriptor for fast zero-lookup MatMul dispatch.
func (w *Weights) ResolveTensor(name string) ResolvedTensor {
	resolved, ok := w.ResolveTensorName(name)
	if !ok {
		return ResolvedTensor{}
	}
	info, ok := w.Meta[resolved]
	if !ok {
		return ResolvedTensor{}
	}
	return ResolvedTensor{
		Name:   resolved,
		Raw:    w.RawWeights[resolved],
		F32:    w.F32Weights[resolved],
		GPUBuf: w.GPUBufs[resolved],
		Type:   info.Type,
		Valid:  true,
	}
}

// MatMulResolved executes y = W * x using a pre-resolved tensor descriptor (zero fmt.Sprintf or map lookups).
func (w *Weights) MatMulResolved(gemv *math.GEMVEngine, y, x []float32, t *ResolvedTensor, rows, cols int) {
	if t == nil || !t.Valid {
		return
	}
	if metal.IsAvailable() {
		if t.GPUBuf != nil {
			if err := metal.MatMulBuf(int(t.Type), y, x, t.GPUBuf, rows, cols); err == nil {
				return
			}
		}
	}
	switch t.Type {
	case gguf.GGMLTypeQ4_0:
		gemv.MatMulQ4_0(y, x, t.Raw, rows, cols)
	case gguf.GGMLTypeQ8_0:
		gemv.MatMulQ8_0(y, x, t.Raw, rows, cols)
	case gguf.GGMLTypeQ4_K:
		gemv.MatMulQ4_K(y, x, t.Raw, rows, cols)
	case gguf.GGMLTypeQ6_K:
		gemv.MatMulQ6_K(y, x, t.Raw, rows, cols)
	case gguf.GGMLTypeQ2_K:
		gemv.MatMulQ2_K(y, x, t.Raw, rows, cols)
	case gguf.GGMLTypeQ3_K:
		gemv.MatMulQ3_K(y, x, t.Raw, rows, cols)
	case gguf.GGMLTypeF16:
		gemv.MatMulF16(y, x, t.Raw, rows, cols)
	case gguf.GGMLTypeBF16:
		gemv.MatMulBF16(y, x, t.Raw, rows, cols)
	case gguf.GGMLTypeF32:
		if t.F32 == nil {
			t.F32 = quant.DequantizeF32(t.Raw, rows*cols)
			w.F32Weights[t.Name] = t.F32
		}
		gemv.MatMulF32(y, x, t.F32, rows, cols)
	default:
		if t.F32 == nil {
			t.F32 = quant.DequantizeF32(t.Raw, rows*cols)
			w.F32Weights[t.Name] = t.F32
		}
		gemv.MatMulF32(y, x, t.F32, rows, cols)
	}
}

// Get1DWeight returns 1D weight tensor or a fallback slice of 1.0s if missing.
func (w *Weights) Get1DWeight(name string, defaultDim int) []float32 {
	resolved, ok := w.ResolveTensorName(name)
	if ok {
		if f32s, exists := w.F32Weights[resolved]; exists && len(f32s) > 0 {
			return f32s
		}
	}

	// Safe fallback: array of 1.0s
	ones := make([]float32, defaultDim)
	for i := range ones {
		ones[i] = 1.0
	}
	return ones
}

// Get1DBias returns 1D bias tensor as float32 slice, or nil if not present.
func (w *Weights) Get1DBias(name string) []float32 {
	resolved, ok := w.ResolveTensorName(name)
	if ok {
		if f32s, exists := w.F32Weights[resolved]; exists && len(f32s) > 0 {
			return f32s
		}
	}
	return nil
}

// ExtractEmbedding copies the embedding vector for a token directly into out with zero heap allocations.
func (w *Weights) ExtractEmbedding(token int, out []float32, dim int) {
	if token < 0 || dim <= 0 || len(out) < dim {
		return
	}
	te := w.tokenEmbd
	if !te.Valid {
		te = w.ResolveTensor("token_embd.weight")
		if !te.Valid {
			return
		}
		w.tokenEmbd = te
	}
	raw := te.Raw

	switch te.Type {
	case gguf.GGMLTypeF32:
		f32s := te.F32
		if f32s == nil {
			info := w.Meta[te.Name]
			f32s = quant.ViewF32(raw, info.NumElements())
			w.F32Weights[te.Name] = f32s
			w.tokenEmbd.F32 = f32s
		}
		start := token * dim
		if start >= 0 && start+dim <= len(f32s) {
			copy(out[:dim], f32s[start:start+dim])
		}
	case gguf.GGMLTypeF16:
		byteOffset := token * dim * 2
		if byteOffset >= 0 && byteOffset+dim*2 <= len(raw) {
			for i := 0; i < dim; i++ {
				h := uint16(raw[byteOffset+i*2]) | (uint16(raw[byteOffset+i*2+1]) << 8)
				out[i] = quant.FP16ToFP32(h)
			}
		}
	case gguf.GGMLTypeBF16:
		byteOffset := token * dim * 2
		if byteOffset >= 0 && byteOffset+dim*2 <= len(raw) {
			for i := 0; i < dim; i++ {
				h := uint16(raw[byteOffset+i*2]) | (uint16(raw[byteOffset+i*2+1]) << 8)
				out[i] = quant.BF16ToFP32(h)
			}
		}
	case gguf.GGMLTypeQ4_0:
		bytesPerToken := (dim / 32) * 18
		byteOffset := token * bytesPerToken
		if byteOffset >= 0 && byteOffset+bytesPerToken <= len(raw) {
			quant.DequantizeQ4_0Into(out, raw[byteOffset:byteOffset+bytesPerToken], dim)
		}
	case gguf.GGMLTypeQ4_1:
		bytesPerToken := (dim / 32) * 20
		byteOffset := token * bytesPerToken
		if byteOffset >= 0 && byteOffset+bytesPerToken <= len(raw) {
			quant.DequantizeQ4_1Into(out, raw[byteOffset:byteOffset+bytesPerToken], dim)
		}
	case gguf.GGMLTypeQ5_0:
		bytesPerToken := (dim / 32) * 22
		byteOffset := token * bytesPerToken
		if byteOffset >= 0 && byteOffset+bytesPerToken <= len(raw) {
			quant.DequantizeQ5_0Into(out, raw[byteOffset:byteOffset+bytesPerToken], dim)
		}
	case gguf.GGMLTypeQ5_1:
		bytesPerToken := (dim / 32) * 24
		byteOffset := token * bytesPerToken
		if byteOffset >= 0 && byteOffset+bytesPerToken <= len(raw) {
			quant.DequantizeQ5_1Into(out, raw[byteOffset:byteOffset+bytesPerToken], dim)
		}
	case gguf.GGMLTypeQ8_0:
		bytesPerToken := (dim / 32) * 34
		byteOffset := token * bytesPerToken
		if byteOffset >= 0 && byteOffset+bytesPerToken <= len(raw) {
			quant.DequantizeQ8_0Into(out, raw[byteOffset:byteOffset+bytesPerToken], dim)
		}
	case gguf.GGMLTypeQ4_K:
		bytesPerToken := (dim / 256) * 144
		byteOffset := token * bytesPerToken
		if byteOffset >= 0 && byteOffset+bytesPerToken <= len(raw) {
			quant.DequantizeQ4_KInto(out, raw[byteOffset:byteOffset+bytesPerToken], dim)
		}
	case gguf.GGMLTypeQ6_K:
		bytesPerToken := (dim / 256) * 210
		byteOffset := token * bytesPerToken
		if byteOffset >= 0 && byteOffset+bytesPerToken <= len(raw) {
			quant.DequantizeQ6_KInto(out, raw[byteOffset:byteOffset+bytesPerToken], dim)
		}
	case gguf.GGMLTypeQ2_K:
		bytesPerToken := (dim / 256) * 84
		byteOffset := token * bytesPerToken
		if byteOffset >= 0 && byteOffset+bytesPerToken <= len(raw) {
			quant.DequantizeQ2_KInto(out, raw[byteOffset:byteOffset+bytesPerToken], dim)
		}
	case gguf.GGMLTypeQ3_K:
		bytesPerToken := (dim / 256) * 110
		byteOffset := token * bytesPerToken
		if byteOffset >= 0 && byteOffset+bytesPerToken <= len(raw) {
			quant.DequantizeQ3_KInto(out, raw[byteOffset:byteOffset+bytesPerToken], dim)
		}
	}
}

// MatMul executes parallel matrix multiplication y = W * x for the specified tensor.
func (w *Weights) MatMul(gemv *math.GEMVEngine, y, x []float32, tensorName string, rows, cols int) {
	resolvedName, ok := w.ResolveTensorName(tensorName)
	if !ok {
		return
	}

	info, ok := w.Meta[resolvedName]
	if !ok {
		return
	}

	raw := w.RawWeights[resolvedName]

	// 1. Try Apple Metal GPU acceleration if available
	if metal.IsAvailable() {
		if buf, ok := w.GPUBufs[resolvedName]; ok && buf != nil {
			if err := metal.MatMulBuf(int(info.Type), y, x, buf, rows, cols); err == nil {
				return
			}
		}

		switch info.Type {
		case gguf.GGMLTypeQ4_0:
			if err := metal.MatMulQ4_0(y, x, raw, rows, cols); err == nil {
				return
			}
		case gguf.GGMLTypeQ8_0:
			if err := metal.MatMulQ8_0(y, x, raw, rows, cols); err == nil {
				return
			}
		case gguf.GGMLTypeQ4_K:
			if err := metal.MatMulQ4_K(y, x, raw, rows, cols); err == nil {
				return
			}
		case gguf.GGMLTypeQ6_K:
			if err := metal.MatMulQ6_K(y, x, raw, rows, cols); err == nil {
				return
			}
		case gguf.GGMLTypeF16:
			if err := metal.MatMulF16(y, x, raw, rows, cols); err == nil {
				return
			}
		case gguf.GGMLTypeF32:
			f32s := w.F32Weights[resolvedName]
			if f32s == nil {
				f32s = quant.DequantizeF32(raw, rows*cols)
				w.F32Weights[resolvedName] = f32s
			}
			if err := metal.MatMulF32(y, x, f32s, rows, cols); err == nil {
				return
			}
		}
	}

	// 2. Multithreaded CPU Fallback
	switch info.Type {
	case gguf.GGMLTypeQ4_0:
		gemv.MatMulQ4_0(y, x, raw, rows, cols)
	case gguf.GGMLTypeQ8_0:
		gemv.MatMulQ8_0(y, x, raw, rows, cols)
	case gguf.GGMLTypeQ4_K:
		gemv.MatMulQ4_K(y, x, raw, rows, cols)
	case gguf.GGMLTypeQ6_K:
		gemv.MatMulQ6_K(y, x, raw, rows, cols)
	case gguf.GGMLTypeQ2_K:
		gemv.MatMulQ2_K(y, x, raw, rows, cols)
	case gguf.GGMLTypeQ3_K:
		gemv.MatMulQ3_K(y, x, raw, rows, cols)
	case gguf.GGMLTypeF16:
		gemv.MatMulF16(y, x, raw, rows, cols)
	case gguf.GGMLTypeBF16:
		gemv.MatMulBF16(y, x, raw, rows, cols)
	case gguf.GGMLTypeF32:
		f32s := w.F32Weights[resolvedName]
		if f32s == nil {
			f32s = quant.DequantizeF32(raw, rows*cols)
			w.F32Weights[resolvedName] = f32s
		}
		gemv.MatMulF32(y, x, f32s, rows, cols)
	default:
		// Fallback dequantize to F32
		f32s := w.F32Weights[resolvedName]
		if f32s == nil {
			f32s = quant.DequantizeF32(raw, rows*cols)
			w.F32Weights[resolvedName] = f32s
		}
		gemv.MatMulF32(y, x, f32s, rows, cols)
	}
}

// MatMulBatch executes batched matrix multiplication Y (batch x rows) = X (batch x cols) * W^T
func (w *Weights) MatMulBatch(y, x []float32, tensorName string, batchSize, rows, cols int) bool {
	resolvedName, ok := w.ResolveTensorName(tensorName)
	if !ok {
		return false
	}
	info, ok := w.Meta[resolvedName]
	if !ok {
		return false
	}
	raw := w.RawWeights[resolvedName]

	if metal.IsAvailable() {
		if buf, ok := w.GPUBufs[resolvedName]; ok && buf != nil {
			if err := metal.MatMulBatchBuf(int(info.Type), y, x, buf, batchSize, rows, cols); err == nil {
				return true
			}
		}
		if err := metal.MatMulBatch(y, x, raw, info.Type, batchSize, rows, cols); err == nil {
			return true
		}
	}
	return false
}

// MatMulFusedGateUpBatch executes fused Gate + Up GEMM + SwiGLU:
// Y (batch x rows) = SwiGLU(X * W_gate^T, X * W_up^T)
func (w *Weights) MatMulFusedGateUpBatch(y, x []float32, gateTensor, upTensor string, batchSize, rows, cols int) bool {
	if !metal.IsAvailable() {
		return false
	}
	rGate, ok := w.ResolveTensorName(gateTensor)
	if !ok {
		return false
	}
	rUp, ok := w.ResolveTensorName(upTensor)
	if !ok {
		return false
	}
	infoGate, ok := w.Meta[rGate]
	if !ok {
		return false
	}
	infoUp, ok := w.Meta[rUp]
	if !ok {
		return false
	}
	if infoGate.Type != infoUp.Type {
		return false
	}
	bufGate := w.GPUBufs[rGate]
	bufUp := w.GPUBufs[rUp]
	if bufGate != nil && bufUp != nil {
		if err := metal.MatMulFusedGateUpBatchBuf(int(infoGate.Type), y, x, bufGate, bufUp, batchSize, rows, cols); err == nil {
			return true
		}
	}
	return false
}

// Close releases persistent GPU buffer handles and cleans up resources.
func (w *Weights) Close() {
	if w.GPUBufs != nil && metal.IsAvailable() {
		for _, buf := range w.GPUBufs {
			if buf != nil {
				metal.ReleaseBuffer(buf)
			}
		}
		w.GPUBufs = nil
	}
}

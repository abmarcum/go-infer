//go:build darwin && cgo

package metal

/*
#cgo darwin CFLAGS: -x objective-c -fobjc-arc
#cgo darwin LDFLAGS: -framework Metal -framework Foundation
#include <stdlib.h>
#include "qwen4_metal.h"
*/
import "C"
import (
	"fmt"
	"os"
	"sync"
	"unsafe"
)

var (
	q4InitOnce sync.Once
	q4InitErr  error
)

// Qwen4TensorRef references a weight (and optional scale / global_scale) slice inside zero-copy MTLBuffers.
type Qwen4TensorRef struct {
	WBuf  unsafe.Pointer
	WOff  int64
	SBuf  unsafe.Pointer
	SOff  int64
	GSBuf unsafe.Pointer
	GSOff int64
	Kind  int
	Rows  int
	Cols  int
}

type Qwen4HCWeights struct {
	HCNorm     unsafe.Pointer
	DownProj   Qwen4TensorRef
	UpProj     Qwen4TensorRef
	InjectProj Qwen4TensorRef
	UseCombine bool
}

type Qwen4PLEWeights struct {
	Present   bool
	KeyProj   Qwen4TensorRef
	ValueProj Qwen4TensorRef
	NormKey   unsafe.Pointer
	NormQuery unsafe.Pointer
	NormConv  unsafe.Pointer
	ConvW     unsafe.Pointer
	Dilation  int
	StateLen  int
}

type Qwen4LayerWeights struct {
	IsLinear bool
	StateIdx int
	PLE      Qwen4PLEWeights
	AttnHC   Qwen4HCWeights

	InProjQKV  Qwen4TensorRef
	InProjZ    Qwen4TensorRef
	InProjA    Qwen4TensorRef
	InProjB    Qwen4TensorRef
	ConvW      unsafe.Pointer
	ALog       unsafe.Pointer
	DTBias     unsafe.Pointer
	LinNormW   unsafe.Pointer
	LinOutProj Qwen4TensorRef

	QProj     Qwen4TensorRef
	KProj     Qwen4TensorRef
	VProj     Qwen4TensorRef
	OProj     Qwen4TensorRef
	QNorm     unsafe.Pointer
	KNorm     unsafe.Pointer
	IdxQKProj Qwen4TensorRef
	IdxQNorm  unsafe.Pointer
	IdxKNorm  unsafe.Pointer

	MLPHC            Qwen4HCWeights
	MoEGate          Qwen4TensorRef
	MoEExpertsGateUp Qwen4TensorRef
	MoEExpertsDown   Qwen4TensorRef
	SharedGate       Qwen4TensorRef
	SharedUp         Qwen4TensorRef
	SharedDown       Qwen4TensorRef
	SharedExpertGate unsafe.Pointer
}

type Qwen4ModelConfig struct {
	NumLayers      int
	NumLinLayers   int
	NumFullLayers  int
	Dim            int
	HCCount        int
	HCLowrank      int
	MoEInter       int
	SharedInter    int
	NumExperts     int
	TopK           int
	LinNK          int
	LinNV          int
	LinDK          int
	LinDV          int
	LinConvK       int
	NHeads         int
	NKVHeads       int
	HeadDim        int
	RotaryDim      int
	IdxNHeads      int
	IdxHeadDim     int
	IdxBudget      int
	IdxCompress    int
	VocabSize      int
	MaxSeq         int
	PLEStateLen    int
	Eps            float32
	GateIsSigmoid  bool
	FinalMixer     Qwen4HCWeights
	LMHead         Qwen4TensorRef
	RoPECOS        unsafe.Pointer
	RoPESIN        unsafe.Pointer
}

// Qwen4ModelHandle owns C-pinned layer structs for zero-overhead single-call GPU dispatch.
type Qwen4ModelHandle struct {
	cLayers unsafe.Pointer
	cModel  unsafe.Pointer
}

func InitQwen4() error {
	if os.Getenv("DISABLE_METAL") == "1" {
		return errUnsupported
	}
	q4InitOnce.Do(func() {
		if ret := C.metal_qwen4_init(); ret != 0 {
			q4InitErr = fmt.Errorf("metal_qwen4_init failed: %d", int(ret))
		}
	})
	return q4InitErr
}

func IsQwen4Available() bool {
	if os.Getenv("DISABLE_METAL") == "1" {
		return false
	}
	return bool(C.metal_qwen4_is_available())
}

func WrapQwen4Blob(ptr unsafe.Pointer, bytes int) unsafe.Pointer {
	if ptr == nil || bytes <= 0 {
		return nil
	}
	return unsafe.Pointer(C.metal_qwen4_wrap_blob(ptr, C.size_t(bytes)))
}

func AllocQwen4State(cfg Qwen4ModelConfig) error {
	ret := C.metal_qwen4_alloc_state(
		C.uint32_t(cfg.NumLinLayers),
		C.uint32_t(cfg.NumFullLayers),
		C.uint32_t(cfg.Dim),
		C.uint32_t(cfg.HCCount),
		C.uint32_t(cfg.HCLowrank),
		C.uint32_t(cfg.MoEInter),
		C.uint32_t(cfg.SharedInter),
		C.uint32_t(cfg.NumExperts),
		C.uint32_t(cfg.TopK),
		C.uint32_t(cfg.LinNK),
		C.uint32_t(cfg.LinNV),
		C.uint32_t(cfg.LinDK),
		C.uint32_t(cfg.LinDV),
		C.uint32_t(cfg.LinConvK),
		C.uint32_t(cfg.NHeads),
		C.uint32_t(cfg.NKVHeads),
		C.uint32_t(cfg.HeadDim),
		C.uint32_t(cfg.IdxNHeads),
		C.uint32_t(cfg.IdxHeadDim),
		C.uint32_t(cfg.IdxBudget),
		C.uint32_t(cfg.IdxCompress),
		C.uint32_t(cfg.VocabSize),
		C.uint32_t(cfg.MaxSeq),
		C.uint32_t(cfg.PLEStateLen),
	)
	if ret != 0 {
		return fmt.Errorf("metal_qwen4_alloc_state failed: %d", int(ret))
	}
	return nil
}

func ResetQwen4State() {
	C.metal_qwen4_reset_state()
}

func FreeQwen4State() {
	C.metal_qwen4_free_state()
}

func toCTensorRef(t Qwen4TensorRef) C.q4_tensor_ref_t {
	return C.q4_tensor_ref_t{
		w_buf:  C.metal_buffer_t(t.WBuf),
		w_off:  C.size_t(t.WOff),
		s_buf:  C.metal_buffer_t(t.SBuf),
		s_off:  C.size_t(t.SOff),
		gs_buf: C.metal_buffer_t(t.GSBuf),
		gs_off: C.size_t(t.GSOff),
		kind:   C.int(t.Kind),
		rows:   C.uint32_t(t.Rows),
		cols:   C.uint32_t(t.Cols),
	}
}

func toCHC(h Qwen4HCWeights) C.q4_hc_weights_t {
	return C.q4_hc_weights_t{
		hc_norm:     C.metal_buffer_t(h.HCNorm),
		down_proj:   toCTensorRef(h.DownProj),
		up_proj:     toCTensorRef(h.UpProj),
		inject_proj: toCTensorRef(h.InjectProj),
		use_combine: C.bool(h.UseCombine),
	}
}

func NewQwen4ModelHandle(cfg Qwen4ModelConfig, layers []Qwen4LayerWeights) *Qwen4ModelHandle {
	n := len(layers)
	if n == 0 {
		return nil
	}
	lSize := C.size_t(n) * C.size_t(unsafe.Sizeof(C.q4_layer_weights_t{}))
	cLayers := C.calloc(1, lSize)
	cSlice := (*[1 << 16]C.q4_layer_weights_t)(cLayers)[:n:n]

	for i, l := range layers {
		cSlice[i] = C.q4_layer_weights_t{
			is_linear: C.bool(l.IsLinear),
			state_idx: C.int32_t(l.StateIdx),
			ple: C.q4_ple_weights_t{
				present:    C.bool(l.PLE.Present),
				key_proj:   toCTensorRef(l.PLE.KeyProj),
				value_proj: toCTensorRef(l.PLE.ValueProj),
				norm_key:   C.metal_buffer_t(l.PLE.NormKey),
				norm_query: C.metal_buffer_t(l.PLE.NormQuery),
				norm_conv:  C.metal_buffer_t(l.PLE.NormConv),
				conv_w:     C.metal_buffer_t(l.PLE.ConvW),
				dilation:   C.uint32_t(l.PLE.Dilation),
				state_len:  C.uint32_t(l.PLE.StateLen),
			},
			attn_hc:             toCHC(l.AttnHC),
			in_proj_qkv:         toCTensorRef(l.InProjQKV),
			in_proj_z:           toCTensorRef(l.InProjZ),
			in_proj_a:           toCTensorRef(l.InProjA),
			in_proj_b:           toCTensorRef(l.InProjB),
			conv_w:              C.metal_buffer_t(l.ConvW),
			a_log:               C.metal_buffer_t(l.ALog),
			dt_bias:             C.metal_buffer_t(l.DTBias),
			lin_norm_w:          C.metal_buffer_t(l.LinNormW),
			lin_out_proj:        toCTensorRef(l.LinOutProj),
			q_proj:              toCTensorRef(l.QProj),
			k_proj:              toCTensorRef(l.KProj),
			v_proj:              toCTensorRef(l.VProj),
			o_proj:              toCTensorRef(l.OProj),
			q_norm:              C.metal_buffer_t(l.QNorm),
			k_norm:              C.metal_buffer_t(l.KNorm),
			idx_qk_proj:         toCTensorRef(l.IdxQKProj),
			idx_q_norm:          C.metal_buffer_t(l.IdxQNorm),
			idx_k_norm:          C.metal_buffer_t(l.IdxKNorm),
			mlp_hc:              toCHC(l.MLPHC),
			moe_gate:            toCTensorRef(l.MoEGate),
			moe_experts_gate_up: toCTensorRef(l.MoEExpertsGateUp),
			moe_experts_down:    toCTensorRef(l.MoEExpertsDown),
			shared_gate:         toCTensorRef(l.SharedGate),
			shared_up:           toCTensorRef(l.SharedUp),
			shared_down:         toCTensorRef(l.SharedDown),
			shared_expert_gate:  C.metal_buffer_t(l.SharedExpertGate),
		}
	}

	cModel := (*C.q4_model_weights_t)(C.calloc(1, C.size_t(unsafe.Sizeof(C.q4_model_weights_t{}))))
	*cModel = C.q4_model_weights_t{
		layers:          (*C.q4_layer_weights_t)(cLayers),
		num_layers:      C.uint32_t(cfg.NumLayers),
		final_mixer:     toCHC(cfg.FinalMixer),
		lm_head:         toCTensorRef(cfg.LMHead),
		rope_cos:        C.metal_buffer_t(cfg.RoPECOS),
		rope_sin:        C.metal_buffer_t(cfg.RoPESIN),
		dim:             C.uint32_t(cfg.Dim),
		hc_count:        C.uint32_t(cfg.HCCount),
		hc_lowrank:      C.uint32_t(cfg.HCLowrank),
		moe_inter:       C.uint32_t(cfg.MoEInter),
		shared_inter:    C.uint32_t(cfg.SharedInter),
		num_experts:     C.uint32_t(cfg.NumExperts),
		top_k:           C.uint32_t(cfg.TopK),
		lin_nk:          C.uint32_t(cfg.LinNK),
		lin_nv:          C.uint32_t(cfg.LinNV),
		lin_dk:          C.uint32_t(cfg.LinDK),
		lin_dv:          C.uint32_t(cfg.LinDV),
		lin_conv_k:      C.uint32_t(cfg.LinConvK),
		n_heads:         C.uint32_t(cfg.NHeads),
		n_kv_heads:      C.uint32_t(cfg.NKVHeads),
		head_dim:        C.uint32_t(cfg.HeadDim),
		rotary_dim:      C.uint32_t(cfg.RotaryDim),
		idx_n_heads:     C.uint32_t(cfg.IdxNHeads),
		idx_head_dim:    C.uint32_t(cfg.IdxHeadDim),
		idx_budget:      C.uint32_t(cfg.IdxBudget),
		idx_compress:    C.uint32_t(cfg.IdxCompress),
		vocab_size:      C.uint32_t(cfg.VocabSize),
		max_seq:         C.uint32_t(cfg.MaxSeq),
		eps:             C.float(cfg.Eps),
		gate_is_sigmoid: C.bool(cfg.GateIsSigmoid),
	}

	return &Qwen4ModelHandle{
		cLayers: cLayers,
		cModel:  unsafe.Pointer(cModel),
	}
}

func (h *Qwen4ModelHandle) Free() {
	if h == nil {
		return
	}
	if h.cModel != nil {
		C.free(h.cModel)
		h.cModel = nil
	}
	if h.cLayers != nil {
		C.free(h.cLayers)
		h.cLayers = nil
	}
}

func ForwardQwen4(
	h *Qwen4ModelHandle,
	emb []float32,
	pleEmb []float32,
	pos int,
	computeLogits bool,
	outLogits []float32,
	outToken *uint32,
) error {
	if h == nil || h.cModel == nil || len(emb) == 0 {
		return errUnsupported
	}
	var plePtr *C.float
	if len(pleEmb) > 0 {
		plePtr = (*C.float)(unsafe.Pointer(&pleEmb[0]))
	}
	var logitsPtr *C.float
	if len(outLogits) > 0 {
		logitsPtr = (*C.float)(unsafe.Pointer(&outLogits[0]))
	}
	var tokPtr *C.uint32_t
	if outToken != nil {
		tokPtr = (*C.uint32_t)(unsafe.Pointer(outToken))
	}
	ret := C.metal_qwen4_forward(
		(*C.float)(unsafe.Pointer(&emb[0])),
		plePtr,
		C.int32_t(pos),
		C.bool(computeLogits),
		logitsPtr,
		tokPtr,
		(*C.q4_model_weights_t)(h.cModel),
	)
	if ret != 0 {
		return fmt.Errorf("metal_qwen4_forward failed: %d", int(ret))
	}
	return nil
}

func PrefillQwen4Batch(
	h *Qwen4ModelHandle,
	embs []float32,
	pleEmbs []float32,
	startPos int,
	batchSize int,
	computeLogits bool,
	outLogits []float32,
) error {
	if h == nil || h.cModel == nil || len(embs) == 0 || batchSize <= 0 {
		return errUnsupported
	}
	var plePtr *C.float
	if len(pleEmbs) > 0 {
		plePtr = (*C.float)(unsafe.Pointer(&pleEmbs[0]))
	}
	var logitsPtr *C.float
	if len(outLogits) > 0 {
		logitsPtr = (*C.float)(unsafe.Pointer(&outLogits[0]))
	}
	ret := C.metal_qwen4_prefill_batch(
		(*C.float)(unsafe.Pointer(&embs[0])),
		plePtr,
		C.int32_t(startPos),
		C.uint32_t(batchSize),
		C.bool(computeLogits),
		logitsPtr,
		(*C.q4_model_weights_t)(h.cModel),
	)
	if ret != 0 {
		return fmt.Errorf("metal_qwen4_prefill_batch failed: %d", int(ret))
	}
	return nil
}

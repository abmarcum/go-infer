//go:build !darwin || !cgo

package metal

import "unsafe"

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
	NumLayers     int
	NumLinLayers  int
	NumFullLayers int
	Dim           int
	HCCount       int
	HCLowrank     int
	MoEInter      int
	SharedInter   int
	NumExperts    int
	TopK          int
	LinNK         int
	LinNV         int
	LinDK         int
	LinDV         int
	LinConvK      int
	NHeads        int
	NKVHeads      int
	HeadDim       int
	RotaryDim     int
	IdxNHeads     int
	IdxHeadDim    int
	IdxBudget     int
	IdxCompress   int
	VocabSize     int
	MaxSeq        int
	PLEStateLen   int
	Eps           float32
	GateIsSigmoid bool
	FinalMixer    Qwen4HCWeights
	LMHead        Qwen4TensorRef
	RoPECOS       unsafe.Pointer
	RoPESIN       unsafe.Pointer
}

type Qwen4ModelHandle struct{}

func InitQwen4() error                                         { return errUnsupported }
func IsQwen4Available() bool                                   { return false }
func WrapQwen4Blob(_ unsafe.Pointer, _ int) unsafe.Pointer     { return nil }
func AllocQwen4State(_ Qwen4ModelConfig) error                 { return errUnsupported }
func ResetQwen4State()                                         {}
func FreeQwen4State()                                          {}
func NewQwen4ModelHandle(_ Qwen4ModelConfig, _ []Qwen4LayerWeights) *Qwen4ModelHandle {
	return nil
}
func (h *Qwen4ModelHandle) Free() {}
func ForwardQwen4(_ *Qwen4ModelHandle, _, _ []float32, _ int, _ bool, _ []float32, _ *uint32) error {
	return errUnsupported
}
func PrefillQwen4Batch(_ *Qwen4ModelHandle, _, _ []float32, _, _ int, _ bool, _ []float32) error {
	return errUnsupported
}

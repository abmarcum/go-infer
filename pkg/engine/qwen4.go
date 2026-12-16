package engine

import (
	"encoding/json"
	"fmt"
	"go-inference/pkg/metal"
	"go-inference/pkg/safetensors"
	"go-inference/pkg/tokenizer"
	stdmath "math"
	"sort"
	"strings"
)

type qwen4RootConfig struct {
	ModelType         string          `json:"model_type"`
	Architectures     []string        `json:"architectures"`
	TieWordEmbeddings bool            `json:"tie_word_embeddings"`
	TextConfig        qwen4TextConfig `json:"text_config"`
}

type qwen4TextConfig struct {
	HiddenSize                    int            `json:"hidden_size"`
	NumHiddenLayers               int            `json:"num_hidden_layers"`
	NumAttentionHeads             int            `json:"num_attention_heads"`
	NumKeyValueHeads              int            `json:"num_key_value_heads"`
	HeadDim                       int            `json:"head_dim"`
	VocabSize                     int            `json:"vocab_size"`
	RMSNormEps                    float64        `json:"rms_norm_eps"`
	BosTokenID                    int            `json:"bos_token_id"`
	EosTokenIDRaw                 json.RawMessage `json:"eos_token_id"`
	NumExperts                    int            `json:"num_experts"`
	NumExpertsPerTok              int            `json:"num_experts_per_tok"`
	MoeIntermediateSize           int            `json:"moe_intermediate_size"`
	SharedExpertIntermediateSize  int            `json:"shared_expert_intermediate_size"`
	LinearNumKeyHeads             int            `json:"linear_num_key_heads"`
	LinearNumValueHeads           int            `json:"linear_num_value_heads"`
	LinearKeyHeadDim              int            `json:"linear_key_head_dim"`
	LinearValueHeadDim            int            `json:"linear_value_head_dim"`
	LinearConvKernelDim           int            `json:"linear_conv_kernel_dim"`
	HCCount                       int            `json:"hc_count"`
	HCLowrank                     int            `json:"hc_lowrank"`
	IndexerNHeads                 int            `json:"indexer_n_heads"`
	IndexerKVHeads                int            `json:"indexer_kv_heads"`
	IndexerHeadDim                int            `json:"indexer_head_dim"`
	IndexerBudget                 int            `json:"indexer_budget"`
	IndexerCompressRatio          int            `json:"indexer_compress_ratio"`
	NgramSize                     int            `json:"ngram_size"`
	HeadsPerNgram                 int            `json:"heads_per_ngram"`
	NgramVocabSizeBase            int            `json:"ngram_vocab_size_base"`
	PLEEmbedDim                   int            `json:"ple_embed_dim"`
	PLELayerIDs                   []int          `json:"ple_layer_ids"`
	PLEConvKernelSize             int            `json:"ple_conv_kernel_size"`
	SplitNgramParts               int            `json:"split_ngram_parts"`
	LayerTypes                    []string       `json:"layer_types"`
	FullAttentionInterval         int            `json:"full_attention_interval"`
	OutputGateType                string         `json:"output_gate_type"`
	HiddenAct                     string         `json:"hidden_act"`
	TieWordEmbeddings             bool           `json:"tie_word_embeddings"`
	MaxPositionEmbeddings         int            `json:"max_position_embeddings"`
	PartialRotaryFactor           float64        `json:"partial_rotary_factor"`
	RopeParameters                struct {
		RopeTheta           float64 `json:"rope_theta"`
		PartialRotaryFactor float64 `json:"partial_rotary_factor"`
	} `json:"rope_parameters"`
}

func (c *qwen4TextConfig) primaryEOS() int {
	if len(c.EosTokenIDRaw) == 0 {
		return 248044
	}
	var single int
	if err := json.Unmarshal(c.EosTokenIDRaw, &single); err == nil {
		return single
	}
	var list []int
	if err := json.Unmarshal(c.EosTokenIDRaw, &list); err == nil && len(list) > 0 {
		return list[0]
	}
	return 248044
}

type q4GatedResidual struct {
	hcNorm      []float32 // [HC*D], 1+w folded
	downProj    q4Linear  // [lowrank, HC*D]
	upProj      q4Linear  // [HC*D, lowrank]
	injectProj  q4Linear  // [HC, HC*D] (only when useCombine)
	useCombine  bool
}

type q4LinearAttn struct {
	inProjQKV q4Linear  // [convDim, D]
	inProjZ   q4Linear  // [valueDim, D]
	inProjA   q4Linear  // [nV, D]
	inProjB   q4Linear  // [nV, D]
	convW     []float32 // [convDim * kernel]
	aLog      []float32 // [nV]
	dtBias    []float32 // [nV]
	normW     []float32 // [dV] (NOT 1+w folded)
	outProj   q4Linear  // [D, valueDim]

	// Mutable recurrent states (reset per sequence)
	convState []float32 // [(kernel-1) * convDim] ring buffer
	convHead  int
	ssmState  []float32 // [nV * dV * dK] float32
}

type q4FullAttn struct {
	qProj       q4Linear  // [nHeads * headDim * 2, D]
	kProj       q4Linear  // [nKVHeads * headDim, D]
	vProj       q4Linear  // [nKVHeads * headDim, D]
	oProj       q4Linear  // [D, nHeads * headDim]
	qNorm       []float32 // [headDim], 1+w folded
	kNorm       []float32 // [headDim], 1+w folded
	indexQKProj q4Linear  // [(idxNHeads + idxKVHeads) * idxHeadDim, D]
	idxQNorm    []float32 // [idxHeadDim], 1+w folded
	idxKNorm    []float32 // [idxHeadDim], 1+w folded

	// Mutable KV & QSA indexer caches
	kCache    []float32 // [maxSeq * kvDim]
	vCache    []float32 // [maxSeq * kvDim]
	idxRawK   []float32 // [maxSeq * idxHeadDim]
	idxBlockK []float32 // [(maxSeq / compressRatio) * idxHeadDim]
}

type q4SparseMoE struct {
	gate             q4Linear       // [numExperts, D]
	expertsGateUp    q4ExpertLinear // [numExperts, 2*moeInter, D]
	expertsDown      q4ExpertLinear // [numExperts, D, moeInter]
	sharedGate       q4Linear       // [sharedInter, D]
	sharedUp         q4Linear       // [sharedInter, D]
	sharedDown       q4Linear       // [D, sharedInter]
	sharedExpertGate []float32      // [D]
}

type q4PLE struct {
	mults        []int64    // [ngramSize]
	sizes        []int64    // [ngramHeads]
	offsets      []int64    // [ngramHeads]
	shards       []q4Linear // [splitNgramParts] NVFP4 embedding shards
	rowsPerShard int64
	headDim      int
	ngramSize    int
	headsPerNgr  int
	eosTokenID   int64

	keyProj   q4Linear  // [HC*D, pleEmbedDim]
	valueProj q4Linear  // [D, pleEmbedDim]
	normKey   []float32 // [HC*D], 1+w folded
	normQuery []float32 // [HC*D], 1+w folded
	normConv  []float32 // [HC*D], 1+w folded
	convW     []float32 // [HC*D * pleConvKernel]
	convK     int
	dilation  int
	stateLen  int // (convK - 1) * dilation

	// Mutable state (reset per sequence)
	prevTokens []int64   // [ngramSize-1]
	convState  []float32 // [stateLen * HC*D] ring buffer
	convHead   int
}

type q4Layer struct {
	isLinear bool
	ple      *q4PLE
	attnHC   q4GatedResidual
	linAttn  *q4LinearAttn
	fullAttn *q4FullAttn
	mlpHC    q4GatedResidual
	mlp      q4SparseMoE
}

// qwen4Runtime executes the Qwen4 MoE (qwen4_moe / qwen4_exp) hybrid architecture.
type qwen4Runtime struct {
	store      *safetensors.Store
	cfg        qwen4TextConfig
	pool       *q4Pool
	maxSeq     int
	rotaryDim  int
	eps        float32
	gateIsSigm bool

	embed      q4Linear
	lmHead     q4Linear
	finalMixer q4GatedResidual
	layers     []q4Layer

	// Precomputed RoPE cos/sin tables [maxSeq * (rotaryDim/2)]
	ropeCos []float32
	ropeSin []float32

	// Reusable per-token scratch buffers (zero heap allocation during decode)
	h             []float32 // [HC*D]
	hcNormed      []float32 // [HC*D]
	hcDown        []float32 // [lowrank]
	hcUp          []float32 // [HC*D]
	hcInject      []float32 // [HC]
	x             []float32 // [D]
	blockOut      []float32 // [D]
	logits        []float32 // [vocabSize]
	qkvBuf        []float32 // [convDim]
	convOutBuf    []float32 // [convDim]
	zBuf          []float32 // [valueDim]
	aBuf          []float32 // [nV]
	bBuf          []float32 // [nV]
	ssmYBuf       []float32 // [valueDim]
	qGateBuf      []float32 // [nHeads * headDim * 2]
	qBuf          []float32 // [nHeads * headDim]
	gateBuf       []float32 // [nHeads * headDim]
	kBuf          []float32 // [kvDim]
	vBuf          []float32 // [kvDim]
	attnOutBuf    []float32 // [nHeads * headDim]
	attnScores    []float32 // [maxSeq]
	idxQBuf       []float32 // [idxNHeads * idxHeadDim]
	idxKBuf       []float32 // [idxHeadDim]
	idxPoolBuf    []float32 // [idxHeadDim]
	idxBlockScore []float32 // [maxSeq / compressRatio]
	idxSelPos     []int     // [indexerBudget + compressRatio]
	routerBuf     []float32 // [numExperts]
	expGUBuf      []float32 // [2 * moeInter]
	expActBuf     []float32 // [moeInter]
	expOutBuf     []float32 // [D]
	shGateBuf     []float32 // [sharedInter]
	shUpBuf       []float32 // [sharedInter]
	shOutBuf      []float32 // [D]
	pleEmbBuf     []float32 // [pleEmbedDim]
	pleKeyBuf     []float32 // [HC*D]
	pleValBuf     []float32 // [D]
	pleQueryBuf   []float32 // [HC*D]
	pleGatedBuf   []float32 // [HC*D]
	pleConvInBuf  []float32 // [HC*D]

	// Optional Apple Metal GPU acceleration backend
	gpu *q4MetalState
}

func qwen4TensorFilter(name string) bool {
	if strings.HasPrefix(name, "model.visual.") ||
		strings.HasPrefix(name, "visual.") ||
		strings.HasPrefix(name, "vision_tower.") ||
		strings.HasPrefix(name, "draft.") ||
		strings.HasPrefix(name, "mtp.") ||
		strings.HasPrefix(name, "model.mtp.") {
		return false
	}
	return true
}

func loadQwen4Model(path string, numThreads int) (*Engine, error) {
	store, err := safetensors.Open(path, qwen4TensorFilter)
	if err != nil {
		return nil, fmt.Errorf("open safetensors model: %w", err)
	}

	var rootCfg qwen4RootConfig
	if err := json.Unmarshal(store.ConfigJSON, &rootCfg); err != nil {
		_ = store.Close()
		return nil, fmt.Errorf("parse config.json: %w", err)
	}
	if rootCfg.ModelType != "qwen4_moe" && rootCfg.ModelType != "qwen4_exp" && rootCfg.TextConfig.ModelType() != "qwen4_moe_text" {
		_ = store.Close()
		return nil, fmt.Errorf("unsupported safetensors model_type %q (expected qwen4_moe)", rootCfg.ModelType)
	}

	tc := rootCfg.TextConfig
	if tc.HiddenSize == 0 || tc.NumHiddenLayers == 0 {
		_ = store.Close()
		return nil, fmt.Errorf("invalid qwen4 text_config: hidden_size=%d layers=%d", tc.HiddenSize, tc.NumHiddenLayers)
	}
	if tc.PLEConvKernelSize <= 0 {
		tc.PLEConvKernelSize = 4
	}
	if tc.FullAttentionInterval <= 0 {
		tc.FullAttentionInterval = 4
	}
	if len(tc.LayerTypes) == 0 {
		tc.LayerTypes = make([]string, tc.NumHiddenLayers)
		for i := 0; i < tc.NumHiddenLayers; i++ {
			if (i+1)%tc.FullAttentionInterval == 0 {
				tc.LayerTypes[i] = "full_attention"
			} else {
				tc.LayerTypes[i] = "linear_attention"
			}
		}
	}
	if tc.OutputGateType == "" {
		tc.OutputGateType = tc.HiddenAct
		if tc.OutputGateType == "" {
			tc.OutputGateType = "sigmoid"
		}
	}

	ropeTheta := tc.RopeParameters.RopeTheta
	if ropeTheta == 0 {
		ropeTheta = 10000000
	}
	partialRotary := tc.RopeParameters.PartialRotaryFactor
	if partialRotary == 0 {
		partialRotary = tc.PartialRotaryFactor
	}
	if partialRotary == 0 {
		partialRotary = 0.25
	}
	rotaryDim := int(float64(tc.HeadDim) * partialRotary)
	if rotaryDim <= 0 || rotaryDim > tc.HeadDim {
		rotaryDim = 64
	}

	eosID := tc.primaryEOS()
	if len(store.TokenizerJSON) == 0 {
		_ = store.Close()
		return nil, fmt.Errorf("qwen4 model is missing tokenizer.json")
	}
	tok, err := tokenizer.NewFromHFTokenizerJSON(store.TokenizerJSON, tc.BosTokenID, eosID)
	if err != nil {
		_ = store.Close()
		return nil, fmt.Errorf("load qwen4 tokenizer: %w", err)
	}

	// Determine tensor prefix ("model.language_model." vs "model." vs "language_model.")
	prefix := "model.language_model."
	if store.Get(prefix+"embed_tokens.weight") == nil {
		if store.Get("model.embed_tokens.weight") != nil {
			prefix = "model."
		} else if store.Get("language_model.model.embed_tokens.weight") != nil {
			prefix = "language_model.model."
		}
	}
	// HF/Ollama `model.language_model.*` checkpoints store norm weights as `w` for `1+w`.
	foldOne := strings.HasPrefix(prefix, "model.language_model.")

	maxSeq := 8192
	if tc.MaxPositionEmbeddings > 0 && tc.MaxPositionEmbeddings < maxSeq {
		maxSeq = tc.MaxPositionEmbeddings
	}

	rt, err := buildQwen4Runtime(store, tc, prefix, foldOne, maxSeq, rotaryDim, float32(ropeTheta), numThreads)
	if err != nil {
		_ = store.Close()
		return nil, err
	}

	// Enable Apple Metal GPU acceleration if available on darwin/arm64
	rt.initMetal()

	cfg := ModelConfig{
		Architecture:          "qwen4_moe",
		Dim:                   tc.HiddenSize,
		HiddenDim:             tc.MoeIntermediateSize,
		NumLayers:             tc.NumHiddenLayers,
		NumHeads:              tc.NumAttentionHeads,
		NumKVHeads:            tc.NumKeyValueHeads,
		HeadDimOverride:       tc.HeadDim,
		VocabSize:             tc.VocabSize,
		SeqLen:                maxSeq,
		RopeTheta:             float32(ropeTheta),
		RopeDim:               rotaryDim,
		Eps:                   float32(tc.RMSNormEps),
		BosID:                 tc.BosTokenID,
		EosID:                 eosID,
		EotID:                 tok.EotTokenID,
		AddBOS:                false,
		FullAttentionInterval: tc.FullAttentionInterval,
		SSMInnerSize:          tc.LinearNumValueHeads * tc.LinearValueHeadDim,
		SSMConvKernel:         tc.LinearConvKernelDim,
		SSMStateSize:          tc.LinearKeyHeadDim,
		SSMGroupCount:         tc.LinearNumKeyHeads,
		SSMTimeStepRank:       tc.LinearNumValueHeads,
	}

	return &Engine{
		Config:    cfg,
		Tokenizer: tok,
		Qwen4:     rt,
	}, nil
}

func (c *qwen4TextConfig) ModelType() string {
	return ""
}

func buildQwen4Runtime(
	store *safetensors.Store,
	tc qwen4TextConfig,
	prefix string,
	foldOne bool,
	maxSeq int,
	rotaryDim int,
	ropeTheta float32,
	numThreads int,
) (*qwen4Runtime, error) {
	embed, err := loadQ4Linear(store, prefix+"embed_tokens.weight")
	if err != nil {
		return nil, err
	}

	var lmHead q4Linear
	if tc.TieWordEmbeddings {
		lmHead = embed
	} else {
		lmHead, err = loadQ4Linear(store, "lm_head.weight")
		if err != nil {
			lmHead, err = loadQ4Linear(store, prefix+"lm_head.weight")
			if err != nil {
				return nil, err
			}
		}
	}

	finalMixer, err := loadQ4GatedResidual(store, prefix+"hyper_connection_mixer.", foldOne, false)
	if err != nil {
		return nil, err
	}

	pleLayerSet := make(map[int]bool, len(tc.PLELayerIDs))
	for _, id := range tc.PLELayerIDs {
		pleLayerSet[id] = true // 1-based layer indices
	}

	d := tc.HiddenSize
	hc := tc.HCCount
	hcDim := hc * d
	keyDim := tc.LinearNumKeyHeads * tc.LinearKeyHeadDim
	valDim := tc.LinearNumValueHeads * tc.LinearValueHeadDim
	convDim := keyDim*2 + valDim
	kvDim := tc.NumKeyValueHeads * tc.HeadDim
	idxComp := tc.IndexerCompressRatio
	if idxComp <= 0 {
		idxComp = 4
	}
	maxBlocks := (maxSeq + idxComp - 1) / idxComp

	layers := make([]q4Layer, tc.NumHiddenLayers)
	for l := 0; l < tc.NumHiddenLayers; l++ {
		lp := fmt.Sprintf("%slayers.%d.", prefix, l)
		layer := q4Layer{
			isLinear: tc.LayerTypes[l] == "linear_attention",
		}

		// Optional PLE layer (ple_layer_ids is 1-based)
		if pleLayerSet[l+1] {
			ple, err := loadQ4PLE(store, lp+"ple.", tc, foldOne)
			if err != nil {
				return nil, fmt.Errorf("layer %d PLE: %w", l, err)
			}
			layer.ple = ple
		}

		layer.attnHC, err = loadQ4GatedResidual(store, lp+"attn_hyper_connection.", foldOne, true)
		if err != nil {
			return nil, fmt.Errorf("layer %d attn_hc: %w", l, err)
		}

		if layer.isLinear {
			la, err := loadQ4LinearAttn(store, lp+"linear_attn.", tc, convDim)
			if err != nil {
				return nil, fmt.Errorf("layer %d linear_attn: %w", l, err)
			}
			layer.linAttn = la
		} else {
			fa, err := loadQ4FullAttn(store, lp+"self_attn.", tc, foldOne, maxSeq, kvDim, maxBlocks)
			if err != nil {
				return nil, fmt.Errorf("layer %d self_attn: %w", l, err)
			}
			layer.fullAttn = fa
		}

		layer.mlpHC, err = loadQ4GatedResidual(store, lp+"mlp_hyper_connection.", foldOne, true)
		if err != nil {
			return nil, fmt.Errorf("layer %d mlp_hc: %w", l, err)
		}

		layer.mlp, err = loadQ4SparseMoE(store, lp+"mlp.")
		if err != nil {
			return nil, fmt.Errorf("layer %d mlp: %w", l, err)
		}

		layers[l] = layer
	}

	// Precompute RoPE cos/sin table for rotaryDim
	halfRot := rotaryDim / 2
	ropeCos := make([]float32, maxSeq*halfRot)
	ropeSin := make([]float32, maxSeq*halfRot)
	invFreq := make([]float64, halfRot)
	for i := 0; i < halfRot; i++ {
		invFreq[i] = 1.0 / stdmath.Pow(float64(ropeTheta), float64(2*i)/float64(rotaryDim))
	}
	for pos := 0; pos < maxSeq; pos++ {
		base := pos * halfRot
		for i := 0; i < halfRot; i++ {
			angle := float64(pos) * invFreq[i]
			ropeCos[base+i] = float32(stdmath.Cos(angle))
			ropeSin[base+i] = float32(stdmath.Sin(angle))
		}
	}

	rt := &qwen4Runtime{
		store:         store,
		cfg:           tc,
		pool:          newQ4Pool(numThreads),
		maxSeq:        maxSeq,
		rotaryDim:     rotaryDim,
		eps:           float32(tc.RMSNormEps),
		gateIsSigm:    tc.OutputGateType == "sigmoid",
		embed:         embed,
		lmHead:        lmHead,
		finalMixer:    finalMixer,
		layers:        layers,
		ropeCos:       ropeCos,
		ropeSin:       ropeSin,
		h:             make([]float32, hcDim),
		hcNormed:      make([]float32, hcDim),
		hcDown:        make([]float32, tc.HCLowrank),
		hcUp:          make([]float32, hcDim),
		hcInject:      make([]float32, hc),
		x:             make([]float32, d),
		blockOut:      make([]float32, d),
		logits:        make([]float32, tc.VocabSize),
		qkvBuf:        make([]float32, convDim),
		convOutBuf:    make([]float32, convDim),
		zBuf:          make([]float32, valDim),
		aBuf:          make([]float32, tc.LinearNumValueHeads),
		bBuf:          make([]float32, tc.LinearNumValueHeads),
		ssmYBuf:       make([]float32, valDim),
		qGateBuf:      make([]float32, tc.NumAttentionHeads*tc.HeadDim*2),
		qBuf:          make([]float32, tc.NumAttentionHeads*tc.HeadDim),
		gateBuf:       make([]float32, tc.NumAttentionHeads*tc.HeadDim),
		kBuf:          make([]float32, kvDim),
		vBuf:          make([]float32, kvDim),
		attnOutBuf:    make([]float32, tc.NumAttentionHeads*tc.HeadDim),
		attnScores:    make([]float32, maxSeq),
		idxQBuf:       make([]float32, tc.IndexerNHeads*tc.IndexerHeadDim),
		idxKBuf:       make([]float32, tc.IndexerHeadDim),
		idxPoolBuf:    make([]float32, tc.IndexerHeadDim),
		idxBlockScore: make([]float32, maxBlocks),
		idxSelPos:     make([]int, tc.IndexerBudget+idxComp),
		routerBuf:     make([]float32, tc.NumExperts),
		expGUBuf:      make([]float32, 2*tc.MoeIntermediateSize),
		expActBuf:     make([]float32, tc.MoeIntermediateSize),
		expOutBuf:     make([]float32, d),
		shGateBuf:     make([]float32, tc.SharedExpertIntermediateSize),
		shUpBuf:       make([]float32, tc.SharedExpertIntermediateSize),
		shOutBuf:      make([]float32, d),
		pleEmbBuf:     make([]float32, tc.PLEEmbedDim),
		pleKeyBuf:     make([]float32, hcDim),
		pleValBuf:     make([]float32, d),
		pleQueryBuf:   make([]float32, hcDim),
		pleGatedBuf:   make([]float32, hcDim),
		pleConvInBuf:  make([]float32, hcDim),
	}
	rt.ResetState()
	return rt, nil
}

func loadQ4GatedResidual(store *safetensors.Store, p string, foldOne, useCombine bool) (q4GatedResidual, error) {
	hcNorm, err := loadF32Slice(store, p+"hc_norm.weight", foldOne)
	if err != nil {
		return q4GatedResidual{}, err
	}
	down, err := loadQ4Linear(store, p+"input_mix_weight_down.weight")
	if err != nil {
		return q4GatedResidual{}, err
	}
	up, err := loadQ4Linear(store, p+"input_mix_weight_up.weight")
	if err != nil {
		return q4GatedResidual{}, err
	}
	gr := q4GatedResidual{
		hcNorm:     hcNorm,
		downProj:   down,
		upProj:     up,
		useCombine: useCombine,
	}
	if useCombine {
		inj, err := loadQ4Linear(store, p+"block_inject_weight.weight")
		if err != nil {
			return q4GatedResidual{}, err
		}
		gr.injectProj = inj
	}
	return gr, nil
}

func loadQ4LinearAttn(store *safetensors.Store, p string, tc qwen4TextConfig, convDim int) (*q4LinearAttn, error) {
	inQKV, err := loadQ4Linear(store, p+"in_proj_qkv.weight")
	if err != nil {
		return nil, err
	}
	inZ, err := loadQ4Linear(store, p+"in_proj_z.weight")
	if err != nil {
		return nil, err
	}
	inA, err := loadQ4Linear(store, p+"in_proj_a.weight")
	if err != nil {
		return nil, err
	}
	inB, err := loadQ4Linear(store, p+"in_proj_b.weight")
	if err != nil {
		return nil, err
	}
	convW, err := loadF32Slice(store, p+"conv1d.weight", false)
	if err != nil {
		return nil, err
	}
	aLog, err := loadF32Slice(store, p+"A_log", false)
	if err != nil {
		return nil, err
	}
	dtBias, err := loadF32Slice(store, p+"dt_bias", false)
	if err != nil {
		return nil, err
	}
	// Note: linear_attn.norm.weight is NOT 1+w folded!
	normW, err := loadF32Slice(store, p+"norm.weight", false)
	if err != nil {
		return nil, err
	}
	outProj, err := loadQ4Linear(store, p+"out_proj.weight")
	if err != nil {
		return nil, err
	}

	kLen := tc.LinearConvKernelDim - 1
	if kLen < 1 {
		kLen = 3
	}
	return &q4LinearAttn{
		inProjQKV: inQKV,
		inProjZ:   inZ,
		inProjA:   inA,
		inProjB:   inB,
		convW:     convW,
		aLog:      aLog,
		dtBias:    dtBias,
		normW:     normW,
		outProj:   outProj,
		convState: make([]float32, kLen*convDim),
		ssmState:  make([]float32, tc.LinearNumValueHeads*tc.LinearValueHeadDim*tc.LinearKeyHeadDim),
	}, nil
}

func loadQ4FullAttn(store *safetensors.Store, p string, tc qwen4TextConfig, foldOne bool, maxSeq, kvDim, maxBlocks int) (*q4FullAttn, error) {
	qProj, err := loadQ4Linear(store, p+"q_proj.weight")
	if err != nil {
		return nil, err
	}
	kProj, err := loadQ4Linear(store, p+"k_proj.weight")
	if err != nil {
		return nil, err
	}
	vProj, err := loadQ4Linear(store, p+"v_proj.weight")
	if err != nil {
		return nil, err
	}
	oProj, err := loadQ4Linear(store, p+"o_proj.weight")
	if err != nil {
		return nil, err
	}
	qNorm, err := loadF32Slice(store, p+"q_norm.weight", foldOne)
	if err != nil {
		return nil, err
	}
	kNorm, err := loadF32Slice(store, p+"k_norm.weight", foldOne)
	if err != nil {
		return nil, err
	}
	idxQK, err := loadQ4Linear(store, p+"indexer.index_qk_proj.weight")
	if err != nil {
		return nil, err
	}
	idxQNorm, err := loadF32Slice(store, p+"indexer.q_layernorm.weight", foldOne)
	if err != nil {
		return nil, err
	}
	idxKNorm, err := loadF32Slice(store, p+"indexer.k_layernorm.weight", foldOne)
	if err != nil {
		return nil, err
	}

	return &q4FullAttn{
		qProj:       qProj,
		kProj:       kProj,
		vProj:       vProj,
		oProj:       oProj,
		qNorm:       qNorm,
		kNorm:       kNorm,
		indexQKProj: idxQK,
		idxQNorm:    idxQNorm,
		idxKNorm:    idxKNorm,
		kCache:      make([]float32, maxSeq*kvDim),
		vCache:      make([]float32, maxSeq*kvDim),
		idxRawK:     make([]float32, maxSeq*tc.IndexerHeadDim),
		idxBlockK:   make([]float32, maxBlocks*tc.IndexerHeadDim),
	}, nil
}

func loadQ4SparseMoE(store *safetensors.Store, p string) (q4SparseMoE, error) {
	gate, err := loadQ4Linear(store, p+"gate.weight")
	if err != nil {
		return q4SparseMoE{}, err
	}
	expGU, err := loadQ4ExpertLinear(store, p+"experts.gate_up_proj.weight")
	if err != nil {
		return q4SparseMoE{}, err
	}
	expDown, err := loadQ4ExpertLinear(store, p+"experts.down_proj.weight")
	if err != nil {
		return q4SparseMoE{}, err
	}
	shGate, err := loadQ4Linear(store, p+"shared_expert.gate_proj.weight")
	if err != nil {
		return q4SparseMoE{}, err
	}
	shUp, err := loadQ4Linear(store, p+"shared_expert.up_proj.weight")
	if err != nil {
		return q4SparseMoE{}, err
	}
	shDown, err := loadQ4Linear(store, p+"shared_expert.down_proj.weight")
	if err != nil {
		return q4SparseMoE{}, err
	}
	shExpGate, err := loadF32Slice(store, p+"shared_expert_gate.weight", false)
	if err != nil {
		return q4SparseMoE{}, err
	}
	return q4SparseMoE{
		gate:             gate,
		expertsGateUp:    expGU,
		expertsDown:      expDown,
		sharedGate:       shGate,
		sharedUp:         shUp,
		sharedDown:       shDown,
		sharedExpertGate: shExpGate,
	}, nil
}

func loadQ4PLE(store *safetensors.Store, p string, tc qwen4TextConfig, foldOne bool) (*q4PLE, error) {
	mults, err := loadI64Slice(store, p+"ple_embedding.layer_multipliers")
	if err != nil {
		return nil, err
	}
	sizes, err := loadI64Slice(store, p+"ple_embedding.ngram_heads_vocab_sizes")
	if err != nil {
		return nil, err
	}
	offsets, err := loadI64Slice(store, p+"ple_embedding.ngram_heads_offsets")
	if err != nil {
		return nil, err
	}

	numParts := tc.SplitNgramParts
	if numParts <= 0 {
		numParts = 128
	}
	shards := make([]q4Linear, numParts)
	for i := 0; i < numParts; i++ {
		name := fmt.Sprintf("%sple_embedding.ngram_embedding.shard_%d.weight", p, i)
		sh, err := loadQ4Linear(store, name)
		if err != nil {
			return nil, fmt.Errorf("ple shard %d: %w", i, err)
		}
		shards[i] = sh
	}

	keyProj, err := loadQ4Linear(store, p+"key_proj.weight")
	if err != nil {
		return nil, err
	}
	valProj, err := loadQ4Linear(store, p+"value_proj.weight")
	if err != nil {
		return nil, err
	}
	normKey, err := loadF32Slice(store, p+"norm_key.weight", foldOne)
	if err != nil {
		return nil, err
	}
	normQuery, err := loadF32Slice(store, p+"norm_query.weight", foldOne)
	if err != nil {
		return nil, err
	}
	normConv, err := loadF32Slice(store, p+"norm_conv.weight", foldOne)
	if err != nil {
		return nil, err
	}
	convW, err := loadF32Slice(store, p+"conv1d.weight", false)
	if err != nil {
		return nil, err
	}

	ngramHeads := (tc.NgramSize - 1) * tc.HeadsPerNgram
	headDim := tc.PLEEmbedDim / ngramHeads
	convK := tc.PLEConvKernelSize
	dilation := tc.NgramSize
	stateLen := (convK - 1) * dilation
	hcDim := tc.HCCount * tc.HiddenSize

	return &q4PLE{
		mults:        mults,
		sizes:        sizes,
		offsets:      offsets,
		shards:       shards,
		rowsPerShard: int64(shards[0].Rows),
		headDim:      headDim,
		ngramSize:    tc.NgramSize,
		headsPerNgr:  tc.HeadsPerNgram,
		eosTokenID:   int64(tc.primaryEOS()),
		keyProj:      keyProj,
		valueProj:    valProj,
		normKey:      normKey,
		normQuery:    normQuery,
		normConv:     normConv,
		convW:        convW,
		convK:        convK,
		dilation:     dilation,
		stateLen:     stateLen,
		prevTokens:   make([]int64, tc.NgramSize-1),
		convState:    make([]float32, stateLen*hcDim),
	}, nil
}

// ResetState clears all KV caches, GatedDeltaNet recurrent states, and PLE n-gram/conv states.
func (rt *qwen4Runtime) ResetState() {
	if rt.gpu != nil {
		metal.ResetQwen4State()
	}
	for i := range rt.layers {
		l := &rt.layers[i]
		if l.ple != nil {
			for j := range l.ple.prevTokens {
				l.ple.prevTokens[j] = l.ple.eosTokenID
			}
			clear(l.ple.convState)
			l.ple.convHead = 0
		}
		if l.linAttn != nil {
			clear(l.linAttn.convState)
			l.linAttn.convHead = 0
			clear(l.linAttn.ssmState)
		}
		if l.fullAttn != nil {
			clear(l.fullAttn.kCache)
			clear(l.fullAttn.vCache)
			clear(l.fullAttn.idxRawK)
			clear(l.fullAttn.idxBlockK)
		}
	}
}

func (rt *qwen4Runtime) Close() error {
	if rt == nil {
		return nil
	}
	rt.closeMetal()
	if rt.pool != nil {
		rt.pool.Close()
		rt.pool = nil
	}
	if rt.store != nil {
		err := rt.store.Close()
		rt.store = nil
		return err
	}
	return nil
}

func q4Sigmoid(x float32) float32 {
	return float32(1.0 / (1.0 + stdmath.Exp(float64(-x))))
}

func q4SiLU(x float32) float32 {
	return x * q4Sigmoid(x)
}

func q4Softplus(x float32) float32 {
	if x > 20.0 {
		return x
	}
	if x < -20.0 {
		return float32(stdmath.Exp(float64(x)))
	}
	return float32(stdmath.Log1p(stdmath.Exp(float64(x))))
}

// q4GroupedRMSNorm applies RMSNorm independently to each group of size groupSize, then scales by weight.
func q4GroupedRMSNorm(dst, src, weight []float32, groupSize int, eps float32) {
	n := len(src)
	for off := 0; off < n; off += groupSize {
		var ss float32
		s := src[off : off+groupSize]
		for _, v := range s {
			ss += v * v
		}
		inv := float32(1.0 / stdmath.Sqrt(float64(ss/float32(groupSize)+eps)))
		d := dst[off : off+groupSize]
		w := weight[off : off+groupSize]
		for j := 0; j < groupSize; j++ {
			d[j] = s[j] * inv * w[j]
		}
	}
}

func q4RMSNormInPlace(x, weight []float32, eps float32) {
	var ss float32
	for _, v := range x {
		ss += v * v
	}
	inv := float32(1.0 / stdmath.Sqrt(float64(ss/float32(len(x))+eps)))
	for i := range x {
		x[i] = x[i] * inv * weight[i]
	}
}

func (rt *qwen4Runtime) applyRoPE(vec []float32, pos int) {
	half := rt.rotaryDim / 2
	base := pos * half
	cos := rt.ropeCos[base : base+half]
	sin := rt.ropeSin[base : base+half]
	for i := 0; i < half; i++ {
		x0 := vec[i]
		x1 := vec[i+half]
		c := cos[i]
		s := sin[i]
		vec[i] = x0*c - x1*s
		vec[i+half] = x0*s + x1*c
	}
}

func (rt *qwen4Runtime) matVec(m *q4Linear, dst, x []float32) {
	if rt.gpu != nil && rt.gpuMatVec(m, dst, x) {
		return
	}
	m.MatVec(dst, x, rt.pool)
}

func (rt *qwen4Runtime) runGatedResidual(gr *q4GatedResidual) {
	d := rt.cfg.HiddenSize
	hc := rt.cfg.HCCount
	invHC := float32(1.0) / float32(hc)

	q4GroupedRMSNorm(rt.hcNormed, rt.h, gr.hcNorm, d, rt.eps)
	rt.matVec(&gr.downProj, rt.hcDown, rt.hcNormed)
	for i := range rt.hcDown {
		rt.hcDown[i] = q4SiLU(rt.hcDown[i] * invHC)
	}
	rt.matVec(&gr.upProj, rt.hcUp, rt.hcDown)

	for j := 0; j < d; j++ {
		var sum float32
		for c := 0; c < hc; c++ {
			idx := c*d + j
			sum += q4Sigmoid(rt.hcUp[idx]) * rt.hcNormed[idx]
		}
		rt.x[j] = sum * invHC
	}

	if gr.useCombine {
		rt.matVec(&gr.injectProj, rt.hcInject, rt.hcNormed)
		for c := 0; c < hc; c++ {
			rt.hcInject[c] = 2.0 * q4Sigmoid(rt.hcInject[c]*invHC)
		}
	}
}

func (rt *qwen4Runtime) injectResidual(out []float32) {
	d := rt.cfg.HiddenSize
	hc := rt.cfg.HCCount
	for c := 0; c < hc; c++ {
		inj := rt.hcInject[c]
		dst := rt.h[c*d : (c+1)*d]
		for j := 0; j < d; j++ {
			dst[j] += out[j] * inj
		}
	}
}

func (rt *qwen4Runtime) runPLE(ple *q4PLE, token int) {
	d := rt.cfg.HiddenSize
	hc := rt.cfg.HCCount
	hcDim := hc * d
	eos := ple.eosTokenID

	// Build [t0, t1, t2, ...] matching HF _shift_right_ignore_eos
	t0 := int64(token)
	var toks [4]int64
	toks[0] = t0
	if ple.ngramSize > 1 {
		toks[1] = ple.prevTokens[len(ple.prevTokens)-1]
	}
	for s := 2; s < ple.ngramSize; s++ {
		older := ple.prevTokens[len(ple.prevTokens)-s]
		if toks[s-1] == eos {
			toks[s] = eos
		} else {
			toks[s] = older
		}
	}
	// Advance token history buffer
	for i := 0; i < len(ple.prevTokens)-1; i++ {
		ple.prevTokens[i] = ple.prevTokens[i+1]
	}
	if len(ple.prevTokens) > 0 {
		ple.prevTokens[len(ple.prevTokens)-1] = t0
	}

	// Hash n-grams and look up 16 NVFP4 embedding heads directly from mmap'd shards
	mixed := toks[0] * ple.mults[0]
	for s := 1; s < ple.ngramSize; s++ {
		mixed ^= toks[s] * ple.mults[s]
		lo := (s - 1) * ple.headsPerNgr
		for h := 0; h < ple.headsPerNgr; h++ {
			headIdx := lo + h
			row := mixed % ple.sizes[headIdx]
			if row < 0 {
				row += ple.sizes[headIdx]
			}
			globalRow := ple.offsets[headIdx] + row
			shardIdx := int(globalRow / ple.rowsPerShard)
			localRow := int(globalRow % ple.rowsPerShard)
			dst := rt.pleEmbBuf[headIdx*ple.headDim : (headIdx+1)*ple.headDim]
			ple.shards[shardIdx].DequantRow(dst, localRow)
		}
	}

	// Key, Value, Query
	rt.matVec(&ple.keyProj, rt.pleKeyBuf, rt.pleEmbBuf)
	q4GroupedRMSNorm(rt.pleKeyBuf, rt.pleKeyBuf, ple.normKey, d, rt.eps)
	rt.matVec(&ple.valueProj, rt.pleValBuf, rt.pleEmbBuf)
	q4GroupedRMSNorm(rt.pleQueryBuf, rt.h, ple.normQuery, d, rt.eps)

	// Per-stream gated value injection
	invSqrtD := float32(1.0 / stdmath.Sqrt(float64(d)))
	for c := 0; c < hc; c++ {
		base := c * d
		var dot float32
		for j := 0; j < d; j++ {
			dot += rt.pleKeyBuf[base+j] * rt.pleQueryBuf[base+j]
		}
		dot *= invSqrtD
		var g float32
		if dot > 0 {
			mag := dot
			if mag < 1e-6 {
				mag = 1e-6
			}
			g = float32(stdmath.Sqrt(float64(mag)))
		} else if dot < 0 {
			mag := -dot
			if mag < 1e-6 {
				mag = 1e-6
			}
			g = -float32(stdmath.Sqrt(float64(mag)))
		}
		sg := q4Sigmoid(g)
		dst := rt.pleGatedBuf[base : base+d]
		for j := 0; j < d; j++ {
			dst[j] = sg * rt.pleValBuf[j]
		}
	}

	// Norm + dilated depthwise conv1d (kernel=4, dilation=3, stateLen=9)
	q4GroupedRMSNorm(rt.pleConvInBuf, rt.pleGatedBuf, ple.normConv, d, rt.eps)

	stateLen := ple.stateLen
	head := ple.convHead // points to oldest slot (t - stateLen)
	s0 := ple.convState[((head+0)%stateLen)*hcDim:]
	s1 := ple.convState[((head+ple.dilation)%stateLen)*hcDim:]
	s2 := ple.convState[((head+2*ple.dilation)%stateLen)*hcDim:]
	convW := ple.convW
	convIn := rt.pleConvInBuf
	gated := rt.pleGatedBuf

	for ch := 0; ch < hcDim; ch++ {
		w := convW[ch*4 : ch*4+4]
		acc := w[0]*s0[ch] + w[1]*s1[ch] + w[2]*s2[ch] + w[3]*convIn[ch]
		rt.h[ch] += gated[ch] + q4SiLU(acc)
	}

	// Overwrite oldest slot with convIn and advance ring buffer head
	copy(ple.convState[head*hcDim:(head+1)*hcDim], convIn)
	ple.convHead = (head + 1) % stateLen
}

func (rt *qwen4Runtime) runLinearAttn(la *q4LinearAttn) {
	tc := &rt.cfg
	nK := tc.LinearNumKeyHeads
	nV := tc.LinearNumValueHeads
	dK := tc.LinearKeyHeadDim
	dV := tc.LinearValueHeadDim
	keyDim := nK * dK
	convDim := keyDim*2 + nV*dV
	kState := tc.LinearConvKernelDim - 1

	rt.matVec(&la.inProjQKV, rt.qkvBuf, rt.x)
	rt.matVec(&la.inProjZ, rt.zBuf, rt.x)
	rt.matVec(&la.inProjA, rt.aBuf, rt.x)
	rt.matVec(&la.inProjB, rt.bBuf, rt.x)

	// Depthwise Conv1d (kernel=4, stateLen=3) + SiLU
	head := la.convHead
	s0 := la.convState[((head+0)%kState)*convDim:]
	s1 := la.convState[((head+1)%kState)*convDim:]
	s2 := la.convState[((head+2)%kState)*convDim:]
	convW := la.convW
	qkv := rt.qkvBuf
	convOut := rt.convOutBuf
	for ch := 0; ch < convDim; ch++ {
		w := convW[ch*4 : ch*4+4]
		acc := w[0]*s0[ch] + w[1]*s1[ch] + w[2]*s2[ch] + w[3]*qkv[ch]
		convOut[ch] = q4SiLU(acc)
	}
	copy(la.convState[head*convDim:(head+1)*convDim], qkv)
	la.convHead = (head + 1) % kState

	qAll := convOut[0:keyDim]
	kAll := convOut[keyDim : 2*keyDim]
	vAll := convOut[2*keyDim : convDim]

	// L2-normalize q & k, fold dK^-0.5 readout scale into q (matches mlx_lm normalize_qk)
	invSqrtDK := float32(1.0 / stdmath.Sqrt(float64(dK)))
	const qkEps = float32(1e-6)
	for hk := 0; hk < nK; hk++ {
		qh := qAll[hk*dK : (hk+1)*dK]
		kh := kAll[hk*dK : (hk+1)*dK]
		var sq, sk float32
		for i := 0; i < dK; i++ {
			sq += qh[i] * qh[i]
			sk += kh[i] * kh[i]
		}
		qScale := invSqrtDK / float32(stdmath.Sqrt(float64(sq+qkEps)))
		kScale := float32(1.0 / stdmath.Sqrt(float64(sk+qkEps)))
		for i := 0; i < dK; i++ {
			qh[i] *= qScale
			kh[i] *= kScale
		}
	}

	// Gated Delta Rule recurrence across nV=32 heads (parallelized across heads)
	repeatFactor := nV / nK
	yAll := rt.ssmYBuf
	zAll := rt.zBuf
	normW := la.normW
	eps := rt.eps
	gateSigm := rt.gateIsSigm

	runHead := func(hv int) {
		hk := hv / repeatFactor
		qh := qAll[hk*dK : (hk+1)*dK]
		kh := kAll[hk*dK : (hk+1)*dK]
		vh := vAll[hv*dV : (hv+1)*dV]
		yh := yAll[hv*dV : (hv+1)*dV]
		zh := zAll[hv*dV : (hv+1)*dV]

		sp := q4Softplus(rt.aBuf[hv] + la.dtBias[hv])
		decay := float32(stdmath.Exp(-stdmath.Exp(float64(la.aLog[hv])) * float64(sp)))
		beta := q4Sigmoid(rt.bBuf[hv])

		state := la.ssmState[hv*dV*dK : (hv+1)*dV*dK]
		var ss float32
		for r := 0; r < dV; r++ {
			row := state[r*dK : (r+1)*dK]
			var kvMem float32
			for c := 0; c < dK; c++ {
				v := row[c] * decay
				row[c] = v
				kvMem += v * kh[c]
			}
			delta := (vh[r] - kvMem) * beta
			var yVal float32
			for c := 0; c < dK; c++ {
				v := row[c] + delta*kh[c]
				row[c] = v
				yVal += v * qh[c]
			}
			yh[r] = yVal
			ss += yVal * yVal
		}

		// RMSNormGated (normW is raw weight, NOT 1+w)
		inv := float32(1.0 / stdmath.Sqrt(float64(ss/float32(dV)+eps)))
		if gateSigm {
			for r := 0; r < dV; r++ {
				yh[r] = (yh[r] * inv * normW[r]) * q4Sigmoid(zh[r])
			}
		} else {
			for r := 0; r < dV; r++ {
				yh[r] = (yh[r] * inv * normW[r]) * q4SiLU(zh[r])
			}
		}
	}

	if rt.pool != nil && rt.pool.workers > 1 {
		rt.pool.parallelFor(nV, func(s, e int) {
			for hv := s; hv < e; hv++ {
				runHead(hv)
			}
		})
	} else {
		for hv := 0; hv < nV; hv++ {
			runHead(hv)
		}
	}

	rt.matVec(&la.outProj, rt.blockOut, yAll)
}

func (rt *qwen4Runtime) runFullAttn(fa *q4FullAttn, pos int) {
	tc := &rt.cfg
	nHeads := tc.NumAttentionHeads
	nKV := tc.NumKeyValueHeads
	headDim := tc.HeadDim
	kvDim := nKV * headDim
	kvMul := nHeads / nKV
	scale := float32(1.0 / stdmath.Sqrt(float64(headDim)))

	rt.matVec(&fa.qProj, rt.qGateBuf, rt.x)
	rt.matVec(&fa.kProj, rt.kBuf, rt.x)
	rt.matVec(&fa.vProj, rt.vBuf, rt.x)

	// Split q_proj [nHeads, 2*headDim] into q and gate, apply q_norm + partial RoPE
	for h := 0; h < nHeads; h++ {
		srcQ := rt.qGateBuf[h*2*headDim : h*2*headDim+headDim]
		srcG := rt.qGateBuf[h*2*headDim+headDim : (h+1)*2*headDim]
		dstQ := rt.qBuf[h*headDim : (h+1)*headDim]
		dstG := rt.gateBuf[h*headDim : (h+1)*headDim]
		copy(dstQ, srcQ)
		copy(dstG, srcG)
		q4RMSNormInPlace(dstQ, fa.qNorm, rt.eps)
		rt.applyRoPE(dstQ, pos)
	}
	for h := 0; h < nKV; h++ {
		kh := rt.kBuf[h*headDim : (h+1)*headDim]
		q4RMSNormInPlace(kh, fa.kNorm, rt.eps)
		rt.applyRoPE(kh, pos)
	}

	// Append K, V into cache
	copy(fa.kCache[pos*kvDim:(pos+1)*kvDim], rt.kBuf)
	copy(fa.vCache[pos*kvDim:(pos+1)*kvDim], rt.vBuf)

	// Update QSA Indexer raw key cache & block key cache
	idxD := tc.IndexerHeadDim
	idxH := tc.IndexerNHeads
	r := tc.IndexerCompressRatio
	if r <= 0 {
		r = 4
	}
	fa.indexQKProj.MatVecRange(rt.idxKBuf, rt.x, idxH*idxD, (idxH+1)*idxD, nil)
	copy(fa.idxRawK[pos*idxD:(pos+1)*idxD], rt.idxKBuf)
	if (pos+1)%r == 0 {
		blk := pos / r
		invR := float32(1.0) / float32(r)
		pooled := rt.idxPoolBuf
		for j := 0; j < idxD; j++ {
			var sum float32
			for t := blk * r; t < (blk+1)*r; t++ {
				sum += fa.idxRawK[t*idxD+j]
			}
			pooled[j] = sum * invR
		}
		q4RMSNormInPlace(pooled, fa.idxKNorm, rt.eps)
		rt.applyRoPE(pooled, blk*r)
		copy(fa.idxBlockK[blk*idxD:(blk+1)*idxD], pooled)
	}

	kvLen := pos + 1
	budget := tc.IndexerBudget

	if kvLen <= budget || budget <= 0 {
		// Exact causal GQA over all positions [0..pos]
		for h := 0; h < nHeads; h++ {
			qh := rt.qBuf[h*headDim : (h+1)*headDim]
			kvh := h / kvMul
			scores := rt.attnScores[:kvLen]
			maxScore := float32(-stdmath.MaxFloat32)
			for t := 0; t < kvLen; t++ {
				kt := fa.kCache[t*kvDim+kvh*headDim : t*kvDim+(kvh+1)*headDim]
				var dot float32
				for j := 0; j < headDim; j++ {
					dot += qh[j] * kt[j]
				}
				sc := dot * scale
				scores[t] = sc
				if sc > maxScore {
					maxScore = sc
				}
			}
			var sumExp float32
			for t := 0; t < kvLen; t++ {
				e := float32(stdmath.Exp(float64(scores[t] - maxScore)))
				scores[t] = e
				sumExp += e
			}
			invSum := 1.0 / sumExp
			outH := rt.attnOutBuf[h*headDim : (h+1)*headDim]
			clear(outH)
			for t := 0; t < kvLen; t++ {
				w := scores[t] * invSum
				vt := fa.vCache[t*kvDim+kvh*headDim : t*kvDim+(kvh+1)*headDim]
				for j := 0; j < headDim; j++ {
					outH[j] += w * vt[j]
				}
			}
		}
	} else {
		// QSA sparse attention: score complete compressed blocks and pick top blockTopK + own partial block
		fa.indexQKProj.MatVecRange(rt.idxQBuf, rt.x, 0, idxH*idxD, nil)
		for ih := 0; ih < idxH; ih++ {
			iq := rt.idxQBuf[ih*idxD : (ih+1)*idxD]
			q4RMSNormInPlace(iq, fa.idxQNorm, rt.eps)
			rt.applyRoPE(iq, pos)
		}
		nComplete := kvLen / r
		invSqrtIdxD := float32(1.0 / stdmath.Sqrt(float64(idxD)))
		for b := 0; b < nComplete; b++ {
			kb := fa.idxBlockK[b*idxD : (b+1)*idxD]
			var s float32
			for ih := 0; ih < idxH; ih++ {
				iq := rt.idxQBuf[ih*idxD : (ih+1)*idxD]
				var dot float32
				for j := 0; j < idxD; j++ {
					dot += iq[j] * kb[j]
				}
				if dot > 0 {
					s += dot
				}
			}
			rt.idxBlockScore[b] = s * invSqrtIdxD
		}
		blockTopK := budget / r
		if blockTopK > nComplete {
			blockTopK = nComplete
		}
		blkIdx := make([]int, nComplete)
		for b := 0; b < nComplete; b++ {
			blkIdx[b] = b
		}
		sort.Slice(blkIdx, func(i, j int) bool {
			return rt.idxBlockScore[blkIdx[i]] > rt.idxBlockScore[blkIdx[j]]
		})
		sel := rt.idxSelPos[:0]
		for i := 0; i < blockTopK; i++ {
			b := blkIdx[i]
			for off := 0; off < r; off++ {
				sel = append(sel, b*r+off)
			}
		}
		for t := nComplete * r; t < kvLen; t++ {
			sel = append(sel, t)
		}
		nSel := len(sel)

		for h := 0; h < nHeads; h++ {
			qh := rt.qBuf[h*headDim : (h+1)*headDim]
			kvh := h / kvMul
			scores := rt.attnScores[:nSel]
			maxScore := float32(-stdmath.MaxFloat32)
			for si, t := range sel {
				kt := fa.kCache[t*kvDim+kvh*headDim : t*kvDim+(kvh+1)*headDim]
				var dot float32
				for j := 0; j < headDim; j++ {
					dot += qh[j] * kt[j]
				}
				sc := dot * scale
				scores[si] = sc
				if sc > maxScore {
					maxScore = sc
				}
			}
			var sumExp float32
			for si := 0; si < nSel; si++ {
				e := float32(stdmath.Exp(float64(scores[si] - maxScore)))
				scores[si] = e
				sumExp += e
			}
			invSum := 1.0 / sumExp
			outH := rt.attnOutBuf[h*headDim : (h+1)*headDim]
			clear(outH)
			for si, t := range sel {
				w := scores[si] * invSum
				vt := fa.vCache[t*kvDim+kvh*headDim : t*kvDim+(kvh+1)*headDim]
				for j := 0; j < headDim; j++ {
					outH[j] += w * vt[j]
				}
			}
		}
	}

	// Output gate: out * sigmoid(gate), then o_proj
	totalAttnDim := nHeads * headDim
	for i := 0; i < totalAttnDim; i++ {
		rt.attnOutBuf[i] *= q4Sigmoid(rt.gateBuf[i])
	}
	rt.matVec(&fa.oProj, rt.blockOut, rt.attnOutBuf)
}

func (rt *qwen4Runtime) runSparseMoE(moe *q4SparseMoE) {
	tc := &rt.cfg
	d := tc.HiddenSize
	topK := tc.NumExpertsPerTok
	moeInter := tc.MoeIntermediateSize
	shInter := tc.SharedExpertIntermediateSize

	// 1. Router logits [numExperts]
	rt.matVec(&moe.gate, rt.routerBuf, rt.x)

	// Select top-K experts (K=8 out of 256)
	var topIdx [16]int
	var topVal [16]float32
	for i := 0; i < topK; i++ {
		topIdx[i] = -1
		topVal[i] = float32(-stdmath.MaxFloat32)
	}
	for e, v := range rt.routerBuf {
		if v > topVal[topK-1] {
			pos := topK - 1
			for pos > 0 && v > topVal[pos-1] {
				topVal[pos] = topVal[pos-1]
				topIdx[pos] = topIdx[pos-1]
				pos--
			}
			topVal[pos] = v
			topIdx[pos] = e
		}
	}

	// Renormalized softmax over top-K logits
	maxLogit := topVal[0]
	var sumExp float32
	for i := 0; i < topK; i++ {
		topVal[i] = float32(stdmath.Exp(float64(topVal[i] - maxLogit)))
		sumExp += topVal[i]
	}
	invSum := 1.0 / sumExp
	for i := 0; i < topK; i++ {
		topVal[i] *= invSum
	}

	// 2. Active routed experts (Metal batched path if available, else CPU)
	clear(rt.blockOut)
	if rt.gpu != nil && rt.gpuSparseMoE(moe, topIdx[:topK], topVal[:topK], rt.blockOut, rt.x) {
		// GPU accumulated routed experts into rt.blockOut
	} else {
		for i := 0; i < topK; i++ {
			expGU := moe.expertsGateUp.Expert(topIdx[i])
			expDown := moe.expertsDown.Expert(topIdx[i])
			expGU.MatVec(rt.expGUBuf, rt.x, rt.pool)
			for j := 0; j < moeInter; j++ {
				rt.expActBuf[j] = q4SiLU(rt.expGUBuf[j]) * rt.expGUBuf[moeInter+j]
			}
			expDown.MatVec(rt.expOutBuf, rt.expActBuf, rt.pool)
			w := topVal[i]
			for j := 0; j < d; j++ {
				rt.blockOut[j] += w * rt.expOutBuf[j]
			}
		}
	}

	// 3. Shared expert + sigmoid(shared_expert_gate @ x)
	rt.matVec(&moe.sharedGate, rt.shGateBuf, rt.x)
	rt.matVec(&moe.sharedUp, rt.shUpBuf, rt.x)
	for j := 0; j < shInter; j++ {
		rt.shGateBuf[j] = q4SiLU(rt.shGateBuf[j]) * rt.shUpBuf[j]
	}
	rt.matVec(&moe.sharedDown, rt.shOutBuf, rt.shGateBuf)

	var gateDot float32
	for j := 0; j < d; j++ {
		gateDot += moe.sharedExpertGate[j] * rt.x[j]
	}
	shScale := q4Sigmoid(gateDot)
	for j := 0; j < d; j++ {
		rt.blockOut[j] += shScale * rt.shOutBuf[j]
	}
}

// Forward runs one full Qwen4 MoE forward pass for token at sequence position pos and returns logits.
func (rt *qwen4Runtime) Forward(token, pos int) []float32 {
	return rt.forward(token, pos, true)
}

// ForwardNoLogits advances recurrent/KV/PLE states for a prompt prefill token without computing LM head logits.
func (rt *qwen4Runtime) ForwardNoLogits(token, pos int) {
	rt.forward(token, pos, false)
}

// ForwardBatch prefills a slice of prompt tokens starting at startPos using batched Metal GEMMs when available.
func (rt *qwen4Runtime) ForwardBatch(tokens []int, startPos int) []float32 {
	n := len(tokens)
	if n == 0 {
		return nil
	}
	if n == 1 {
		return rt.Forward(tokens[0], startPos)
	}

	if rt.gpu != nil {
		d := rt.cfg.HiddenSize
		budget := rt.cfg.IndexerBudget
		const maxChunk = 64
		embs := make([]float32, maxChunk*d)
		var pleEmbs []float32
		if rt.gpu.pleLayer != nil {
			pleEmbs = make([]float32, maxChunk*d)
		}

		i := 0
		for i < n {
			pos := startPos + i
			rem := n - i
			chunk := rem
			if chunk > maxChunk {
				chunk = maxChunk
			}
			// Keep batched prefill within QSA causal budget; tail beyond budget uses exact single-token QSA
			if budget > 0 && pos+chunk > budget {
				if pos < budget {
					chunk = budget - pos
				} else {
					break
				}
			}
			if chunk < 2 {
				break
			}

			for t := 0; t < chunk; t++ {
				tok := tokens[i+t]
				if tok < 0 || tok >= rt.embed.Rows {
					tok = 0
				}
				rt.embed.DequantRow(embs[t*d:(t+1)*d], tok)
				if rt.gpu.pleLayer != nil {
					rt.lookupPLEEmbedding(rt.gpu.pleLayer, tok)
					copy(pleEmbs[t*d:(t+1)*d], rt.pleEmbBuf)
				}
			}

			isLast := (i + chunk) == n
			var outLogits []float32
			if isLast {
				outLogits = rt.logits
			}
			var pleSlice []float32
			if len(pleEmbs) > 0 {
				pleSlice = pleEmbs[:chunk*d]
			}
			if err := metal.PrefillQwen4Batch(rt.gpu.handle, embs[:chunk*d], pleSlice, pos, chunk, isLast, outLogits); err != nil {
				break
			}
			i += chunk
			if isLast {
				return rt.logits
			}
		}

		for ; i < n-1; i++ {
			rt.ForwardNoLogits(tokens[i], startPos+i)
		}
		return rt.Forward(tokens[n-1], startPos+n-1)
	}

	for i := 0; i < n-1; i++ {
		rt.ForwardNoLogits(tokens[i], startPos+i)
	}
	return rt.Forward(tokens[n-1], startPos+n-1)
}

// ForwardSample runs a forward pass and returns the greedy argmax token ID (GPU-resident when Metal is active).
func (rt *qwen4Runtime) ForwardSample(token, pos int) int {
	if pos < 0 {
		pos = 0
	}
	if pos >= rt.maxSeq {
		pos = rt.maxSeq - 1
	}
	if token < 0 || token >= rt.embed.Rows {
		token = 0
	}
	if rt.gpu != nil {
		rt.embed.DequantRow(rt.x, token)
		var pleEmb []float32
		if rt.gpu.pleLayer != nil {
			rt.lookupPLEEmbedding(rt.gpu.pleLayer, token)
			pleEmb = rt.pleEmbBuf
		}
		var outTok uint32
		if err := metal.ForwardQwen4(rt.gpu.handle, rt.x, pleEmb, pos, true, nil, &outTok); err == nil {
			return int(outTok)
		}
	}
	logits := rt.forward(token, pos, true)
	bestIdx := 0
	bestVal := logits[0]
	for i := 1; i < len(logits); i++ {
		if logits[i] > bestVal {
			bestVal = logits[i]
			bestIdx = i
		}
	}
	return bestIdx
}

func (rt *qwen4Runtime) forward(token, pos int, computeLogits bool) []float32 {
	if pos < 0 {
		pos = 0
	}
	if pos >= rt.maxSeq {
		pos = rt.maxSeq - 1
	}

	d := rt.cfg.HiddenSize
	hc := rt.cfg.HCCount

	// 1. Token embedding lookup
	if token < 0 || token >= rt.embed.Rows {
		token = 0
	}
	rt.embed.DequantRow(rt.x, token)

	// Fast path: 100% GPU-resident single command buffer across all 40 layers
	if rt.gpu != nil {
		var pleEmb []float32
		if rt.gpu.pleLayer != nil {
			rt.lookupPLEEmbedding(rt.gpu.pleLayer, token)
			pleEmb = rt.pleEmbBuf
		}
		var outLogits []float32
		if computeLogits {
			outLogits = rt.logits
		}
		if err := metal.ForwardQwen4(rt.gpu.handle, rt.x, pleEmb, pos, computeLogits, outLogits, nil); err == nil {
			return outLogits
		}
	}

	for c := 0; c < hc; c++ {
		copy(rt.h[c*d:(c+1)*d], rt.x)
	}

	// 2. 40 hybrid decoder layers
	for l := range rt.layers {
		layer := &rt.layers[l]
		if layer.ple != nil {
			rt.runPLE(layer.ple, token)
		}

		rt.runGatedResidual(&layer.attnHC)
		if layer.isLinear {
			rt.runLinearAttn(layer.linAttn)
		} else {
			rt.runFullAttn(layer.fullAttn, pos)
		}
		rt.injectResidual(rt.blockOut)

		rt.runGatedResidual(&layer.mlpHC)
		rt.runSparseMoE(&layer.mlp)
		rt.injectResidual(rt.blockOut)
	}

	if !computeLogits {
		return nil
	}

	// 3. Final hyper-connection mixer (no separate final RMSNorm)
	rt.runGatedResidual(&rt.finalMixer)

	// 4. LM Head logits
	rt.matVec(&rt.lmHead, rt.logits, rt.x)
	return rt.logits
}

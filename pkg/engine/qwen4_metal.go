package engine

import (
	"go-inference/pkg/metal"
	"unsafe"
)

type q4MetalState struct {
	handle    *metal.Qwen4ModelHandle
	blobs     map[uintptr]unsafe.Pointer // deduplicated zero-copy mmap blob MTLBuffers
	ownedBufs []unsafe.Pointer           // small copied f32 norm/conv/rope MTLBuffers
	pleLayer  *q4PLE
}

func (s *q4MetalState) wrapBlob(blob []byte) unsafe.Pointer {
	if len(blob) == 0 {
		return nil
	}
	ptr := unsafe.Pointer(&blob[0])
	key := uintptr(ptr)
	if buf, ok := s.blobs[key]; ok {
		return buf
	}
	buf := metal.WrapQwen4Blob(ptr, len(blob))
	if buf != nil {
		s.blobs[key] = buf
	}
	return buf
}

func (s *q4MetalState) wrapF32(data []float32) unsafe.Pointer {
	if len(data) == 0 {
		return nil
	}
	buf := metal.WrapQwen4Blob(unsafe.Pointer(&data[0]), len(data)*4)
	if buf != nil {
		s.ownedBufs = append(s.ownedBufs, buf)
	}
	return buf
}

func (s *q4MetalState) refLinear(m *q4Linear) (metal.Qwen4TensorRef, bool) {
	if m.Kind != q4MXFP8 && m.Kind != q4BF16 {
		return metal.Qwen4TensorRef{}, false
	}
	wBuf := s.wrapBlob(m.WBlob)
	if wBuf == nil {
		return metal.Qwen4TensorRef{}, false
	}
	ref := metal.Qwen4TensorRef{
		WBuf: wBuf,
		WOff: m.WOffset,
		Kind: int(m.Kind),
		Rows: m.Rows,
		Cols: m.Cols,
	}
	if m.Kind == q4MXFP8 {
		sBuf := s.wrapBlob(m.ScaleBlob)
		if sBuf == nil {
			return metal.Qwen4TensorRef{}, false
		}
		ref.SBuf = sBuf
		ref.SOff = m.ScaleOffset
	}
	return ref, true
}

func (s *q4MetalState) refExpertLinear(e *q4ExpertLinear) (metal.Qwen4TensorRef, bool) {
	if e.Kind != q4NVFP4 {
		return metal.Qwen4TensorRef{}, false
	}
	wBuf := s.wrapBlob(e.WBlob)
	sBuf := s.wrapBlob(e.ScaleBlob)
	gsBuf := s.wrapBlob(e.GSBlob)
	if wBuf == nil || sBuf == nil || gsBuf == nil {
		return metal.Qwen4TensorRef{}, false
	}
	return metal.Qwen4TensorRef{
		WBuf:  wBuf,
		WOff:  e.WOffset,
		SBuf:  sBuf,
		SOff:  e.ScaleOffset,
		GSBuf: gsBuf,
		GSOff: e.GSOffset,
		Kind:  int(e.Kind),
		Rows:  e.Rows,
		Cols:  e.Cols,
	}, true
}

func (s *q4MetalState) buildHC(hc *q4GatedResidual) (metal.Qwen4HCWeights, bool) {
	down, ok1 := s.refLinear(&hc.downProj)
	up, ok2 := s.refLinear(&hc.upProj)
	if !ok1 || !ok2 {
		return metal.Qwen4HCWeights{}, false
	}
	out := metal.Qwen4HCWeights{
		HCNorm:     s.wrapF32(hc.hcNorm),
		DownProj:   down,
		UpProj:     up,
		UseCombine: hc.useCombine,
	}
	if hc.useCombine {
		inj, ok3 := s.refLinear(&hc.injectProj)
		if !ok3 {
			return metal.Qwen4HCWeights{}, false
		}
		out.InjectProj = inj
	}
	return out, true
}

func (rt *qwen4Runtime) initMetal() {
	if err := metal.InitQwen4(); err != nil || !metal.IsQwen4Available() {
		return
	}

	st := &q4MetalState{
		blobs: make(map[uintptr]unsafe.Pointer, 1024),
	}
	cleanup := func() {
		for _, b := range st.blobs {
			metal.ReleaseBuffer(b)
		}
		for _, b := range st.ownedBufs {
			metal.ReleaseBuffer(b)
		}
		if st.handle != nil {
			st.handle.Free()
		}
		metal.FreeQwen4State()
	}

	finalMixer, ok := st.buildHC(&rt.finalMixer)
	if !ok {
		cleanup()
		return
	}
	lmHead, ok := st.refLinear(&rt.lmHead)
	if !ok {
		cleanup()
		return
	}

	layers := make([]metal.Qwen4LayerWeights, len(rt.layers))
	linIdx := 0
	fullIdx := 0
	pleStateLen := 9

	for i := range rt.layers {
		src := &rt.layers[i]
		dst := &layers[i]
		dst.IsLinear = src.isLinear

		if src.ple != nil {
			kp, ok1 := st.refLinear(&src.ple.keyProj)
			vp, ok2 := st.refLinear(&src.ple.valueProj)
			if !ok1 || !ok2 {
				cleanup()
				return
			}
			dst.PLE = metal.Qwen4PLEWeights{
				Present:   true,
				KeyProj:   kp,
				ValueProj: vp,
				NormKey:   st.wrapF32(src.ple.normKey),
				NormQuery: st.wrapF32(src.ple.normQuery),
				NormConv:  st.wrapF32(src.ple.normConv),
				ConvW:     st.wrapF32(src.ple.convW),
				Dilation:  src.ple.dilation,
				StateLen:  src.ple.stateLen,
			}
			pleStateLen = src.ple.stateLen
			st.pleLayer = src.ple
		}

		var okHC bool
		dst.AttnHC, okHC = st.buildHC(&src.attnHC)
		if !okHC {
			cleanup()
			return
		}

		if src.isLinear {
			dst.StateIdx = linIdx
			linIdx++
			la := src.linAttn
			var ok1, ok2, ok3, ok4, ok5 bool
			dst.InProjQKV, ok1 = st.refLinear(&la.inProjQKV)
			dst.InProjZ, ok2 = st.refLinear(&la.inProjZ)
			dst.InProjA, ok3 = st.refLinear(&la.inProjA)
			dst.InProjB, ok4 = st.refLinear(&la.inProjB)
			dst.LinOutProj, ok5 = st.refLinear(&la.outProj)
			if !ok1 || !ok2 || !ok3 || !ok4 || !ok5 {
				cleanup()
				return
			}
			dst.ConvW = st.wrapF32(la.convW)
			dst.ALog = st.wrapF32(la.aLog)
			dst.DTBias = st.wrapF32(la.dtBias)
			dst.LinNormW = st.wrapF32(la.normW)
		} else {
			dst.StateIdx = fullIdx
			fullIdx++
			fa := src.fullAttn
			var ok1, ok2, ok3, ok4, ok5 bool
			dst.QProj, ok1 = st.refLinear(&fa.qProj)
			dst.KProj, ok2 = st.refLinear(&fa.kProj)
			dst.VProj, ok3 = st.refLinear(&fa.vProj)
			dst.OProj, ok4 = st.refLinear(&fa.oProj)
			dst.IdxQKProj, ok5 = st.refLinear(&fa.indexQKProj)
			if !ok1 || !ok2 || !ok3 || !ok4 || !ok5 {
				cleanup()
				return
			}
			dst.QNorm = st.wrapF32(fa.qNorm)
			dst.KNorm = st.wrapF32(fa.kNorm)
			dst.IdxQNorm = st.wrapF32(fa.idxQNorm)
			dst.IdxKNorm = st.wrapF32(fa.idxKNorm)
		}

		dst.MLPHC, okHC = st.buildHC(&src.mlpHC)
		if !okHC {
			cleanup()
			return
		}
		var okG, okEU, okED, okSG, okSU, okSD bool
		dst.MoEGate, okG = st.refLinear(&src.mlp.gate)
		dst.MoEExpertsGateUp, okEU = st.refExpertLinear(&src.mlp.expertsGateUp)
		dst.MoEExpertsDown, okED = st.refExpertLinear(&src.mlp.expertsDown)
		dst.SharedGate, okSG = st.refLinear(&src.mlp.sharedGate)
		dst.SharedUp, okSU = st.refLinear(&src.mlp.sharedUp)
		dst.SharedDown, okSD = st.refLinear(&src.mlp.sharedDown)
		if !okG || !okEU || !okED || !okSG || !okSU || !okSD {
			cleanup()
			return
		}
		dst.SharedExpertGate = st.wrapF32(src.mlp.sharedExpertGate)
	}

	tc := rt.cfg
	idxComp := tc.IndexerCompressRatio
	if idxComp <= 0 {
		idxComp = 4
	}
	mCfg := metal.Qwen4ModelConfig{
		NumLayers:     len(rt.layers),
		NumLinLayers:  linIdx,
		NumFullLayers: fullIdx,
		Dim:           tc.HiddenSize,
		HCCount:       tc.HCCount,
		HCLowrank:     tc.HCLowrank,
		MoEInter:      tc.MoeIntermediateSize,
		SharedInter:   tc.SharedExpertIntermediateSize,
		NumExperts:    tc.NumExperts,
		TopK:          tc.NumExpertsPerTok,
		LinNK:         tc.LinearNumKeyHeads,
		LinNV:         tc.LinearNumValueHeads,
		LinDK:         tc.LinearKeyHeadDim,
		LinDV:         tc.LinearValueHeadDim,
		LinConvK:      tc.LinearConvKernelDim,
		NHeads:        tc.NumAttentionHeads,
		NKVHeads:      tc.NumKeyValueHeads,
		HeadDim:       tc.HeadDim,
		RotaryDim:     rt.rotaryDim,
		IdxNHeads:     tc.IndexerNHeads,
		IdxHeadDim:    tc.IndexerHeadDim,
		IdxBudget:     tc.IndexerBudget,
		IdxCompress:   idxComp,
		VocabSize:     tc.VocabSize,
		MaxSeq:        rt.maxSeq,
		PLEStateLen:   pleStateLen,
		Eps:           rt.eps,
		GateIsSigmoid: rt.gateIsSigm,
		FinalMixer:    finalMixer,
		LMHead:        lmHead,
		RoPECOS:       st.wrapF32(rt.ropeCos),
		RoPESIN:       st.wrapF32(rt.ropeSin),
	}

	if err := metal.AllocQwen4State(mCfg); err != nil {
		cleanup()
		return
	}
	st.handle = metal.NewQwen4ModelHandle(mCfg, layers)
	if st.handle == nil {
		cleanup()
		return
	}
	rt.gpu = st
}

func (rt *qwen4Runtime) closeMetal() {
	if rt.gpu == nil {
		return
	}
	st := rt.gpu
	rt.gpu = nil
	if st.handle != nil {
		st.handle.Free()
		st.handle = nil
	}
	for _, b := range st.blobs {
		metal.ReleaseBuffer(b)
	}
	for _, b := range st.ownedBufs {
		metal.ReleaseBuffer(b)
	}
	metal.FreeQwen4State()
}

func (rt *qwen4Runtime) gpuMatVec(_ *q4Linear, _, _ []float32) bool {
	return false
}

func (rt *qwen4Runtime) gpuSparseMoE(_ *q4SparseMoE, _ []int, _ []float32, _, _ []float32) bool {
	return false
}

func (rt *qwen4Runtime) lookupPLEEmbedding(ple *q4PLE, token int) {
	eos := ple.eosTokenID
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
	for i := 0; i < len(ple.prevTokens)-1; i++ {
		ple.prevTokens[i] = ple.prevTokens[i+1]
	}
	if len(ple.prevTokens) > 0 {
		ple.prevTokens[len(ple.prevTokens)-1] = t0
	}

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
}

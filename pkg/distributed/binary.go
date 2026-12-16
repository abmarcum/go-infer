package distributed

import (
	"encoding/binary"
	"fmt"
	"io"
	"math"
)

const (
	// ContentTypeBinary is the MIME type for compact IEEE-754 little-endian tensor RPC framing.
	ContentTypeBinary = "application/octet-stream"
	// ContentTypeJSON is the MIME type for standard JSON RPC framing.
	ContentTypeJSON = "application/json"

	binaryMagic          = "GIB1"
	maxBinaryVectorElems = 4 * 1024 * 1024 // 4M float32s (16 MiB)
)

func putFloat32Slice(dst []byte, vals []float32) {
	for i, v := range vals {
		binary.LittleEndian.PutUint32(dst[i*4:], math.Float32bits(v))
	}
}

func readFloat32Slice(src []byte, count int) []float32 {
	out := make([]float32, count)
	for i := 0; i < count; i++ {
		out[i] = math.Float32frombits(binary.LittleEndian.Uint32(src[i*4:]))
	}
	return out
}

// EncodePipelineRequest encodes a PipelineStageRequest into compact little-endian binary format.
// Wire layout: [4B magic "GIB1"][4B token_id][4B pos][4B start_layer][4B end_layer][1B is_final][4B act_len][act_len*4B float32]
func EncodePipelineRequest(req *PipelineStageRequest) ([]byte, error) {
	if len(req.Activation) > maxBinaryVectorElems {
		return nil, fmt.Errorf("activation length %d exceeds binary limit %d", len(req.Activation), maxBinaryVectorElems)
	}
	buf := make([]byte, 25+len(req.Activation)*4)
	copy(buf[0:4], binaryMagic)
	binary.LittleEndian.PutUint32(buf[4:8], uint32(int32(req.TokenID)))
	binary.LittleEndian.PutUint32(buf[8:12], uint32(int32(req.Pos)))
	binary.LittleEndian.PutUint32(buf[12:16], uint32(int32(req.StartLayer)))
	binary.LittleEndian.PutUint32(buf[16:20], uint32(int32(req.EndLayer)))
	if req.IsFinal {
		buf[20] = 1
	}
	binary.LittleEndian.PutUint32(buf[21:25], uint32(len(req.Activation)))
	putFloat32Slice(buf[25:], req.Activation)
	return buf, nil
}

// DecodePipelineRequest decodes a binary PipelineStageRequest from r.
func DecodePipelineRequest(r io.Reader) (*PipelineStageRequest, error) {
	var hdr [25]byte
	if _, err := io.ReadFull(r, hdr[:]); err != nil {
		return nil, fmt.Errorf("read binary pipeline request header: %w", err)
	}
	if string(hdr[0:4]) != binaryMagic {
		return nil, fmt.Errorf("invalid binary pipeline request magic")
	}
	n := int(binary.LittleEndian.Uint32(hdr[21:25]))
	if n < 0 || n > maxBinaryVectorElems {
		return nil, fmt.Errorf("binary pipeline activation length %d out of range", n)
	}
	raw := make([]byte, n*4)
	if _, err := io.ReadFull(r, raw); err != nil {
		return nil, fmt.Errorf("read binary pipeline activation: %w", err)
	}
	return &PipelineStageRequest{
		TokenID:    int(int32(binary.LittleEndian.Uint32(hdr[4:8]))),
		Pos:        int(int32(binary.LittleEndian.Uint32(hdr[8:12]))),
		StartLayer: int(int32(binary.LittleEndian.Uint32(hdr[12:16]))),
		EndLayer:   int(int32(binary.LittleEndian.Uint32(hdr[16:20]))),
		IsFinal:    hdr[20] != 0,
		Activation: readFloat32Slice(raw, n),
	}, nil
}

// EncodePipelineResponse encodes a PipelineStageResponse into compact little-endian binary format.
// Wire layout: [4B magic "GIB1"][1B is_final][4B vec_len][vec_len*4B float32]
func EncodePipelineResponse(resp *PipelineStageResponse) ([]byte, error) {
	vec := resp.Activation
	if resp.IsFinal {
		vec = resp.Logits
	}
	if len(vec) > maxBinaryVectorElems {
		return nil, fmt.Errorf("response vector length %d exceeds binary limit %d", len(vec), maxBinaryVectorElems)
	}
	buf := make([]byte, 9+len(vec)*4)
	copy(buf[0:4], binaryMagic)
	if resp.IsFinal {
		buf[4] = 1
	}
	binary.LittleEndian.PutUint32(buf[5:9], uint32(len(vec)))
	putFloat32Slice(buf[9:], vec)
	return buf, nil
}

// DecodePipelineResponse decodes a binary PipelineStageResponse from r.
func DecodePipelineResponse(r io.Reader) (*PipelineStageResponse, error) {
	var hdr [9]byte
	if _, err := io.ReadFull(r, hdr[:]); err != nil {
		return nil, fmt.Errorf("read binary pipeline response header: %w", err)
	}
	if string(hdr[0:4]) != binaryMagic {
		return nil, fmt.Errorf("invalid binary pipeline response magic")
	}
	isFinal := hdr[4] != 0
	n := int(binary.LittleEndian.Uint32(hdr[5:9]))
	if n < 0 || n > maxBinaryVectorElems {
		return nil, fmt.Errorf("binary pipeline response length %d out of range", n)
	}
	raw := make([]byte, n*4)
	if _, err := io.ReadFull(r, raw); err != nil {
		return nil, fmt.Errorf("read binary pipeline response payload: %w", err)
	}
	vec := readFloat32Slice(raw, n)
	res := &PipelineStageResponse{IsFinal: isFinal}
	if isFinal {
		res.Logits = vec
	} else {
		res.Activation = vec
	}
	return res, nil
}

// EncodeTPReduceRequest encodes a TPReduceRequest into compact little-endian binary format.
// Wire layout: [4B magic "GIB1"][4B rank][8B step_id][4B vec_len][vec_len*4B float32]
func EncodeTPReduceRequest(req *TPReduceRequest) ([]byte, error) {
	if len(req.Vector) > maxBinaryVectorElems {
		return nil, fmt.Errorf("tp vector length %d exceeds binary limit %d", len(req.Vector), maxBinaryVectorElems)
	}
	buf := make([]byte, 20+len(req.Vector)*4)
	copy(buf[0:4], binaryMagic)
	binary.LittleEndian.PutUint32(buf[4:8], uint32(int32(req.Rank)))
	binary.LittleEndian.PutUint64(buf[8:16], req.StepID)
	binary.LittleEndian.PutUint32(buf[16:20], uint32(len(req.Vector)))
	putFloat32Slice(buf[20:], req.Vector)
	return buf, nil
}

// DecodeTPReduceRequest decodes a binary TPReduceRequest from r.
func DecodeTPReduceRequest(r io.Reader) (*TPReduceRequest, error) {
	var hdr [20]byte
	if _, err := io.ReadFull(r, hdr[:]); err != nil {
		return nil, fmt.Errorf("read binary tp request header: %w", err)
	}
	if string(hdr[0:4]) != binaryMagic {
		return nil, fmt.Errorf("invalid binary tp request magic")
	}
	n := int(binary.LittleEndian.Uint32(hdr[16:20]))
	if n < 0 || n > maxBinaryVectorElems {
		return nil, fmt.Errorf("binary tp vector length %d out of range", n)
	}
	raw := make([]byte, n*4)
	if _, err := io.ReadFull(r, raw); err != nil {
		return nil, fmt.Errorf("read binary tp vector: %w", err)
	}
	return &TPReduceRequest{
		Rank:   int(int32(binary.LittleEndian.Uint32(hdr[4:8]))),
		StepID: binary.LittleEndian.Uint64(hdr[8:16]),
		Vector: readFloat32Slice(raw, n),
	}, nil
}

// EncodeTPReduceResponse encodes a TPReduceResponse into compact little-endian binary format.
// Wire layout: [4B magic "GIB1"][4B vec_len][vec_len*4B float32]
func EncodeTPReduceResponse(resp *TPReduceResponse) ([]byte, error) {
	if len(resp.SumVector) > maxBinaryVectorElems {
		return nil, fmt.Errorf("tp sum vector length %d exceeds binary limit %d", len(resp.SumVector), maxBinaryVectorElems)
	}
	buf := make([]byte, 8+len(resp.SumVector)*4)
	copy(buf[0:4], binaryMagic)
	binary.LittleEndian.PutUint32(buf[4:8], uint32(len(resp.SumVector)))
	putFloat32Slice(buf[8:], resp.SumVector)
	return buf, nil
}

// DecodeTPReduceResponse decodes a binary TPReduceResponse from r.
func DecodeTPReduceResponse(r io.Reader) (*TPReduceResponse, error) {
	var hdr [8]byte
	if _, err := io.ReadFull(r, hdr[:]); err != nil {
		return nil, fmt.Errorf("read binary tp response header: %w", err)
	}
	if string(hdr[0:4]) != binaryMagic {
		return nil, fmt.Errorf("invalid binary tp response magic")
	}
	n := int(binary.LittleEndian.Uint32(hdr[4:8]))
	if n < 0 || n > maxBinaryVectorElems {
		return nil, fmt.Errorf("binary tp response vector length %d out of range", n)
	}
	raw := make([]byte, n*4)
	if _, err := io.ReadFull(r, raw); err != nil {
		return nil, fmt.Errorf("read binary tp response vector: %w", err)
	}
	return &TPReduceResponse{
		SumVector: readFloat32Slice(raw, n),
	}, nil
}

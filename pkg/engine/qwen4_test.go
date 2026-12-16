package engine

import (
	"encoding/binary"
	stdmath "math"
	"testing"
)

func TestQwen4QuantLUTs(t *testing.T) {
	// FP8 E4M3FN spot checks: 0x38 = 1.0, 0xB8 = -1.0, 0x7E = 448.0, 0x01 = 2^-9, 0x7F = NaN->0
	casesE4M3 := []struct {
		b    byte
		want float32
	}{
		{0x00, 0.0},
		{0x38, 1.0},
		{0xB8, -1.0},
		{0x40, 2.0},
		{0x7E, 448.0},
		{0x01, 1.0 / 512.0},
		{0x7F, 0.0},
	}
	for _, tc := range casesE4M3 {
		got := fp8E4M3LUT[tc.b]
		if stdmath.Abs(float64(got-tc.want)) > 1e-6 {
			t.Errorf("fp8E4M3LUT[0x%02X] = %v, want %v", tc.b, got, tc.want)
		}
	}

	// E8M0 spot checks: 127 = 1.0, 115 = 2^-12, 128 = 2.0
	if e8m0LUT[127] != 1.0 {
		t.Errorf("e8m0LUT[127] = %v, want 1.0", e8m0LUT[127])
	}
	if e8m0LUT[115] != float32(stdmath.Ldexp(1.0, -12)) {
		t.Errorf("e8m0LUT[115] = %v, want 2^-12", e8m0LUT[115])
	}
	if e8m0LUT[128] != 2.0 {
		t.Errorf("e8m0LUT[128] = %v, want 2.0", e8m0LUT[128])
	}
}

func TestQ4LinearMatVecMXFP8AndNVFP4(t *testing.T) {
	// 1. MXFP8: 2 rows x 32 cols
	wMX := make([]byte, 2*32)
	sMX := []byte{127, 128} // row 0 scale=1.0, row 1 scale=2.0
	for k := 0; k < 32; k++ {
		wMX[k] = 0x38    // 1.0
		wMX[32+k] = 0xB8 // -1.0
	}
	mMX := q4Linear{Kind: q4MXFP8, Rows: 2, Cols: 32, Data: wMX, Scales: sMX, GlobalScale: 1.0}
	x32 := make([]float32, 32)
	for k := range x32 {
		x32[k] = float32(k + 1)
	}
	y := make([]float32, 2)
	mMX.MatVec(y, x32, nil)
	want0 := float32(32 * 33 / 2) // 528
	want1 := -2.0 * want0         // -1056
	if stdmath.Abs(float64(y[0]-want0)) > 1e-3 || stdmath.Abs(float64(y[1]-want1)) > 1e-3 {
		t.Fatalf("MXFP8 MatVec got %v, want [%v, %v]", y, want0, want1)
	}

	// 2. NVFP4: 2 rows x 16 cols (8 bytes per row, 1 scale per row)
	// Byte 0xA2 -> low nibble 2 (+1.0), high nibble 10 (-1.0)
	wNV := make([]byte, 2*8)
	for i := range wNV {
		wNV[i] = 0x24 // low=4 (+2.0), high=2 (+1.0)
	}
	sNV := []byte{0x40, 0x38} // row 0 e4m3=2.0, row 1 e4m3=1.0
	mNV := q4Linear{Kind: q4NVFP4, Rows: 2, Cols: 16, Data: wNV, Scales: sNV, GlobalScale: 0.5}
	x16 := make([]float32, 16)
	for i := range x16 {
		x16[i] = 1.0
	}
	mNV.MatVec(y, x16, nil)
	// Per byte sum = 2.0 + 1.0 = 3.0; 8 bytes = 24.0
	// Row 0: 24 * (2.0 * 0.5) = 24.0; Row 1: 24 * (1.0 * 0.5) = 12.0
	if stdmath.Abs(float64(y[0]-24.0)) > 1e-4 || stdmath.Abs(float64(y[1]-12.0)) > 1e-4 {
		t.Fatalf("NVFP4 MatVec got %v, want [24, 12]", y)
	}

	// 3. BF16: 1 row x 4 cols
	wBF := make([]byte, 8)
	vals := []float32{1.0, -2.0, 0.5, 4.0}
	for i, v := range vals {
		binary.LittleEndian.PutUint16(wBF[i*2:], uint16(stdmath.Float32bits(v)>>16))
	}
	mBF := q4Linear{Kind: q4BF16, Rows: 1, Cols: 4, Data: wBF}
	yBF := make([]float32, 1)
	mBF.MatVec(yBF, []float32{2.0, 3.0, 4.0, 0.25}, nil)
	// 2 - 6 + 2 + 1 = -1.0
	if stdmath.Abs(float64(yBF[0]-(-1.0))) > 1e-4 {
		t.Fatalf("BF16 MatVec got %v, want -1.0", yBF[0])
	}
}

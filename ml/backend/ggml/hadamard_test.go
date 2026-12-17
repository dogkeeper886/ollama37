package ggml

import (
	"math"
	"testing"

	fsggml "github.com/ollama/ollama/fs/ggml"
)

func TestQ2_0QuantizeRoundTrip(t *testing.T) {
	if got := fsggml.TensorTypeQ2_0.String(); got != "Q2_0" {
		t.Fatalf("TensorTypeQ2_0.String() = %q, want Q2_0", got)
	}
	parsed, err := fsggml.ParseTensorType("Q2_0")
	if err != nil || parsed != fsggml.TensorTypeQ2_0 {
		t.Fatalf("ParseTensorType(Q2_0) = %v, %v", parsed, err)
	}

	const n = 256
	src := make([]float32, n)
	for i := range src {
		// Exact round-trip values for quantize_row_q2_0_ref (d = amax): {-1, 0, +1} * 0.5
		src[i] = float32((i%3)-1) * 0.5
	}

	q := Quantize(fsggml.TensorTypeQ2_0, src, []uint64{n})
	wantBytes := (n / 64) * 18
	if len(q) != wantBytes {
		t.Fatalf("quantized bytes = %d, want %d", len(q), wantBytes)
	}

	dst := ConvertToF32(q, uint32(fsggml.TensorTypeQ2_0), n)
	for i := range src {
		if diff := math.Abs(float64(dst[i] - src[i])); diff > 1e-2 {
			t.Fatalf("idx %d: got %v, want %v (diff %v)", i, dst[i], src[i], diff)
		}
	}

	// Verify all 4 raw 2-bit codes {0,1,2,3} decode to {-1,0,+1,+2} * d (d = 1.0 -> fp16 0x3C00).
	raw := make([]byte, 18)
	raw[0], raw[1] = 0x00, 0x3C
	for b := 0; b < 16; b++ {
		raw[2+b] = 0xE4 // codes 0, 1, 2, 3 in bits [1:0], [3:2], [5:4], [7:6]
	}
	dec := ConvertToF32(raw, uint32(fsggml.TensorTypeQ2_0), 64)
	want := []float32{-1, 0, 1, 2}
	for i := range dec {
		if dec[i] != want[i%4] {
			t.Fatalf("raw idx %d: got %v, want %v", i, dec[i], want[i%4])
		}
	}
}

func TestFWHTRoundTripCPU(t *testing.T) {
	for _, tc := range []struct {
		name      string
		width     int
		rows      int
		blockSize int32
		withSigns bool
	}{
		{"n64_nosign", 64, 3, 64, false},
		{"n4096_signs", 4096, 2, 4096, true},
		{"n12288_b4096_signs", 12288, 2, 4096, true},
	} {
		t.Run(tc.name, func(t *testing.T) {
			src := make([]float32, tc.width*tc.rows)
			for i := range src {
				src[i] = float32(math.Sin(float64(i)*0.13)) + 0.25*float32(i%7-3)
			}

			var signs []float32
			if tc.withSigns {
				signs = make([]float32, tc.width)
				for i := range signs {
					if (i*2654435761>>16)&1 == 0 {
						signs[i] = 1.0
					} else {
						signs[i] = -1.0
					}
				}
			}

			out, err := fwhtRoundTripCPU(src, signs, tc.width, tc.rows, tc.blockSize)
			if err != nil {
				t.Fatal(err)
			}

			var maxDiff float64
			for i := range src {
				if d := math.Abs(float64(out[i] - src[i])); d > maxDiff {
					maxDiff = d
				}
			}
			if maxDiff > 1e-4 {
				t.Fatalf("max round-trip diff = %g, want <= 1e-4", maxDiff)
			}
		})
	}
}

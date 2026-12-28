package ggml

import (
	"encoding/binary"
	"math"
	"math/rand"
	"testing"

	"github.com/ollama/ollama/ml"
)

func TestQSAOpsCPU(t *testing.T) {
	const (
		dim      = 64
		nKV      = 24
		kpool    = 4
		numPools = 6
		numTop   = 3
		idxHeads = 4
		nHeads   = 8
		kvHeads  = 2
		r2       = nHeads / kvHeads
		scale    = 0.125
	)
	rng := rand.New(rand.NewSource(42))

	// 1. Test QSAIndexScore (decode: numTokens=1, prefill: numTokens=2)
	heldF32 := make([]float32, dim*nKV)
	for i := range heldF32 {
		heldF32[i] = float32(rng.NormFloat64() * 0.5)
	}
	slots := []int32{3, 7, 11, 15, 19, 23}
	for _, numTokens := range []int{1, 2} {
		qData := make([]float32, dim*idxHeads*numTokens)
		for i := range qData {
			qData[i] = float32(rng.NormFloat64() * 0.5)
		}
		maskData := make([]float32, numPools*numTokens)
		negInf := float32(math.Inf(-1))
		for tk := range numTokens {
			for p := range numPools {
				if p >= numPools-1-tk {
					maskData[tk*numPools+p] = negInf
				}
			}
		}

		c := setup(t)
		held := c.FromFloats(heldF32, dim, nKV).Cast(c, ml.DTypeF16)
		slotsT := c.FromInts(slots, numPools)
		qT := c.FromFloats(qData, dim, idxHeads, numTokens)
		maskT := c.FromFloats(maskData, numPools, numTokens)
		scoreT := held.(ml.QSAOps).QSAIndexScore(c, slotsT, qT, maskT)
		heldBack := held.Cast(c, ml.DTypeF32)
		c.Forward(scoreT, heldBack).Compute(scoreT, heldBack)

		got := scoreT.Floats()
		invSqrtD := float32(1.0 / math.Sqrt(float64(dim)))
		hb := heldBack.Floats()

		for tk := range numTokens {
			for p := range numPools {
				m := maskData[tk*numPools+p]
				idx := tk*numPools + p
				if math.IsInf(float64(m), -1) {
					if !math.IsInf(float64(got[idx]), -1) {
						t.Fatalf("tokens=%d p=%d: got %v, want -Inf", numTokens, p, got[idx])
					}
					continue
				}
				var sum float32
				for h := range idxHeads {
					var dot float32
					for d := range dim {
						dot += hb[int(slots[p])*dim+d] * qData[(tk*idxHeads+h)*dim+d]
					}
					if dot > 0 {
						sum += dot
					}
				}
				want := sum*invSqrtD + m
				if diff := math.Abs(float64(got[idx] - want)); diff > 1e-4 {
					t.Fatalf("tokens=%d p=%d: got %v, want %v (diff %v)", numTokens, p, got[idx], want, diff)
				}
			}
		}
	}

	// 2. Test QSASelect (decode idx + prefill F16 mask)
	cellsData := make([]int32, kpool*numPools)
	for p := range numPools {
		for k := range kpool {
			cellsData[p*kpool+k] = int32(p*kpool + k)
		}
	}
	scores := []float32{0.5, 2.0, 1.0, float32(math.Inf(-1)), float32(math.Inf(-1)), float32(math.Inf(-1))}
	tailData := []int32{22, 23, -1}
	{
		c := setup(t)
		scoreT := c.FromFloats(scores, numPools, 1)
		topT := scoreT.TopK(c, numTop)
		cellsT := c.FromInts(cellsData, kpool, numPools)
		tailT := c.FromInts(tailData, kpool-1, 1)

		idxT := topT.(ml.QSAOps).QSASelect(c, scoreT, cellsT, tailT, 0)
		maskT := topT.(ml.QSAOps).QSASelect(c, scoreT, cellsT, tailT, nKV).Cast(c, ml.DTypeF32)
		c.Forward(idxT, maskT).Compute(idxT, maskT)

		// Top 3 pools are 1 (2.0), 2 (1.0), 0 (0.5) -> cells 4..7, 8..11, 0..3, plus tail 22, 23, -1.
		rawIdx := idxT.Bytes()
		gotIdx := make([]int32, len(rawIdx)/4)
		for i := range gotIdx {
			gotIdx[i] = int32(binary.LittleEndian.Uint32(rawIdx[i*4:]))
		}
		wantIdx := []int32{4, 5, 6, 7, 8, 9, 10, 11, 0, 1, 2, 3, 22, 23, -1}
		if len(gotIdx) != len(wantIdx) {
			t.Fatalf("idx len = %d, want %d", len(gotIdx), len(wantIdx))
		}
		for i := range wantIdx {
			if gotIdx[i] != wantIdx[i] {
				t.Fatalf("idx[%d] = %d, want %d (full=%v)", i, gotIdx[i], wantIdx[i], gotIdx)
			}
		}

		gotMask := maskT.Floats()
		kept := map[int]bool{0: true, 1: true, 2: true, 3: true, 4: true, 5: true, 6: true, 7: true, 8: true, 9: true, 10: true, 11: true, 22: true, 23: true}
		for cell := range nKV {
			if kept[cell] {
				if gotMask[cell] != 0 {
					t.Fatalf("mask[%d] = %v, want 0", cell, gotMask[cell])
				}
			} else if !math.IsInf(float64(gotMask[cell]), -1) {
				t.Fatalf("mask[%d] = %v, want -Inf", cell, gotMask[cell])
			}
		}
	}

	// 3. Test QSAAttn (both permutedV=true and permutedV=false) against exact Go attention
	qAttn := make([]float32, dim*nHeads)
	kAttn := make([]float32, dim*kvHeads*nKV)
	vAttn := make([]float32, dim*kvHeads*nKV)
	for i := range qAttn {
		qAttn[i] = float32(rng.NormFloat64() * 0.3)
	}
	for i := range kAttn {
		kAttn[i] = float32(rng.NormFloat64() * 0.3)
		vAttn[i] = float32(rng.NormFloat64() * 0.3)
	}
	selCells := []int32{4, 5, 6, 7, 12, 13, 14, 15, 22, -1}

	for _, permutedV := range []bool{true, false} {
		c := setup(t)
		qT := c.FromFloats(qAttn, dim, nHeads, 1)
		kT := c.FromFloats(kAttn, dim, kvHeads, nKV).Cast(c, ml.DTypeF16)
		var vT ml.Tensor
		if permutedV {
			// PermutedV layout: [n_kv, dim, kvHeads]
			vPerm := make([]float32, nKV*dim*kvHeads)
			for kv := range kvHeads {
				for d := range dim {
					for cell := range nKV {
						vPerm[(kv*dim+d)*nKV+cell] = vAttn[(cell*kvHeads+kv)*dim+d]
					}
				}
			}
			vT = c.FromFloats(vPerm, nKV, dim, kvHeads).Cast(c, ml.DTypeF16)
		} else {
			vT = c.FromFloats(vAttn, dim, kvHeads, nKV).Cast(c, ml.DTypeF16)
		}
		idxT := c.FromInts(selCells, len(selCells), 1)
		outT := qT.(ml.QSAOps).QSAAttn(c, kT, vT, idxT, scale, permutedV)
		var sdpaOut ml.Tensor
		if permutedV {
			maskData := make([]float32, nKV)
			for i := range maskData {
				maskData[i] = float32(math.Inf(-1))
			}
			for _, cell := range selCells {
				if cell >= 0 {
					maskData[cell] = 0
				}
			}
			sdpaOut = qT.(ml.ScaledDotProductAttention).ScaledDotProductAttention(c, kT, vT, c.FromFloats(maskData, nKV, 1), nil, scale)
			c.Forward(outT, sdpaOut).Compute(outT, sdpaOut)
		} else {
			c.Forward(outT).Compute(outT)
		}

		got := outT.Floats()
		var sdpa []float32
		if sdpaOut != nil {
			sdpa = sdpaOut.Floats()
		}

		for h := range nHeads {
			kv := h / r2
			logits := make([]float64, len(selCells))
			maxL := math.Inf(-1)
			for i, cell := range selCells {
				if cell < 0 {
					logits[i] = math.Inf(-1)
					continue
				}
				var dot float64
				for d := range dim {
					dot += float64(kAttn[(int(cell)*kvHeads+kv)*dim+d]) * float64(qAttn[h*dim+d])
				}
				logits[i] = dot * scale
				if logits[i] > maxL {
					maxL = logits[i]
				}
			}
			var sumE float64
			for i := range logits {
				if math.IsInf(logits[i], -1) {
					logits[i] = 0
				} else {
					logits[i] = math.Exp(logits[i] - maxL)
					sumE += logits[i]
				}
			}
			for d := range dim {
				var want float64
				for i, cell := range selCells {
					if cell >= 0 {
						want += float64(vAttn[(int(cell)*kvHeads+kv)*dim+d]) * (logits[i] / sumE)
					}
				}
				if diff := math.Abs(float64(got[h*dim+d]) - want); diff > 1e-3 {
					t.Fatalf("permutedV=%v h=%d d=%d: got %v, want %v (diff %v)", permutedV, h, d, got[h*dim+d], want, diff)
				}
				if sdpa != nil {
					if diff := math.Abs(float64(got[h*dim+d] - sdpa[h*dim+d])); diff > 1e-4 {
						t.Fatalf("permutedV=%v h=%d d=%d: got %v, sdpa %v (diff %v)", permutedV, h, d, got[h*dim+d], sdpa[h*dim+d], diff)
					}
				}
			}
		}
	}
}

package ggml

import (
	"math"
	"math/rand/v2"
	"testing"
)

// gatedDeltaReference is the Gated DeltaNet recurrence in float64, over the tokens of each sequence. See
// ggml_gated_delta_step for the shapes: it returns the outputs [D, H, T, nSeqs] and the states [D, D, H, nSeqs].
func gatedDeltaReference(q, k, v, g, beta, state []float32, d, h, t, nSeqs int, eps, scale float64) ([]float64, []float64) {
	outs := make([]float64, d*h*t*nSeqs)
	states := make([]float64, d*d*h*nSeqs)
	for s := range nSeqs {
		for head := range h {
			S := make([]float64, d*d)
			for i := range S {
				S[i] = float64(state[(s*h+head)*d*d+i])
			}
			for tok := range t {
				idx := (s*t+tok)*h + head
				norm := func(x []float32) float64 {
					var sum float64
					for _, f := range x[idx*d : (idx+1)*d] {
						sum += float64(f) * float64(f)
					}
					return 1 / math.Max(math.Sqrt(sum), eps)
				}
				nq, nk := norm(q)*scale, norm(k)
				gh, bh := math.Exp(float64(g[idx])), 1/(1+math.Exp(-float64(beta[idx])))
				for i := range S {
					S[i] *= gh
				}
				for d0 := range d {
					var kv float64
					for d1 := range d {
						kv += S[d1*d+d0] * float64(k[idx*d+d1]) * nk
					}
					delta := bh * (float64(v[idx*d+d0]) - kv)
					for d1 := range d {
						S[d1*d+d0] += delta * float64(k[idx*d+d1]) * nk
					}
					var o float64
					for d1 := range d {
						o += S[d1*d+d0] * float64(q[idx*d+d1]) * nq
					}
					outs[idx*d+d0] = o
				}
			}
			copy(states[(s*h+head)*d*d:], S)
		}
	}
	return outs, states
}

func TestGatedDeltaStep(t *testing.T) {
	const d, heads, eps = 128, 2, 1e-6
	scale := float32(1 / math.Sqrt(d))

	for _, tc := range []struct{ tokens, seqs int }{{1, 1}, {1, 2}, {5, 1}, {5, 2}, {64, 1}} {
		rng := rand.New(rand.NewPCG(5, uint64(tc.tokens*10+tc.seqs)))
		random := func(n int, lo, hi float32) []float32 {
			s := make([]float32, n)
			for i := range s {
				s[i] = lo + rng.Float32()*(hi-lo)
			}
			return s
		}
		n := d * heads * tc.tokens * tc.seqs
		q, k, v := random(n, -1, 1), random(n, -1, 1), random(n, -1, 1)
		g, beta := random(heads*tc.tokens*tc.seqs, -0.5, 0), random(heads*tc.tokens*tc.seqs, -2, 2)
		state := random(d*d*heads*tc.seqs, -1, 1)

		ctx := setup(t)
		b := ctx.(*Context).b
		b.gatedDeltaStep = true
		step := ctx.FromFloats(q, d, heads, tc.tokens, tc.seqs).GatedDeltaStep(ctx,
			ctx.FromFloats(k, d, heads, tc.tokens, tc.seqs), ctx.FromFloats(v, d, heads, tc.tokens, tc.seqs),
			ctx.FromFloats(g, 1, heads, tc.tokens, tc.seqs), ctx.FromFloats(beta, 1, heads, tc.tokens, tc.seqs),
			ctx.FromFloats(state, d, d*heads, 1, tc.seqs), eps, scale)
		ctx.Forward(step).Compute(step)
		got := step.Floats()

		outs, states := gatedDeltaReference(q, k, v, g, beta, state, d, heads, tc.tokens, tc.seqs, eps, float64(scale))
		if want := n + len(states); len(got) != want {
			t.Fatalf("tokens %d seqs %d: %d values, want %d", tc.tokens, tc.seqs, len(got), want)
		}
		for i, w := range append(outs, states...) {
			if math.Abs(float64(got[i])-w) > 1e-6 {
				t.Fatalf("tokens %d seqs %d: value %d is %v, want %v", tc.tokens, tc.seqs, i, got[i], w)
			}
		}
	}
}

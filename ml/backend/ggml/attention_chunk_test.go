package ggml

import (
	"math"
	"math/rand/v2"
	"testing"

	"github.com/ollama/ollama/ml"
)

// #609: attention without flash attention gives the same output when its query
// rows run in chunks, with grouped-query heads and a mask.
func TestChunkedAttention(t *testing.T) {
	const d, heads, kvHeads, rows, keys = 8, 4, 2, 100, 50
	rng := rand.New(rand.NewPCG(1, 2))
	random := func(n int) []float32 {
		s := make([]float32, n)
		for i := range s {
			s[i] = rng.Float32()*2 - 1
		}
		return s
	}
	q, k, v := random(d*heads*rows), random(d*kvHeads*keys), random(keys*d*kvHeads)
	mask := make([]float32, keys*rows)
	for r := range rows {
		for c := range keys {
			if c > r/2 { // row r sees keys 0..r/2
				mask[r*keys+c] = float32(math.Inf(-1))
			}
		}
	}

	run := func(scoreBytes int64) []float32 {
		ctx := setup(t)
		ctx.(*Context).b.attnScoreBytes = scoreBytes
		query := ctx.FromFloats(q, d, heads, rows)
		key := ctx.FromFloats(k, d, kvHeads, keys)
		value := ctx.FromFloats(v, keys, d, kvHeads) // permuted, as the cache stores it without flash attention
		out := query.(ml.ScaledDotProductAttention).ScaledDotProductAttention(ctx, key, value, ctx.FromFloats(mask, keys, rows), nil, 0.35)
		ctx.Forward(out).Compute(out)
		return out.Floats()
	}

	want := run(0)
	// 32 rows of 50 keys x 4 heads of F32 scores: chunks of 32, 32, 32 and 4 rows
	got := run(32 * 4 * keys * heads)
	if len(got) != len(want) {
		t.Fatalf("chunked output has %d values, want %d", len(got), len(want))
	}
	for i := range want {
		if math.Abs(float64(got[i]-want[i])) > 1e-5 {
			t.Fatalf("value %d: chunked %v, whole %v", i, got[i], want[i])
		}
	}
}

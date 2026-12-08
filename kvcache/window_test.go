package kvcache

import (
	"math"
	"slices"
	"testing"

	"github.com/ollama/ollama/ml"
	"github.com/ollama/ollama/model/input"
)

// TestWindowStart checks the cells a sliding window lets a model skip: those no token of the batch
// reaches within the window, in any of its sequences.
func TestWindowStart(t *testing.T) {
	backend := &testBackend{}
	forward := func(cache *Causal, pos []int32, seqs []int, reserve bool) {
		t.Helper()
		ctx := backend.NewContext()
		defer ctx.Close()
		if err := cache.StartForward(ctx, input.Batch{Positions: pos, Sequences: seqs}, reserve); err != nil {
			t.Fatal(err)
		}
		cache.SetLayer(0)
		vals := make([]float32, len(pos))
		for i := range pos {
			vals[i] = float32(100*seqs[i]) + float32(pos[i])
		}
		x := ctx.FromFloats(vals, 1, 1, len(pos))
		cache.Put(ctx, x, x)
	}

	for _, tc := range []struct {
		name    string
		pos     []int32
		seqs    []int
		window  int32
		reserve bool
		want    int
	}{
		// position 10 sees 7, 8 and 9 within a window of 4 (distances 3, 2, 1)
		{"decode", []int32{10}, []int{0}, 4, false, 7},
		{"window past the start", []int32{10}, []int{0}, 16, false, 0},
		// sequence 1 holds no cell before 10, so sequence 0 decides
		{"other sequence later", []int32{10, 4}, []int{0, 1}, 4, false, 7},
		// the earliest token of the batch decides: position 8 reaches back to 5
		{"batch", []int32{8, 9}, []int{0, 0}, 4, false, 5},
		{"reserve", []int32{10}, []int{0}, 4, true, 0},
	} {
		t.Run(tc.name, func(t *testing.T) {
			cache := NewCausalCache(nil)
			defer cache.Close()
			cache.Init(backend, ml.DTypeF16, 2, 32, 16)
			// sequence 0 holds positions 0-9 in cells 0-9, sequence 1 positions 0-3 in cells 10-13
			forward(cache, []int32{0, 1, 2, 3, 4, 5, 6, 7, 8, 9}, []int{0, 0, 0, 0, 0, 0, 0, 0, 0, 0}, false)
			forward(cache, []int32{0, 1, 2, 3}, []int{1, 1, 1, 1}, false)
			if tc.name == "batch" {
				// positions 8 and 9 come again, as a new sequence 0 after a remove
				if err := cache.Remove(0, 8, math.MaxInt32); err != nil {
					t.Fatal(err)
				}
			}
			forward(cache, tc.pos, tc.seqs, tc.reserve)
			skip := cache.WindowStart(tc.window)
			if skip != tc.want {
				t.Errorf("WindowStart(%d) = %d, want %d", tc.window, skip, tc.want)
			}

			// GetSkip's views are Get's without the skipped cells
			ctx := backend.NewContext()
			defer ctx.Close()
			key, _, mask := cache.Get(ctx)
			skey, _, smask := cache.GetSkip(ctx, skip)
			ctx.Forward(key, mask, skey, smask).Compute(key, mask, skey, smask)
			if want := key.Floats()[skip:]; !slices.Equal(skey.Floats(), want) {
				t.Errorf("GetSkip keys = %v, want %v", skey.Floats(), want)
			}
			n, rows := mask.Dim(0), mask.Dim(1)
			var want []float32
			for r := range rows {
				want = append(want, mask.Floats()[r*n+skip:(r+1)*n]...)
			}
			if !slices.Equal(smask.Floats(), want) {
				t.Errorf("GetSkip mask = %v, want %v", smask.Floats(), want)
			}
		})
	}
}

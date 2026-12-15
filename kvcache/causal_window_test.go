package kvcache

import (
	"testing"

	"github.com/ollama/ollama/ml"
	"github.com/ollama/ollama/model/input"
)

// TestSWAWindowStaysContiguous replays a gemma4 chat on its sliding-window cache (window 1024, memory 4096,
// 1024-token batches): turns of prompt tokens in batches, each followed by 160 decoded tokens. Local attention
// reads every cell from the window's first to its last, so a decoded token must find its window in about
// window + padding cells, not spread across the cache, and every cell must keep its own key (#628).
func TestSWAWindowStaysContiguous(t *testing.T) {
	const window, memory, batch, padding = 1024, 4096, 1024, 32
	backend := &testBackend{}
	cache := NewSWAMemCache(window, memory, nil)
	defer cache.Close()
	cache.SetConfig(ml.CacheConfig{CachePadding: padding}) // placement does not depend on the value layout
	cache.Init(backend, ml.DTypeF16, 1, 65536, batch)

	pos := int32(0)
	forward := func(n int) int {
		ctx := backend.NewContext()
		defer ctx.Close()
		b := input.Batch{Positions: make([]int32, n), Sequences: make([]int, n)}
		for i := range n {
			b.Positions[i] = pos
			pos++
		}
		if err := cache.StartForward(ctx, b, false); err != nil {
			t.Fatalf("position %d: %v", pos, err)
		}
		cache.SetLayer(0) // a stored layer whose values are the positions, so moved cells can be checked
		vals := make([]float32, n)
		for i := range n {
			vals[i] = float32(b.Positions[i])
		}
		kv := ctx.FromFloats(vals, 1, 1, n)
		cache.Put(ctx, kv, kv)
		keys := cache.keys[0].Floats()
		for i, cell := range cache.cells {
			if len(cell.sequences) > 0 && keys[i] != float32(cell.pos) {
				t.Fatalf("position %d: cell %d holds the key of position %v, want %d", pos, i, keys[i], cell.pos)
			}
		}
		return cache.curCellRange.max - cache.curCellRange.min + 1
	}

	worst, sum, tokens := 0, 0, 0
	for turn, prompt := range []int{7637, 2900, 2900, 2900, 2900, 2900, 2900, 2900} {
		for n := prompt; n > 0; n -= batch {
			forward(min(n, batch))
		}
		turnWorst := 0
		for range 160 {
			w := forward(1)
			worst, turnWorst, sum, tokens = max(worst, w), max(turnWorst, w), sum+w, tokens+1
		}
		t.Logf("turn %d ends at position %d: widest decode range %d cells", turn, pos, turnWorst)
	}
	t.Logf("decode reads %d cells a token on average, %d at most", sum/tokens, worst)
	if limit := window + 1 + 2*padding; worst > limit {
		t.Errorf("a decoded token's window spans %d cells, want at most %d", worst, limit)
	}
}

// TestSetOutputIndices verifies that narrowing attention masks to selected output rows
// matches the corresponding rows of the full mask and resets on the next StartForward (#683).
func TestSetOutputIndices(t *testing.T) {
	backend := &testBackend{}
	cache := NewSWAMemCache(4, 16, nil)
	defer cache.Close()
	cache.SetConfig(ml.CacheConfig{CachePadding: 1})
	cache.Init(backend, ml.DTypeF16, 1, 64, 8)

	ctx := backend.NewContext()
	defer ctx.Close()
	batch := input.Batch{
		Positions: []int32{0, 1, 2, 3, 4, 5},
		Sequences: []int{0, 0, 0, 0, 0, 0},
	}
	if err := cache.StartForward(ctx, batch, false); err != nil {
		t.Fatal(err)
	}
	fullMask := cache.curMask.Floats()
	length := cache.curMask.Dim(0)

	cache.SetOutputIndices(ctx, []int32{2, 5})
	pruned := cache.curMask.Floats()
	if got, want := cache.curMask.Dim(1), 2; got != want {
		t.Fatalf("pruned mask dim1 = %d, want %d", got, want)
	}
	for outIdx, origRow := range []int{2, 5} {
		for j := range length {
			got := pruned[outIdx*length+j]
			want := fullMask[origRow*length+j]
			if got != want {
				t.Fatalf("row %d (orig %d) col %d: got %v, want %v", outIdx, origRow, j, got, want)
			}
		}
	}

	// Next StartForward must reset outputIndices.
	next := input.Batch{Positions: []int32{6, 7}, Sequences: []int{0, 0}}
	if err := cache.StartForward(ctx, next, false); err != nil {
		t.Fatal(err)
	}
	if got := cache.curMask.Dim(1); got != 2 || len(cache.outputIndices) != 0 {
		t.Fatalf("StartForward did not reset outputIndices: dim1=%d outputIndices=%v", got, cache.outputIndices)
	}
}

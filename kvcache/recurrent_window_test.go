package kvcache

import (
	"slices"
	"testing"

	"github.com/ollama/ollama/ml"
	"github.com/ollama/ollama/model/input"
)

// TestRecurrentWindowedLayers checks that a windowed layer keeps its keys in a cache that holds the
// window's memory, while the other layers keep every position.
func TestRecurrentWindowedLayers(t *testing.T) {
	backend := &testBackend{}
	cache := NewRecurrentCache(RecurrentConfig{
		ConvDim: 1, ConvChannels: 2, RecurrentStateSize: 2,
		SlidingWindow: 3, SlidingWindowMemory: 6,
		Windowed: func(layer int) bool { return layer == 1 },
	})
	cache.Init(backend, ml.DTypeF32, 1, 32, 4)
	defer cache.Close()

	forward := func(pos int32) {
		ctx := backend.NewContext()
		defer ctx.Close()
		if err := cache.StartForward(ctx, input.Batch{Positions: []int32{pos}, Sequences: []int{0}}, false); err != nil {
			t.Fatal(err)
		}
		for layer := range 2 {
			cache.SetLayer(layer)
			x := ctx.FromFloats([]float32{float32(100*layer) + float32(pos)}, 1, 1, 1)
			cache.Put(ctx, x, x)
		}
	}
	for pos := range int32(12) {
		forward(pos)
	}

	keys := func(layer int) []float32 {
		ctx := backend.NewContext()
		defer ctx.Close()
		cache.SetLayer(layer)
		key, _, mask := cache.Get(ctx)
		ctx.Forward(key, mask).Compute(key, mask)
		out := slices.Clone(key.Floats())
		slices.Sort(out)
		return out
	}
	if got, want := keys(0), []float32{0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11}; !slices.Equal(got, want) {
		t.Errorf("full layer's keys = %v, want %v", got, want)
	}
	// position 11 sees 8, 9 and 10 within a window of 3, and itself
	if got, want := keys(1), []float32{108, 109, 110, 111}; !slices.Equal(got, want) {
		t.Errorf("windowed layer's keys = %v, want %v", got, want)
	}
	if n := len(cache.swa.cells); n != 6+4 {
		t.Errorf("windowed cache holds %d cells, want the memory and a batch, 10", n)
	}

	// the windowed cache keeps positions 5 on: a resume needs the window before it
	if !cache.swa.CanResume(0, 12) || cache.swa.CanResume(0, 3) {
		t.Errorf("windowed CanResume(12), CanResume(3) = %v, %v; want true, false", cache.swa.CanResume(0, 12), cache.swa.CanResume(0, 3))
	}
	if cache.CanResume(0, 3) {
		t.Error("CanResume(3) = true past the windowed cache's memory")
	}
	// a prompt that extends everything resumes on the live state
	if got := cache.WindowResume(0, 12, 20); got != 12 {
		t.Errorf("WindowResume(12) = %d, want the live 12", got)
	}
	// the window before 8 is held, but no checkpoint holds the recurrent state there
	if got := cache.WindowResume(0, 8, 20); got != 0 {
		t.Errorf("WindowResume(8) without a checkpoint = %d, want 0", got)
	}

	// a host-cache round trip brings back both caches: the next token sees the full layer's every
	// position and the windowed layer's window
	snap, err := cache.Snapshot(0)
	if err != nil {
		t.Fatal(err)
	}
	if err := cache.RestoreSnapshot(0, snap); err != nil {
		t.Fatal(err)
	}
	forward(12)
	if got, want := keys(0), []float32{0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12}; !slices.Equal(got, want) {
		t.Errorf("restored full layer's keys = %v, want %v", got, want)
	}
	if got, want := keys(1), []float32{109, 110, 111, 112}; !slices.Equal(got, want) {
		t.Errorf("restored windowed layer's keys = %v, want %v", got, want)
	}
}

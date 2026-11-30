package kvcache

import (
	"bytes"
	"encoding/binary"
	"math"
	"os"
	"slices"
	"testing"

	fsggml "github.com/ollama/ollama/fs/ggml"
	"github.com/ollama/ollama/ml"
	_ "github.com/ollama/ollama/ml/backend/ggml"
	"github.com/ollama/ollama/model/input"
)

func (t *testTensor) Bytes() []byte {
	b := make([]byte, 4*len(t.data))
	for i, f := range t.data {
		binary.LittleEndian.PutUint32(b[4*i:], math.Float32bits(f))
	}
	return b
}

func (c *testContext) FromBytes(dtype ml.DType, s []byte, shape ...int) ml.Tensor {
	t := c.Empty(dtype, shape...).(*testTensor)
	for i := range t.data {
		t.data[i] = math.Float32frombits(binary.LittleEndian.Uint32(s[4*i:]))
	}
	return t
}

// fill stores positions [from, to) of seq, each cell's two values pos*10 and pos*10+1.
func fill(t *testing.T, cache *Causal, seq int, from, to int32) {
	t.Helper()
	ctx := (&testBackend{}).NewContext()
	var pos []int32
	var seqs []int
	var vals []float32
	for p := from; p < to; p++ {
		pos, seqs, vals = append(pos, p), append(seqs, seq), append(vals, float32(p*10), float32(p*10+1))
	}
	if err := cache.StartForward(ctx, input.Batch{Positions: pos, Sequences: seqs}, false); err != nil {
		t.Fatal(err)
	}
	cache.SetLayer(0)
	x := ctx.FromFloats(vals, 2, 1, len(pos))
	cache.Put(ctx, x, x)
}

// held returns seq's key values in position order.
func held(cache *Causal, seq int) []float32 {
	var cells []int
	for i := range cache.cells {
		if slices.Contains(cache.cells[i].sequences, seq) {
			cells = append(cells, i)
		}
	}
	slices.SortFunc(cells, func(a, b int) int { return int(cache.cells[a].pos - cache.cells[b].pos) })
	data := cache.keys[0].(*testTensor).data
	var out []float32
	for _, i := range cells {
		out = append(out, data[2*i], data[2*i+1])
	}
	return out
}

// #608: a sequence saved to host memory loads back into another sequence with
// the same positions and values, even when its cells were split in two.
func TestCausalSnapshotRoundTrip(t *testing.T) {
	cache := NewCausalCache(nil)
	cache.Init(&testBackend{}, ml.DTypeF16, 2, 16, 4)

	fill(t, cache, 0, 0, 3)
	fill(t, cache, 1, 0, 2) // seq 1's cells split seq 0's
	fill(t, cache, 0, 3, 5)
	want := held(cache, 0)

	snap, err := cache.Snapshot(0)
	if err != nil {
		t.Fatal(err)
	}
	if snap.Len() != 5 {
		t.Fatalf("Len = %d, want 5", snap.Len())
	}
	if err := cache.RestoreSnapshot(1, snap); err != nil {
		t.Fatal(err)
	}
	if got := held(cache, 1); !slices.Equal(got, want) {
		t.Fatalf("restored %v, want %v", got, want)
	}
	if !cache.CanResume(1, 5) {
		t.Fatalf("CanResume(1, 5) = false after restore")
	}
}

// #608: a recurrent sequence saves its state with its attention cache and
// resumes live after a load.
func TestRecurrentSnapshotRoundTrip(t *testing.T) {
	cache := NewRecurrentCache(RecurrentConfig{ConvDim: 1, ConvChannels: 2, RecurrentStateSize: 3})
	cache.Init(&testBackend{}, ml.DTypeF16, 2, 16, 4)

	fill(t, cache.kv, 0, 0, 4)
	cache.slotForSeq[0], cache.refCount[0] = 0, 1
	cache.freeSlots = slices.DeleteFunc(cache.freeSlots, func(s int) bool { return s == 0 })
	cache.statePos[0] = 4
	copy(cache.convBuffer(0).(*testTensor).data, []float32{1, 2, 0, 0})
	copy(cache.recurrentBuffer(0).(*testTensor).data, []float32{3, 4, 5, 0, 0, 0})

	snap, err := cache.Snapshot(0)
	if err != nil {
		t.Fatal(err)
	}
	if err := cache.RestoreSnapshot(1, snap); err != nil {
		t.Fatal(err)
	}
	slot := cache.slotForSeq[1]
	conv := cache.convBuffer(0).(*testTensor).data[2*slot : 2*slot+2]
	rec := cache.recurrentBuffer(0).(*testTensor).data[3*slot : 3*slot+3]
	if !slices.Equal(conv, []float32{1, 2}) || !slices.Equal(rec, []float32{3, 4, 5}) {
		t.Fatalf("restored conv %v, recurrent %v", conv, rec)
	}
	if pos, ok := cache.PrepareRestore(1, 4); !ok || pos != 4 {
		t.Fatalf("PrepareRestore(1, 4) = %d, %v; want a live resume at 4", pos, ok)
	}

	// A state ahead of its attention cache is refused.
	cache.statePos[0] = 5
	if _, err := cache.Snapshot(0); err == nil {
		t.Fatalf("Snapshot took a state past its attention cache")
	}
}

// #608: a sliding-window snapshot resumes only where its window still fits.
func TestCausalSnapshotResumable(t *testing.T) {
	positions := func(ranges ...[2]int32) (pos []int32) {
		for _, r := range ranges {
			for p := r[0]; p < r[1]; p++ {
				pos = append(pos, p)
			}
		}
		return pos
	}
	swa := &causalSnapshot{pos: positions([2]int32{100, 150}), window: 10}
	for pos, want := range map[int32]bool{150: true, 110: true, 109: false, 151: false} {
		if got := swa.Resumable(pos); got != want {
			t.Errorf("SWA Resumable(%d) = %v, want %v", pos, got, want)
		}
	}
	gap := &causalSnapshot{pos: positions([2]int32{20, 34}, [2]int32{100, 150}), window: 10} // #624
	for pos, want := range map[int32]bool{30: true, 34: true, 29: false, 35: false, 105: false, 110: true, 150: true} {
		if got := gap.Resumable(pos); got != want {
			t.Errorf("SWA with a kept window Resumable(%d) = %v, want %v", pos, got, want)
		}
	}
	full := &causalSnapshot{pos: positions([2]int32{0, 50}), window: math.MaxInt32}
	if !full.Resumable(1) || !full.Resumable(50) || full.Resumable(51) {
		t.Errorf("full-attention snapshot resumes at 1..50 only")
	}
}

// testBackendPermuted is a CPU ggml backend, whose cache stores permuted values
// as the K80's does without flash attention.
func testBackendPermuted(t *testing.T) ml.Backend {
	t.Helper()
	f, err := os.CreateTemp(t.TempDir(), "*.bin")
	if err != nil {
		t.Fatal(err)
	}
	defer f.Close()
	if err := fsggml.WriteGGUF(f, fsggml.KV{"general.architecture": "test", "test.block_count": uint32(1)}, nil); err != nil {
		t.Fatal(err)
	}
	b, err := ml.NewBackend(f.Name(), ml.BackendParams{AllocMemory: true})
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(b.Close)
	return b
}

// #621: two sequences that decode together take alternating cells. Their snapshot
// holds the same bytes as one of consecutive cells, from one copy of the keys and one
// of the values.
func TestCausalSnapshotAlternating(t *testing.T) {
	const n, dim, heads = 800, 4, 2
	b := testBackendPermuted(t)

	// snapshot stores n positions of sequence 0, one cell at a time, each followed by
	// a cell of sequence 1 when alternate is set.
	snapshot := func(alternate bool) *causalSnapshot {
		cache := NewCausalCache(nil)
		cache.Init(b, ml.DTypeF16, 2, n, 1)
		t.Cleanup(cache.Close)
		put := func(seq int, pos int32) {
			ctx := b.NewContext()
			defer ctx.Close()
			if err := cache.StartForward(ctx, input.Batch{Positions: []int32{pos}, Sequences: []int{seq}}, false); err != nil {
				t.Fatal(err)
			}
			cache.SetLayer(0)
			k, v := make([]float32, dim*heads), make([]float32, dim*heads)
			for i := range k {
				k[i], v[i] = float32(seq)*1024+float32(pos)+float32(i)/16, -k[i]-float32(pos)
			}
			cache.Put(ctx, ctx.Input().FromFloats(k, dim, heads, 1), ctx.Input().FromFloats(v, dim, heads, 1))
			ctx.Compute()
		}
		for p := range int32(n) {
			put(0, p)
			if alternate {
				put(1, p)
			}
		}
		snap, err := cache.Snapshot(0)
		if err != nil {
			t.Fatal(err)
		}
		return snap.(*causalSnapshot)
	}

	want, got := snapshot(false), snapshot(true)
	if want.Runs() != 1 || got.Runs() != n {
		t.Fatalf("runs = %d and %d, want 1 and %d", want.Runs(), got.Runs(), n)
	}
	if len(want.k[0]) != 2*n*dim*heads || len(want.v[0]) != 2*n*dim*heads {
		t.Fatalf("snapshot of %d cells holds %d and %d bytes", n, len(want.k[0]), len(want.v[0]))
	}
	if !bytes.Equal(got.k[0], want.k[0]) || !bytes.Equal(got.v[0], want.v[0]) {
		t.Fatal("alternating cells give other bytes than consecutive ones")
	}
}

// #621: the copies a snapshot makes do not grow with the runs of cells.
func TestCausalSnapshotCopies(t *testing.T) {
	for _, alternate := range []bool{false, true} {
		cache := NewCausalCache(nil)
		cache.Init(&testBackend{}, ml.DTypeF16, 2, 64, 1)
		for p := range int32(20) {
			fill(t, cache, 0, p, p+1)
			if alternate {
				fill(t, cache, 1, p, p+1)
			}
		}
		want := held(cache, 0)
		testCopies = 0
		snap, err := cache.Snapshot(0)
		if err != nil {
			t.Fatal(err)
		}
		if testCopies != 2 {
			t.Fatalf("alternate=%v: %d copies, want 2", alternate, testCopies)
		}
		if err := cache.RestoreSnapshot(0, snap); err != nil {
			t.Fatal(err)
		}
		if got := held(cache, 0); !slices.Equal(got, want) {
			t.Fatalf("alternate=%v: restored %v, want %v", alternate, got, want)
		}
	}
}

// #624: a kept window goes to host memory and back with the rest of its sequence.
func TestCausalSnapshotKeptWindow(t *testing.T) {
	const window, memory = 8, 64
	cache := NewSWAMemCache(window, memory, nil)
	cache.Init(&testBackend{}, ml.DTypeF16, 2, 1024, 16)
	cache.ResumeWindow(0, 0, 100)
	for p := int32(0); p < 280; p += 10 {
		fill(t, cache, 0, p, p+10)
	}
	for p := int32(280); p < 300; p++ {
		fill(t, cache, 0, p, p+1)
	}
	want := held(cache, 0)

	snap, err := cache.Snapshot(0)
	if err != nil {
		t.Fatal(err)
	}
	if snap.Len() != 300 || !snap.Resumable(100) || snap.Resumable(150) {
		t.Fatalf("Len %d, resumes at 100 %v, at 150 %v", snap.Len(), snap.Resumable(100), snap.Resumable(150))
	}
	if err := cache.RestoreSnapshot(1, snap); err != nil {
		t.Fatal(err)
	}
	if got := held(cache, 1); !slices.Equal(got, want) {
		t.Fatalf("restored %v, want %v", got, want)
	}
	if got := cache.ResumeWindow(1, 100, 200); got != 100 {
		t.Fatalf("the restored sequence resumes at %d, want 100", got)
	}
}

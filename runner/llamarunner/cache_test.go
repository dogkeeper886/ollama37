package llamarunner

import (
	"testing"
	"time"
)

func TestCountCommon(t *testing.T) {
	tests := []struct {
		name     string
		t1       []input
		t2       []input
		expected int
	}{
		{
			name:     "Equal",
			t1:       []input{{token: 1}, {token: 2}, {token: 3}},
			t2:       []input{{token: 1}, {token: 2}, {token: 3}},
			expected: 3,
		},
		{
			name:     "Prefix",
			t1:       []input{{token: 1}},
			t2:       []input{{token: 1}, {token: 2}, {token: 3}},
			expected: 1,
		},
		{
			name:     "Embeddings Prefix",
			t1:       []input{{embed: []float32{0.1, 0.2, 0.3}}},
			t2:       []input{{embed: []float32{0.1, 0.2, 0.3}}, {embed: []float32{0.4, 0.5, 0.6}}, {embed: []float32{0.7}}},
			expected: 1,
		},
		{
			name:     "Embeddings Prefix Partial",
			t1:       []input{{embed: []float32{0.1, 0.2, 0.3}}},
			t2:       []input{{embed: []float32{0.1, 0.2}}, {embed: []float32{0.4, 0.5, 0.6}}, {embed: []float32{0.7}}},
			expected: 0,
		},
		{
			name:     "Mixed",
			t1:       []input{{token: 1}, {embed: []float32{0.2, 0.3, 0.4}}},
			t2:       []input{{token: 1}, {embed: []float32{0.2, 0.3, 0.4}}, {token: 5}},
			expected: 2,
		},
		{
			name:     "Empty",
			t1:       []input{},
			t2:       []input{{token: 1}, {token: 2}, {token: 3}},
			expected: 0,
		},
		{
			name:     "Both Empty",
			t1:       []input{},
			t2:       []input{},
			expected: 0,
		},
	}

	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			result := countCommonPrefix(tt.t1, tt.t2)
			if result != tt.expected {
				t.Errorf("countCommonPrefix(%v, %v): have %v; want %v", tt.t1, tt.t2, result, tt.expected)
			}
		})
	}
}

func TestFindCacheSlot(t *testing.T) {
	type expected struct {
		result int
		len    int
	}

	tests := []struct {
		name    string
		cache   InputCache
		prompt  []input
		longest expected
		best    expected
	}{
		{
			name: "Empty",
			cache: InputCache{slots: []InputCacheSlot{
				{
					Id:       0,
					Inputs:   []input{},
					InUse:    false,
					lastUsed: time.Time{},
				},
				{
					Id:       1,
					Inputs:   []input{},
					InUse:    false,
					lastUsed: time.Time{},
				},
			}},
			prompt:  []input{{token: 1}},
			longest: expected{result: 0, len: 0},
			best:    expected{result: 0, len: 0},
		},
		{
			name: "Extend",
			cache: InputCache{slots: []InputCacheSlot{
				{
					Id:       0,
					Inputs:   []input{{token: 1}},
					InUse:    false,
					lastUsed: time.Now().Add(-time.Second),
				},
				{
					Id:       1,
					Inputs:   []input{{token: 1}, {token: 2}},
					InUse:    false,
					lastUsed: time.Now().Add(-2 * time.Second),
				},
			}},
			prompt:  []input{{token: 1}, {token: 2}},
			longest: expected{result: 1, len: 2},
			best:    expected{result: 1, len: 2},
		},
		{
			name: "New",
			cache: InputCache{slots: []InputCacheSlot{
				{
					Id:       0,
					Inputs:   []input{{token: 1}, {token: 2}},
					InUse:    false,
					lastUsed: time.Now().Add(-time.Second),
				},
				{
					Id:       1,
					Inputs:   []input{},
					InUse:    false,
					lastUsed: time.Time{},
				},
			}},
			prompt:  []input{{token: 2}},
			longest: expected{result: 0, len: 0},
			best:    expected{result: 1, len: 0},
		},
		{
			name: "Fork",
			cache: InputCache{
				slots: []InputCacheSlot{
					{
						Id:       0,
						Inputs:   []input{{token: 1}, {token: 2}},
						InUse:    false,
						lastUsed: time.Now().Add(-time.Second),
					},
					{
						Id:       1,
						Inputs:   []input{},
						InUse:    false,
						lastUsed: time.Time{},
					},
				},
			},
			prompt:  []input{{token: 1}},
			longest: expected{result: 0, len: 1},
			best:    expected{result: 1, len: 1},
		},
		{
			name: "Evict",
			cache: InputCache{slots: []InputCacheSlot{
				{
					Id:       0,
					Inputs:   []input{{token: 1}},
					InUse:    false,
					lastUsed: time.Now().Add(-time.Second),
				},
				{
					Id:       1,
					Inputs:   []input{{token: 1}, {token: 2}},
					InUse:    false,
					lastUsed: time.Now().Add(-2 * time.Second),
				},
			}},
			prompt:  []input{{token: 2}, {token: 3}},
			longest: expected{result: 0, len: 0},
			best:    expected{result: 1, len: 0},
		},
		{
			name: "In use",
			cache: InputCache{slots: []InputCacheSlot{
				{
					Id:       0,
					Inputs:   []input{{token: 1}, {token: 2}},
					InUse:    true,
					lastUsed: time.Now().Add(-time.Second),
				},
				{
					Id:       1,
					Inputs:   []input{{token: 1}},
					InUse:    false,
					lastUsed: time.Now().Add(-2 * time.Second),
				},
			}},
			prompt:  []input{{token: 1}, {token: 2}},
			longest: expected{result: 1, len: 1},
			best:    expected{result: 1, len: 2},
		},
	}

	for _, tt := range tests {
		t.Run("Longest-"+tt.name, func(t *testing.T) {
			result, resultLen, err := tt.cache.findLongestCacheSlot(tt.prompt)
			if err != nil {
				t.Errorf("findLongestCacheSlot: err %v", err)
			} else if result.Id != tt.longest.result || resultLen != tt.longest.len {
				t.Errorf("findLongestCacheSlot: slot have %v, want %v len have %v, want %v",
					result.Id, tt.longest.result, resultLen, tt.longest.len)
			}
		})
	}

	for _, tt := range tests {
		t.Run("Best-"+tt.name, func(t *testing.T) {
			result, resultLen, err := tt.cache.findBestCacheSlot(tt.prompt)
			if err != nil {
				t.Errorf("findBestCacheSlot: err %v", err)
			} else if result.Id != tt.best.result || resultLen != tt.best.len {
				t.Errorf("findBestCacheSlot: slot have %v, want %v len have %v, want %v",
					result.Id, tt.best.result, resultLen, tt.best.len)
			}
		})
	}
}

func TestShiftDiscard(t *testing.T) {
	tests := []struct {
		name     string
		numCtx   int
		numKeep  int
		inputLen int
		expected int
	}{
		{
			name:     "Shift",
			numCtx:   2048,
			numKeep:  5,
			inputLen: 2048,
			expected: 1021,
		},
		{
			name:     "Max Keep",
			numCtx:   2048,
			numKeep:  2047,
			inputLen: 2048,
			expected: 1,
		},
		{
			name:     "No Keep",
			numCtx:   2048,
			numKeep:  0,
			inputLen: 2048,
			expected: 1024,
		},
		{
			name:     "Truncate",
			numCtx:   2048,
			numKeep:  5,
			inputLen: 5000,
			expected: 3973,
		},
		{
			name:     "Truncate Keep",
			numCtx:   2048,
			numKeep:  2047,
			inputLen: 5000,
			expected: 2953,
		},
		{
			name:     "No Op",
			numCtx:   2048,
			numKeep:  5,
			inputLen: 512,
			expected: 0,
		},
	}

	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			c := InputCache{numCtx: tt.numCtx}
			result := c.ShiftDiscard(tt.inputLen, tt.numKeep)
			if result != tt.expected {
				t.Errorf("shiftDiscard(ctx: %v, keep: %v input: %v): have %v; want %v", tt.numCtx, tt.numKeep, tt.inputLen, result, tt.expected)
			}
		})
	}
}

// fakeHybridMemory models llama_memory_hybrid's recurrent seq_rm constraint:
// partial suffix removal fails when 0 < p0 < tailPos, and StateSeqSetPartial
// restores tailPos so KvCacheSeqRm(seqId, cpPos+1, -1) succeeds (#733).
type fakeHybridMemory struct {
	tailPos  map[int]int
	restored []int
}

func newFakeHybridMemory() *fakeHybridMemory {
	return &fakeHybridMemory{tailPos: make(map[int]int)}
}

func (f *fakeHybridMemory) KvCacheSeqRm(seqId int, p0 int, p1 int) bool {
	pos, ok := f.tailPos[seqId]
	if !ok {
		return true
	}
	if p0 == 0 && p1 == -1 {
		delete(f.tailPos, seqId)
		return true
	}
	if p0 > 0 && p0 <= pos {
		return false
	}
	return true
}

func (f *fakeHybridMemory) KvCacheSeqCp(srcSeqId int, dstSeqId int, p0 int, p1 int) {
	if pos, ok := f.tailPos[srcSeqId]; ok {
		f.tailPos[dstSeqId] = pos
	}
}

func (f *fakeHybridMemory) KvCacheCanShift() bool { return false }

func (f *fakeHybridMemory) KvCacheSeqAdd(seqId int, p0 int, p1 int, delta int) {}

func (f *fakeHybridMemory) StateSeqGetPartial(seqId int) []byte {
	pos, ok := f.tailPos[seqId]
	if !ok {
		return nil
	}
	return []byte{byte(pos >> 8), byte(pos)}
}

func (f *fakeHybridMemory) StateSeqSetPartial(seqId int, data []byte) bool {
	if len(data) != 2 {
		return false
	}
	pos := int(data[0])<<8 | int(data[1])
	f.tailPos[seqId] = pos
	f.restored = append(f.restored, pos)
	return true
}

func makeInputs(n int, base int) []input {
	out := make([]input, n)
	for i := range out {
		out[i] = input{token: base + i}
	}
	return out
}

func TestHybridCheckpointsRestoreOnPartialSeqRm(t *testing.T) {
	mem := newFakeHybridMemory()
	cache := &InputCache{
		numCtx:         4096,
		slots:          []InputCacheSlot{{Id: 0}},
		useCheckpoints: true,
		lc:             mem,
	}

	// Round 1: prefill 100 tokens, save prompt-end checkpoint at pos=99, then decode 30 tokens (pos=129).
	p1 := makeInputs(100, 1)
	slot, rem, err := cache.LoadCacheSlot(p1, true)
	if err != nil {
		t.Fatalf("round 1 LoadCacheSlot: %v", err)
	}
	if len(rem) != 100 {
		t.Fatalf("round 1 remaining = %d, want 100", len(rem))
	}
	slot.Inputs = append(slot.Inputs, rem...)
	mem.tailPos[0] = 99
	cache.SaveCheckpoint(slot, true)
	// Simulate 30 generated tokens advancing tailPos to 129.
	slot.Inputs = append(slot.Inputs, makeInputs(30, 1000)...)
	mem.tailPos[0] = 129
	slot.InUse = false

	// Round 2: prompt matches all 100 prompt-1 tokens, diverges at token 100 (e.g. stripped thinking).
	p2 := append(append([]input(nil), p1...), makeInputs(40, 2000)...)
	slot, rem, err = cache.LoadCacheSlot(p2, true)
	if err != nil {
		t.Fatalf("round 2 LoadCacheSlot: %v", err)
	}
	if len(slot.Inputs) != 100 || len(rem) != 40 {
		t.Fatalf("round 2 used=%d remaining=%d, want 100, 40", len(slot.Inputs), len(rem))
	}
	if len(mem.restored) != 1 || mem.restored[0] != 99 {
		t.Fatalf("restored checkpoints = %v, want [99]", mem.restored)
	}

	// Save round 2 prompt-end checkpoint at pos=139, decode 20 more tokens to pos=159.
	slot.Inputs = append(slot.Inputs, rem...)
	mem.tailPos[0] = 139
	cache.SaveCheckpoint(slot, true)
	slot.Inputs = append(slot.Inputs, makeInputs(20, 3000)...)
	mem.tailPos[0] = 159
	slot.InUse = false

	// Round 3: diverges earlier at token 50 (before any checkpoint) -> falls back to clearing slot.
	p3 := append(append([]input(nil), p1[:50]...), makeInputs(10, 4000)...)
	slot, rem, err = cache.LoadCacheSlot(p3, true)
	if err != nil {
		t.Fatalf("round 3 LoadCacheSlot: %v", err)
	}
	if len(slot.Inputs) != 0 || len(rem) != 60 {
		t.Fatalf("round 3 used=%d remaining=%d, want 0, 60", len(slot.Inputs), len(rem))
	}
	if len(slot.checkpoints) != 0 {
		t.Fatalf("round 3 checkpoints = %d, want 0 after fallback clear", len(slot.checkpoints))
	}
}

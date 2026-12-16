package kvcache

import (
	"errors"
	"math"
	"slices"
	"testing"

	"github.com/ollama/ollama/ml"
)

func newTestCache() *Recurrent {
	return NewRecurrentCache(RecurrentConfig{ConvDim: 1, ConvChannels: 2, RecurrentStateSize: 2})
}

func TestSlotCheckpointStoreBestIndex(t *testing.T) {
	store := newSlotCheckpointStore(2)
	store.record(10)
	store.record(20)

	_, pos, ok := store.bestIndex(15)
	if !ok || pos != 10 {
		t.Fatalf("expected best pos 10, got pos=%d ok=%v", pos, ok)
	}

	store.record(30) // overwrite oldest (10)

	if _, _, ok := store.bestIndex(15); ok {
		t.Fatalf("expected no checkpoint for targetPos=15 after overwrite")
	}

	_, pos, ok = store.bestIndex(40)
	if !ok || pos != 30 {
		t.Fatalf("expected best pos 30, got pos=%d ok=%v", pos, ok)
	}
}

func TestCachePrepareRestore(t *testing.T) {
	cache := newTestCache()
	cache.checkpointCount = 3
	cache.checkpoints = make(map[int]*slotCheckpointStore)
	cache.pendingRestore = make(map[int]checkpointRestore)

	cache.slotForSeq[1] = 0
	store := cache.checkpointStore(0)
	store.record(5)
	store.record(9)
	store.record(15)

	restorePos, ok := cache.PrepareRestore(1, 12)
	if !ok {
		t.Fatalf("expected restore ok")
	}
	if restorePos != 10 {
		t.Fatalf("expected restorePos 10, got %d", restorePos)
	}
	rest, ok := cache.pendingRestore[1]
	if !ok {
		t.Fatalf("expected pending restore entry")
	}
	if rest.pos != 9 {
		t.Fatalf("expected pending restore pos 9, got %d", rest.pos)
	}
}

func TestSlotCheckpointStorePruneAfter(t *testing.T) {
	store := newSlotCheckpointStore(3)
	store.record(10)
	store.record(20)
	store.record(30)

	store.pruneAfter(20)

	if store.lastPos != 20 {
		t.Fatalf("expected lastPos 20, got %d", store.lastPos)
	}

	_, pos, ok := store.bestIndex(25)
	if !ok || pos != 20 {
		t.Fatalf("expected best pos 20 after prune, got pos=%d ok=%v", pos, ok)
	}

	_, pos, ok = store.bestIndex(35)
	if !ok || pos != 20 {
		t.Fatalf("expected pruned best pos 20 for targetPos=35, got pos=%d ok=%v", pos, ok)
	}
}

func TestCacheRestoreRejectsIncompleteCheckpoint(t *testing.T) {
	cache := newTestCache()
	cache.checkpointCount = 3
	cache.checkpoints = make(map[int]*slotCheckpointStore)
	cache.pendingRestore = make(map[int]checkpointRestore)

	cache.slotForSeq[1] = 0
	cache.refCount = []int{1}
	cache.freeSlots = nil

	// Simulate layer 0 requires both conv and recurrent checkpoints.
	cache.convStates[0] = nil
	cache.recurrentStates[0] = nil

	store := cache.checkpointStore(0)
	idx := store.record(9)
	entry := &store.entries[idx]
	entry.conv = map[int]ml.Tensor{0: nil}
	// entry.recurrent intentionally missing

	cache.pendingRestore[1] = checkpointRestore{slot: 0, idx: idx, pos: 9}

	err := cache.Remove(1, 10, math.MaxInt32)
	if !errors.Is(err, ErrNotSupported) {
		t.Fatalf("expected ErrNotSupported for incomplete checkpoint, got %v", err)
	}
}

func TestCacheRestoreAcceptsCompleteCheckpoint(t *testing.T) {
	cache := newTestCache()
	cache.checkpointCount = 3
	cache.checkpoints = make(map[int]*slotCheckpointStore)
	cache.pendingRestore = make(map[int]checkpointRestore)

	cache.slotForSeq[1] = 0
	cache.refCount = []int{1}
	cache.freeSlots = nil

	store := cache.checkpointStore(0)
	idx := store.record(9)

	cache.pendingRestore[1] = checkpointRestore{slot: 0, idx: idx, pos: 9}

	restore := cache.pendingRestore[1]
	if !cache.restoreComplete(restore) {
		t.Fatalf("expected restoreComplete to return true for complete checkpoint")
	}
}

func TestCacheRecurrentStateShapeValidation(t *testing.T) {
	cache := newTestCache()
	_, err := cache.RecurrentState(nil, 0, 3)
	if !errors.Is(err, ErrInvalidRecurrentShape) {
		t.Fatalf("expected ErrInvalidRecurrentShape, got %v", err)
	}
}

func TestSlotCheckpointStoreShiftRange(t *testing.T) {
	store := newSlotCheckpointStore(5)
	store.record(1)
	store.record(4)
	store.record(7)
	store.record(10)

	store.shiftRange(2, 6)

	var positions []int32
	for i := range store.entries {
		if store.entries[i].pos >= 0 {
			positions = append(positions, store.entries[i].pos)
		}
	}
	slices.Sort(positions)

	want := []int32{1, 3, 6}
	if !slices.Equal(positions, want) {
		t.Fatalf("unexpected shifted positions: got=%v want=%v", positions, want)
	}
	if store.lastPos != 6 {
		t.Fatalf("expected lastPos 6, got %d", store.lastPos)
	}
}

func TestCacheRemoveMiddleShiftsCheckpoints(t *testing.T) {
	cache := newTestCache()
	cache.slotForSeq[1] = 0
	cache.refCount = []int{1}
	cache.pendingRestore[1] = checkpointRestore{slot: 0, idx: 0, pos: 1}

	store := cache.checkpointStore(0)
	store.record(1)
	store.record(4)
	store.record(7)
	store.record(10)

	if err := cache.Remove(1, 2, 6); err != nil {
		t.Fatalf("expected middle remove to succeed, got %v", err)
	}

	if _, ok := cache.pendingRestore[1]; ok {
		t.Fatalf("expected pending restore to be cleared after middle remove")
	}

	var positions []int32
	for i := range store.entries {
		if store.entries[i].pos >= 0 {
			positions = append(positions, store.entries[i].pos)
		}
	}
	slices.Sort(positions)

	want := []int32{1, 3, 6}
	if !slices.Equal(positions, want) {
		t.Fatalf("unexpected checkpoint positions after remove: got=%v want=%v", positions, want)
	}
}

func TestSlotCheckpointStoreRingBufferWrapAround(t *testing.T) {
	store := newSlotCheckpointStore(3)

	store.record(10)
	store.record(20)
	store.record(30)

	store.entries[0].conv = make(map[int]ml.Tensor)
	store.entries[0].conv[0] = nil
	store.entries[0].recurrent = make(map[int]ml.Tensor)
	store.entries[0].recurrent[0] = nil

	store.record(40)

	if store.entries[0].conv == nil {
		t.Fatalf("expected conv map to be preserved on reuse")
	}
	if store.entries[0].recurrent == nil {
		t.Fatalf("expected recurrent map to be preserved on reuse")
	}
	if store.entries[0].pos != 40 {
		t.Fatalf("expected entry 0 pos to be 40, got %d", store.entries[0].pos)
	}
}

func TestSlotCheckpointStoreFullCapacity(t *testing.T) {
	store := newSlotCheckpointStore(2)

	idx1 := store.record(10)
	idx2 := store.record(20)

	if idx1 != 0 || idx2 != 1 {
		t.Fatalf("expected indices 0, 1, got %d, %d", idx1, idx2)
	}
	if store.size != 2 {
		t.Fatalf("expected size 2, got %d", store.size)
	}

	_, pos1, ok1 := store.bestIndex(15)
	_, pos2, ok2 := store.bestIndex(25)

	if !ok1 || pos1 != 10 {
		t.Fatalf("expected best pos 10 for target 15, got pos=%d ok=%v", pos1, ok1)
	}
	if !ok2 || pos2 != 20 {
		t.Fatalf("expected best pos 20 for target 25, got pos=%d ok=%v", pos2, ok2)
	}
}

func TestSlotCheckpointStoreEmptyBuffer(t *testing.T) {
	store := newSlotCheckpointStore(0)

	idx := store.record(10)
	if idx != -1 {
		t.Fatalf("expected record to return -1 for empty buffer, got %d", idx)
	}

	_, _, ok := store.bestIndex(15)
	if ok {
		t.Fatalf("expected no checkpoint for empty buffer")
	}
}

func TestSlotCheckpointStorePruneAfterAll(t *testing.T) {
	store := newSlotCheckpointStore(3)
	store.record(10)
	store.record(20)
	store.record(30)

	store.pruneAfter(5)

	if store.size != 0 {
		t.Fatalf("expected size 0 after pruning all, got %d", store.size)
	}
	if store.lastPos != -1 {
		t.Fatalf("expected lastPos -1 after pruning all, got %d", store.lastPos)
	}

	_, _, ok := store.bestIndex(100)
	if ok {
		t.Fatalf("expected no checkpoint after pruning all")
	}
}

type checkpointPlacementBackend struct {
	testBackend
	inputCalls int
	layerCalls int
}

type checkpointPlacementContext struct {
	testContext
	b *checkpointPlacementBackend
}

func (b *checkpointPlacementBackend) NewContextSize(n int) ml.Context {
	return &checkpointPlacementContext{b: b}
}

func (c *checkpointPlacementContext) Input() ml.Context {
	c.b.inputCalls++
	return c
}

func (c *checkpointPlacementContext) Layer(int) ml.Context {
	c.b.layerCalls++
	return c
}

func TestCheckpointsAllocateLazilyInHostRAM(t *testing.T) {
	backend := &checkpointPlacementBackend{}
	cache := newTestCache()
	cache.Init(backend, ml.DTypeF16, 1, 64, 8)
	defer cache.Close()

	// Reserve pass must not pre-allocate checkpoint buffers.
	cache.reserveCheckpoints = true
	cache.captureConvCheckpoint(nil, 0, nil)
	cache.captureRecurrentCheckpoint(nil, 0, nil)
	if backend.inputCalls != 0 || backend.layerCalls != 0 {
		t.Fatalf("reserve allocated checkpoints: inputCalls=%d layerCalls=%d", backend.inputCalls, backend.layerCalls)
	}

	// Actual checkpoint allocation must use Input() (host RAM), never Layer() (GPU).
	entry := &checkpointEntry{pos: 16}
	if cache.ensureCheckpointConv(0, entry) == nil {
		t.Fatalf("expected conv checkpoint tensor")
	}
	if cache.ensureCheckpointRecurrent(0, entry) == nil {
		t.Fatalf("expected recurrent checkpoint tensor")
	}
	if backend.inputCalls != 2 || backend.layerCalls != 0 {
		t.Fatalf("expected 2 host-RAM Input() calls and 0 GPU Layer() calls, got input=%d layer=%d",
			backend.inputCalls, backend.layerCalls)
	}

	// Capture defers copies until FlushCheckpoints so no mid-graph CPU splits occur.
	cache.reserveCheckpoints = false
	cache.curSlots = []int{0}
	cache.curCheckpointPos = []int32{32}
	cache.curCheckpointTail = []bool{true}
	cache.captureConvCheckpoint(nil, 0, nil)
	cache.captureRecurrentCheckpoint(nil, 0, nil)
	if len(cache.pendingCheckpoints) != 2 {
		t.Fatalf("expected 2 deferred checkpoints before flush, got %d", len(cache.pendingCheckpoints))
	}
	cache.FlushCheckpoints(backend.NewContext())
	if len(cache.pendingCheckpoints) != 0 {
		t.Fatalf("expected 0 pending checkpoints after flush, got %d", len(cache.pendingCheckpoints))
	}
}

type asyncCheckpointBackend struct {
	testBackend
	hostCalls      int
	layerCalls     int
	asyncCopyCalls int
	forwardCalls   int
	syncCalls      int
}

type asyncCheckpointContext struct {
	testContext
	b *asyncCheckpointBackend
}

func (b *asyncCheckpointBackend) NewContext() ml.Context {
	return &asyncCheckpointContext{b: b}
}

func (b *asyncCheckpointBackend) NewContextSize(n int) ml.Context {
	return &asyncCheckpointContext{b: b}
}

func (b *asyncCheckpointBackend) Synchronize() {
	b.syncCalls++
}

func (c *asyncCheckpointContext) Host() ml.Context {
	c.b.hostCalls++
	return c
}

func (c *asyncCheckpointContext) Layer(int) ml.Context {
	c.b.layerCalls++
	return c
}

func (c *asyncCheckpointContext) Forward(tensors ...ml.Tensor) ml.Context {
	c.b.forwardCalls += len(tensors)
	return c
}

func (c *asyncCheckpointContext) CopyRowAsync(src ml.Tensor, slot int, dst ml.Tensor) {
	c.b.asyncCopyCalls++
}

func TestCheckpointsUsePinnedHostAndAsyncCopy(t *testing.T) {
	backend := &asyncCheckpointBackend{}
	cache := newTestCache()
	cache.Init(backend, ml.DTypeF16, 1, 64, 8)
	defer cache.Close()

	cache.reserveCheckpoints = false
	cache.curSlots = []int{0}
	cache.curCheckpointPos = []int32{32}
	cache.curCheckpointTail = []bool{true}
	cache.captureConvCheckpoint(nil, 0, nil)
	cache.captureRecurrentCheckpoint(nil, 0, nil)
	if backend.hostCalls != 2 || backend.layerCalls != 0 {
		t.Fatalf("expected 2 pinned Host() calls and 0 Layer() calls, got host=%d layer=%d",
			backend.hostCalls, backend.layerCalls)
	}

	cache.FlushCheckpoints(backend.NewContext())
	if backend.asyncCopyCalls != 2 || backend.forwardCalls != 0 {
		t.Fatalf("expected 2 async row copies and 0 graph Forward() calls, got async=%d forward=%d",
			backend.asyncCopyCalls, backend.forwardCalls)
	}
}

func TestUpdateConvStateSliceAndCheckpoint(t *testing.T) {
	backend := &asyncCheckpointBackend{}
	cache := NewRecurrentCache(RecurrentConfig{
		ConvDim:      3,
		ConvChannels: 10,
	})
	cache.Init(backend, ml.DTypeF16, 4, 64, 8)
	defer cache.Close()

	// Non-contiguous slots disable direct slice updates.
	cache.curSlots = []int{0, 2}
	cache.curSeqs = []int{0, 1}
	if cache.CanUpdateConvStateSlice() {
		t.Fatalf("expected CanUpdateConvStateSlice() == false for non-contiguous slots %v", cache.curSlots)
	}

	// Contiguous slots enable direct slice updates and deferred checkpoint capture.
	cache.curSlots = []int{1}
	cache.curSeqs = []int{0}
	cache.reserveCheckpoints = false
	cache.curCheckpointPos = []int32{32}
	cache.curCheckpointTail = []bool{true}
	if !cache.CanUpdateConvStateSlice() {
		t.Fatalf("expected CanUpdateConvStateSlice() == true for contiguous slot %v", cache.curSlots)
	}

	ctx := backend.NewContext()
	defer ctx.Close()
	sliceA := ctx.Zeros(ml.DTypeF32, 3, 4, 1)
	sliceB := ctx.Zeros(ml.DTypeF32, 3, 6, 1)
	cache.UpdateConvStateSlice(ctx, 0, 0, sliceA)
	cache.UpdateConvStateSlice(ctx, 0, 4, sliceB)
	if backend.forwardCalls != 2 {
		t.Fatalf("expected 2 Forward() calls for 2 conv slices, got %d", backend.forwardCalls)
	}

	cache.CaptureConvCheckpoint(ctx, 0)
	if len(cache.pendingCheckpoints) != 1 || cache.pendingCheckpoints[0].layer != 0 || cache.pendingCheckpoints[0].slot != 1 {
		t.Fatalf("unexpected pendingCheckpoints after CaptureConvCheckpoint: %+v", cache.pendingCheckpoints)
	}
}

package ggml

import (
	"math"
	"math/rand/v2"
	"testing"

	"github.com/ollama/ollama/ml"
)

func TestMoECacheLRU(t *testing.T) {
	// 8 experts, 4 cache slots, top_k=2.
	cache := newMoECachePureForTest(8, 4)
	if cache == nil {
		t.Fatal("newMoECachePureForTest returned nil")
	}
	defer cache.close()

	// Step 1: cold misses for [1, 3] -> slots 0, 1.
	if !cache.stepPureForTest([]int32{1, 3}) {
		t.Fatal("step 1 failed")
	}
	hits, misses, _, _, _ := cache.stats()
	if hits != 0 || misses != 2 {
		t.Fatalf("step 1 stats = (%d hits, %d misses), want (0, 2)", hits, misses)
	}

	// Step 2: [3, 5] -> 3 hits (touched), 5 misses -> slot 2.
	if !cache.stepPureForTest([]int32{3, 5}) {
		t.Fatal("step 2 failed")
	}
	hits, misses, _, _, _ = cache.stats()
	if hits != 1 || misses != 3 {
		t.Fatalf("step 2 stats = (%d hits, %d misses), want (1, 3)", hits, misses)
	}

	// Step 3: [1, 6] -> 1 hits (becomes fresher than 3/5), 6 misses -> fills slot 3.
	if !cache.stepPureForTest([]int32{1, 6}) {
		t.Fatal("step 3 failed")
	}
	sm := cache.hostSlotMapForTest()
	for _, e := range []int32{1, 3, 5, 6} {
		if sm[e] < 0 {
			t.Fatalf("expected expert %d cached after step 3, slot_map=%v", e, sm)
		}
	}

	// Step 4: [7, 3] -> 3 hits in Pass 1 (MUST NOT be evicted even though 3 was LRU!),
	// so 7 must evict 5 (next oldest after 3).
	if !cache.stepPureForTest([]int32{7, 3}) {
		t.Fatal("step 4 failed")
	}
	sm = cache.hostSlotMapForTest()
	if sm[3] < 0 || sm[7] < 0 {
		t.Fatalf("current-token experts 3 and 7 must both be cached, slot_map=%v", sm)
	}
	if sm[5] != -1 {
		t.Fatalf("expected LRU expert 5 to be evicted, slot_map=%v", sm)
	}

	// Step 5: full-capacity token [0, 2, 4, 6] (top_k == n_slots == 4):
	// 6 hits in Pass 1 and survives; 0, 2, 4 evict 1, 3, 7 without evicting each other.
	if !cache.stepPureForTest([]int32{0, 2, 4, 6}) {
		t.Fatal("step 5 failed")
	}
	sm = cache.hostSlotMapForTest()
	for _, e := range []int32{0, 2, 4, 6} {
		if sm[e] < 0 {
			t.Fatalf("expected expert %d cached after full-slot step, slot_map=%v", e, sm)
		}
	}

	// Step 6: out-of-range expert ID must fail cleanly.
	if cache.stepPureForTest([]int32{99, 0}) {
		t.Fatal("expected out-of-range expert ID to fail")
	}
}

func TestMoECacheMulmatIDEndToEnd(t *testing.T) {
	const (
		dIn      = 32
		dOut     = 16
		nExperts = 8
		nSlots   = 4
		topK     = 2
	)

	rng := rand.New(rand.NewPCG(780, 1))
	randFloats := func(n int) []float32 {
		out := make([]float32, n)
		for i := range out {
			out[i] = (rng.Float32()*2 - 1) * 0.5
		}
		return out
	}

	// Create a persistent host expert weight tensor [dIn, dOut, nExperts] on a backend.
	wData := randFloats(dIn * dOut * nExperts)
	wCtx := setup(t)
	b := wCtx.(*Context).b
	w := wCtx.FromFloats(wData, dIn, dOut, nExperts).(*Tensor)

	// Attach a dynamic MoE cache with 4 slots for 8 experts.
	cache, err := newMoECacheForTest(b, []*Tensor{w}, nSlots)
	if err != nil {
		t.Fatalf("newMoECacheForTest: %v", err)
	}
	defer cache.close()

	// Sequence of router scores designed to trigger cold misses, hits, and LRU evictions.
	routerSeq := [][]int{
		{0, 1},
		{1, 2},
		{2, 3},
		{0, 4}, // evicts 1? no, 0 hits, 4 fills/evicts
		{5, 6}, // evicts 2 entries
		{0, 5}, // hits both
		{7, 1}, // evicts LRU
		{3, 7}, // evicts LRU
		{7, 3}, // both hit
		{4, 2},
	}

	for stepIdx, chosen := range routerSeq {
		xData := randFloats(dIn)
		// Build router logits so TopK / Argsort(descending) selects chosen[0], chosen[1].
		logits := make([]float32, nExperts)
		for i := range logits {
			logits[i] = -10.0 - float32(i)*0.1
		}
		logits[chosen[0]] = 10.0
		logits[chosen[1]] = 9.0

		// 1. Reference uncached MulmatID.
		b.moeCache = nil
		refCtx := b.NewContext().Input()
		xRef := refCtx.FromFloats(xData, dIn, 1, 1)
		idsRef := refCtx.FromFloats(logits, nExperts, 1).TopK(refCtx, topK)
		outRef := w.MulmatID(refCtx, xRef, idsRef)
		refCtx.Forward(outRef).Compute(outRef)
		want := outRef.Floats()
		refCtx.Close()

		// 2. Cached MulmatID (decode: ids.ne[1] == 1).
		b.moeCache = cache
		cCtx := b.NewContext().Input()
		xC := cCtx.FromFloats(xData, dIn, 1, 1)
		idsC := cCtx.FromFloats(logits, nExperts, 1).TopK(cCtx, topK)
		outC := w.MulmatID(cCtx, xC, idsC)
		cCtx.Forward(outC).Compute(outC)
		got := outC.Floats()
		cCtx.Close()

		if len(got) != len(want) {
			t.Fatalf("step %d: len(got)=%d want %d", stepIdx, len(got), len(want))
		}
		for i := range want {
			if diff := math.Abs(float64(got[i] - want[i])); diff > 1e-4 {
				t.Fatalf("step %d elem %d: got %v, want %v (diff %v)", stepIdx, i, got[i], want[i], diff)
			}
		}
	}

	hits, misses, h2dBytes, evalCalls, _ := cache.stats()
	if evalCalls != uint64(len(routerSeq)) {
		t.Fatalf("evalCalls = %d, want %d", evalCalls, len(routerSeq))
	}
	if hits == 0 || misses == 0 || h2dBytes == 0 {
		t.Fatalf("unexpected cache stats: hits=%d misses=%d h2dBytes=%d", hits, misses, h2dBytes)
	}

	// 3. Prefill (ids.ne[1] == 3 > 1) must bypass cache and match uncached reference without incrementing stats.
	const nTok = 3
	xPre := randFloats(dIn * nTok)
	logitsPre := make([]float32, nExperts*nTok)
	for tok := range nTok {
		for e := range nExperts {
			logitsPre[tok*nExperts+e] = -10.0
		}
		logitsPre[tok*nExperts+(tok%nExperts)] = 10.0
		logitsPre[tok*nExperts+((tok+3)%nExperts)] = 9.0
	}

	b.moeCache = nil
	refPre := b.NewContext().Input()
	outRefPre := w.MulmatID(refPre, refPre.FromFloats(xPre, dIn, 1, nTok), refPre.FromFloats(logitsPre, nExperts, nTok).TopK(refPre, topK))
	refPre.Forward(outRefPre).Compute(outRefPre)
	wantPre := outRefPre.Floats()
	refPre.Close()

	b.moeCache = cache
	cPre := b.NewContext().Input()
	outCPre := w.MulmatID(cPre, cPre.FromFloats(xPre, dIn, 1, nTok), cPre.FromFloats(logitsPre, nExperts, nTok).TopK(cPre, topK))
	cPre.Forward(outCPre).Compute(outCPre)
	gotPre := outCPre.Floats()
	cPre.Close()
	b.moeCache = nil

	for i := range wantPre {
		if diff := math.Abs(float64(gotPre[i] - wantPre[i])); diff > 1e-4 {
			t.Fatalf("prefill elem %d: got %v, want %v", i, gotPre[i], wantPre[i])
		}
	}
	_, _, _, evalCallsAfter, _ := cache.stats()
	if evalCallsAfter != evalCalls {
		t.Fatalf("prefill should not invoke cache eval callback: evalCalls %d -> %d", evalCalls, evalCallsAfter)
	}

	// 4. Pipelined Context build: build ctx2 BEFORE ctx1.Compute() runs (mimics ollamarunner
	// forwardBatch(N+1) overlapping computeBatch(N)). Both must compute exact results without racing.
	b.moeCache = cache
	x1, x2 := randFloats(dIn), randFloats(dIn)
	l1 := make([]float32, nExperts)
	l2 := make([]float32, nExperts)
	for i := range nExperts {
		l1[i], l2[i] = -10.0, -10.0
	}
	l1[1], l1[6] = 10.0, 9.0
	l2[5], l2[0] = 10.0, 9.0

	c1 := b.NewContext().Input()
	out1 := w.MulmatID(c1, c1.FromFloats(x1, dIn, 1, 1), c1.FromFloats(l1, nExperts, 1).TopK(c1, topK))
	c1.Forward(out1)

	// Build c2 BEFORE c1 computes!
	c2 := b.NewContext().Input()
	out2 := w.MulmatID(c2, c2.FromFloats(x2, dIn, 1, 1), c2.FromFloats(l2, nExperts, 1).TopK(c2, topK))
	c2.Forward(out2)

	c1.Compute(out1)
	got1 := out1.Floats()
	c1.Close()

	c2.Compute(out2)
	got2 := out2.Floats()
	c2.Close()

	// Compare both against uncached reference.
	b.moeCache = nil
	for idx, tc := range []struct {
		x, l, got []float32
	}{{x1, l1, got1}, {x2, l2, got2}} {
		rc := b.NewContext().Input()
		ro := w.MulmatID(rc, rc.FromFloats(tc.x, dIn, 1, 1), rc.FromFloats(tc.l, nExperts, 1).TopK(rc, topK))
		rc.Forward(ro).Compute(ro)
		wantR := ro.Floats()
		rc.Close()
		for i := range wantR {
			if diff := math.Abs(float64(tc.got[i] - wantR[i])); diff > 1e-4 {
				t.Fatalf("pipelined ctx %d elem %d: got %v, want %v", idx, i, tc.got[i], wantR[i])
			}
		}
	}

	// Suppress unused import lint if ml is only used implicitly.
	var _ ml.Context = wCtx
}

func TestMoECacheCopyStreamHooks(t *testing.T) {
	const (
		dIn      = 32
		dOut     = 16
		nExperts = 8
		nSlots   = 4
		topK     = 2
	)

	rng := rand.New(rand.NewPCG(787, 1))
	randFloats := func(n int) []float32 {
		out := make([]float32, n)
		for i := range out {
			out[i] = (rng.Float32()*2 - 1) * 0.5
		}
		return out
	}

	wCtx := setup(t)
	b := wCtx.(*Context).b
	w := wCtx.FromFloats(randFloats(dIn*dOut*nExperts), dIn, dOut, nExperts).(*Tensor)
	wShared := wCtx.FromFloats(randFloats(dIn*dOut), dIn, dOut).(*Tensor)

	cache, err := newMoECacheForTest(b, []*Tensor{w}, nSlots)
	if err != nil {
		t.Fatalf("newMoECacheForTest: %v", err)
	}
	defer cache.close()
	cache.installCopyHooksForTest()

	runStep := func(chosen [2]int) {
		xData := randFloats(dIn)
		logits := make([]float32, nExperts)
		for i := range logits {
			logits[i] = -10.0
		}
		logits[chosen[0]] = 10.0
		logits[chosen[1]] = 9.0

		// Reference: uncached MulmatID + independent SharedMLP ordered between TopK and MulmatID.
		b.moeCache = nil
		refCtx := b.NewContext().Input()
		xRef2D := refCtx.FromFloats(xData, dIn, 1)
		idsRef := refCtx.FromFloats(logits, nExperts, 1).TopK(refCtx, topK)
		refCtx.Forward(idsRef)
		sharedRef := wShared.Mulmat(refCtx, xRef2D)
		refCtx.Forward(sharedRef)
		moeRef := w.MulmatID(refCtx, xRef2D.Reshape(refCtx, dIn, 1, 1), idsRef)
		outRef := moeRef.View(refCtx, 0, dOut).Add(refCtx, sharedRef)
		refCtx.Forward(outRef).Compute(outRef)
		want := outRef.Floats()
		refCtx.Close()

		// Cached with copy-stream hooks + SharedMLP between TopK and MulmatID.
		b.moeCache = cache
		cCtx := b.NewContext().Input()
		x2D := cCtx.FromFloats(xData, dIn, 1)
		idsC := cCtx.FromFloats(logits, nExperts, 1).TopK(cCtx, topK)
		cCtx.Forward(idsC)
		sharedC := wShared.Mulmat(cCtx, x2D)
		cCtx.Forward(sharedC)
		moeC := w.MulmatID(cCtx, x2D.Reshape(cCtx, dIn, 1, 1), idsC)
		outC := moeC.View(cCtx, 0, dOut).Add(cCtx, sharedC)
		cCtx.Forward(outC).Compute(outC)
		got := outC.Floats()
		cCtx.Close()
		b.moeCache = nil

		for i := range want {
			if diff := math.Abs(float64(got[i] - want[i])); diff > 1e-4 {
				t.Fatalf("elem %d: got %v, want %v (diff %v)", i, got[i], want[i], diff)
			}
		}
	}

	// Step 1: cold misses [1, 4] -> 2 expert copies + 1 slot_map copy = 3 set calls, 1 record call.
	runStep([2]int{1, 4})
	setCalls, recCalls, matched := cache.copyHookStatsForTest()
	_, _, _, _, copyTransfers := cache.stats()
	if setCalls != 3 || recCalls != 1 || !matched || copyTransfers != 1 {
		t.Fatalf("after miss step: set=%d rec=%d matched=%v transfers=%d, want (3, 1, true, 1)",
			setCalls, recCalls, matched, copyTransfers)
	}

	// Step 2: 100% cache hit [4, 1] -> zero additional copy_set / copy_record calls.
	runStep([2]int{4, 1})
	setCalls2, recCalls2, _ := cache.copyHookStatsForTest()
	_, _, _, _, copyTransfers2 := cache.stats()
	if setCalls2 != setCalls || recCalls2 != recCalls || copyTransfers2 != copyTransfers {
		t.Fatalf("all-hit step should not issue copy-stream transfers: (%d,%d,%d) -> (%d,%d,%d)",
			setCalls, recCalls, copyTransfers, setCalls2, recCalls2, copyTransfers2)
	}
}

func TestMoECachePrefillRingSlots(t *testing.T) {
	const layer = 465 << 20 // 465 MiB
	cases := []struct {
		bank, layer uint64
		want        int
	}{
		{0, layer, 0},
		{layer, 0, 0},
		{layer - 1, layer, 0},
		{layer, layer, 1},
		{2*layer - 1, layer, 1},
		{2 * layer, layer, 2},
		{10 * layer, layer, 2},
	}
	for _, tc := range cases {
		if got := prefillRingSlots(tc.bank, tc.layer); got != tc.want {
			t.Errorf("prefillRingSlots(%d, %d) = %d, want %d", tc.bank, tc.layer, got, tc.want)
		}
	}
}

func TestMoECachePrefillStagingAndInvalidation(t *testing.T) {
	const (
		dIn      = 32
		dOut     = 16
		nExperts = 8
		nSlots   = 4
		topK     = 2
		nTok     = 3
	)

	rng := rand.New(rand.NewPCG(802, 1))
	randFloats := func(n int) []float32 {
		out := make([]float32, n)
		for i := range out {
			out[i] = (rng.Float32()*2 - 1) * 0.5
		}
		return out
	}

	wCtx := setup(t)
	b := wCtx.(*Context).b
	w := wCtx.FromFloats(randFloats(dIn*dOut*nExperts), dIn, dOut, nExperts).(*Tensor)

	cache, err := newMoECacheForTest(b, []*Tensor{w}, nSlots)
	if err != nil {
		t.Fatalf("newMoECacheForTest: %v", err)
	}
	defer cache.close()

	// Install a test prefill plan hook and wire prefillStage = w.t (simulating the
	// staged GPU alias tensor on CPU backend) so we verify arm -> compute -> disarm -> invalidate.
	if devIdx := cache.installPrefillHookForTest(2, 1); devIdx < 0 {
		t.Fatal("installPrefillHookForTest failed")
	}
	bind := cache.byTensor[w.t]
	bind.prefillStage = w.t
	cache.byTensor[w.t] = bind

	// 1. Warm decode LRU with experts [0, 2] -> cached in slots 0, 1.
	xDec := randFloats(dIn)
	logitsDec := make([]float32, nExperts)
	for i := range logitsDec {
		logitsDec[i] = -10.0
	}
	logitsDec[0] = 10.0
	logitsDec[2] = 9.0

	b.moeCache = nil
	refDec := b.NewContext().Input()
	outRefDec := w.MulmatID(refDec, refDec.FromFloats(xDec, dIn, 1, 1), refDec.FromFloats(logitsDec, nExperts, 1).TopK(refDec, topK))
	refDec.Forward(outRefDec).Compute(outRefDec)
	wantDec := outRefDec.Floats()
	refDec.Close()

	b.moeCache = cache
	cDec := b.NewContext().Input()
	outCDec := w.MulmatID(cDec, cDec.FromFloats(xDec, dIn, 1, 1), cDec.FromFloats(logitsDec, nExperts, 1).TopK(cDec, topK))
	cDec.Forward(outCDec).Compute(outCDec)
	cDec.Close()

	sm := cache.hostSlotMapForTest()
	if sm[0] < 0 || sm[2] < 0 {
		t.Fatalf("expected experts 0 and 2 cached before prefill, slot_map=%v", sm)
	}
	if arm, disarm, _, _ := cache.prefillHookStatsForTest(); arm != 0 || disarm != 0 {
		t.Fatalf("decode should not arm prefill plan: arm=%d disarm=%d", arm, disarm)
	}

	// 2. Run prefill (ids.ne[1] == nTok > 1): must arm & disarm prefill plan, match reference,
	// and invalidate the decode LRU table so post-prefill decode reloads cleanly.
	xPre := randFloats(dIn * nTok)
	logitsPre := make([]float32, nExperts*nTok)
	for tok := range nTok {
		for e := range nExperts {
			logitsPre[tok*nExperts+e] = -10.0
		}
		logitsPre[tok*nExperts+(tok%nExperts)] = 10.0
		logitsPre[tok*nExperts+((tok+4)%nExperts)] = 9.0
	}

	b.moeCache = nil
	refPre := b.NewContext().Input()
	outRefPre := w.MulmatID(refPre, refPre.FromFloats(xPre, dIn, 1, nTok), refPre.FromFloats(logitsPre, nExperts, nTok).TopK(refPre, topK))
	refPre.Forward(outRefPre).Compute(outRefPre)
	wantPre := outRefPre.Floats()
	refPre.Close()

	b.moeCache = cache
	cPre := b.NewContext().Input()
	outCPre := w.MulmatID(cPre, cPre.FromFloats(xPre, dIn, 1, nTok), cPre.FromFloats(logitsPre, nExperts, nTok).TopK(cPre, topK))
	cPre.Forward(outCPre).Compute(outCPre)
	gotPre := outCPre.Floats()
	cPre.Close()

	for i := range wantPre {
		if diff := math.Abs(float64(gotPre[i] - wantPre[i])); diff > 1e-4 {
			t.Fatalf("prefill elem %d: got %v, want %v (diff %v)", i, gotPre[i], wantPre[i], diff)
		}
	}
	if arm, disarm, nLayers, nRing := cache.prefillHookStatsForTest(); arm != 1 || disarm != 1 || nLayers != 1 || nRing != 2 {
		t.Fatalf("prefill hook stats = (arm=%d disarm=%d layers=%d ring=%d), want (1,1,1,2)", arm, disarm, nLayers, nRing)
	}
	for e, s := range cache.hostSlotMapForTest() {
		if s != -1 {
			t.Fatalf("expected LRU invalidated after prefill, expert %d still at slot %d", e, s)
		}
	}

	// 3. Subsequent decode step on [0, 2] must reload cleanly and match reference.
	cDec2 := b.NewContext().Input()
	outCDec2 := w.MulmatID(cDec2, cDec2.FromFloats(xDec, dIn, 1, 1), cDec2.FromFloats(logitsDec, nExperts, 1).TopK(cDec2, topK))
	cDec2.Forward(outCDec2).Compute(outCDec2)
	gotDec2 := outCDec2.Floats()
	cDec2.Close()
	b.moeCache = nil

	for i := range wantDec {
		if diff := math.Abs(float64(gotDec2[i] - wantDec[i])); diff > 1e-4 {
			t.Fatalf("post-prefill decode elem %d: got %v, want %v (diff %v)", i, gotDec2[i], wantDec[i], diff)
		}
	}
}

func TestMoECacheFiddlerPromptWarmAndSlotMachine(t *testing.T) {
	// 8 experts, 4 slots, promo_budget = 2.
	cache := newMoECachePureForTest(8, 4)
	if cache == nil {
		t.Fatal("newMoECachePureForTest returned nil")
	}
	defer cache.close()

	if dev := cache.enableFiddlerForTest(nil, 2); dev < 0 {
		t.Fatal("enableFiddlerForTest failed")
	}

	// 1. Prompt prefill tally: experts 6 (8x -> 4.0), 2 (6x -> 3.0), 5 (4x -> 2.0), 1 (3x -> 1.5).
	cache.tallyPrefillIDsForTest([]int32{6, 6, 6, 6, 6, 6, 6, 6, 2, 2, 2, 2, 2, 2, 5, 5, 5, 5, 1, 1, 1})
	freq := cache.expFreqForTest()
	if math.Abs(float64(freq[6]-4.0)) > 1e-4 || freq[2] <= freq[5] || freq[5] <= freq[1] || freq[1] <= 1.0 || freq[0] != 0 {
		t.Fatalf("unexpected prefill normalized frequencies: %v", freq)
	}

	// 2. Token 1: promo not ready yet -> misses stay unmapped (-1), top-2 prompt experts (6, 2)
	//    enter LOADING (NOT RESIDENT), and endDecode records the promo event.
	cache.setPromoReadyForTest(false)
	cache.beginDecodeForTest()
	if !cache.stepPureForTest([]int32{0, 3}) {
		t.Fatal("token 1 step failed")
	}
	cache.endDecodeForTest()

	sm := cache.hostSlotMapForTest()
	for e, s := range sm {
		if s != -1 {
			t.Fatalf("LOADING slots must not be mapped prematurely: expert %d -> slot %d", e, s)
		}
	}
	states := cache.slotStatesForTest()
	loadingCount := 0
	for _, st := range states {
		if st == slotStateLoadingForTest {
			loadingCount++
		}
	}
	if loadingCount != 2 {
		t.Fatalf("expected 2 LOADING slots after token 1, got %d (%v)", loadingCount, states)
	}
	if rec, _ := cache.promoHookStatsForTest(); rec != 1 {
		t.Fatalf("expected 1 promo_record call, got %d", rec)
	}

	// 3. Token 2 while promo is STILL in flight (ready=false): must NOT commit LOADING or queue new promos.
	cache.beginDecodeForTest()
	if !cache.stepPureForTest([]int32{6, 2}) {
		t.Fatal("token 2 step failed")
	}
	cache.endDecodeForTest()
	if rec, _ := cache.promoHookStatsForTest(); rec != 1 {
		t.Fatalf("in-flight promo must suppress duplicate promo_record: got %d", rec)
	}
	if sm := cache.hostSlotMapForTest(); sm[6] != -1 || sm[2] != -1 {
		t.Fatalf("experts 6 and 2 must remain unmapped while promo is in flight: %v", sm)
	}

	// 4. Promo completes (ready=true): beginDecode commits 6 and 2 to RESIDENT; token 3 hits both
	//    and queues the next 2 empty slots (5 and 1) into LOADING.
	cache.setPromoReadyForTest(true)
	cache.beginDecodeForTest()
	sm = cache.hostSlotMapForTest()
	if sm[6] < 0 || sm[2] < 0 {
		t.Fatalf("expected experts 6 and 2 committed to RESIDENT, slot_map=%v", sm)
	}
	hitsBefore, _, _, _, _ := cache.stats()
	if !cache.stepPureForTest([]int32{6, 2}) {
		t.Fatal("token 3 step failed")
	}
	cache.endDecodeForTest()
	hitsAfter, _, _, _, _ := cache.stats()
	if hitsAfter-hitsBefore != 2 {
		t.Fatalf("expected 2 hits on committed experts [6, 2], got %d", hitsAfter-hitsBefore)
	}

	// Commit slots 2 & 3 (experts 5 and 1) so all 4 slots are RESIDENT.
	cache.beginDecodeForTest()
	sm = cache.hostSlotMapForTest()
	for _, e := range []int32{6, 2, 5, 1} {
		if sm[e] < 0 {
			t.Fatalf("expected all 4 top prompt experts resident, missing %d in %v", e, sm)
		}
	}
	cache.endDecodeForTest()

	// 5. Rebalance test: make uncached expert 7 hotter than coldest resident (expert 1, freq=1.0).
	//    At decode_steps==4 (after 1 step), freq[7]=1.0 <= 1.0*1.25+0.5=1.75 -> hysteresis holds.
	cache.beginDecodeForTest()
	if !cache.stepPureForTest([]int32{7, 6}) {
		t.Fatal("hysteresis step failed")
	}
	cache.endDecodeForTest()
	if _, _, reb := cache.fiddlerStats(); reb != 0 {
		t.Fatalf("expected hysteresis to hold at freq[7]=1.0 vs freq[1]=1.0, got rebalances=%d", reb)
	}
	//    Continue past decode_steps==8 (plus steps for DRAINING->EMPTY->LOADING and commit).
	for range 6 {
		cache.beginDecodeForTest()
		if !cache.stepPureForTest([]int32{7, 6}) {
			t.Fatal("rebalance step failed")
		}
		cache.endDecodeForTest()
	}
	// One more beginDecode commits any LOADING slot for expert 7.
	cache.beginDecodeForTest()
	cache.endDecodeForTest()
	_, promos, rebalances := cache.fiddlerStats()
	sm = cache.hostSlotMapForTest()
	if rebalances == 0 || sm[7] < 0 || sm[1] != -1 {
		t.Fatalf("expected hot expert 7 to replace cold resident 1: rebalances=%d promos=%d slot_map=%v",
			rebalances, promos, sm)
	}

	// 6. Arming prefill while a promo is in flight must call promo_sync before overwriting the slab.
	cache.invalidateAllForTest()
	cache.setPromoReadyForTest(false)
	cache.beginDecodeForTest()
	cache.stepPureForTest([]int32{6, 2})
	cache.endDecodeForTest()
	cache.armPrefillForTest(true)
	if _, syncs := cache.promoHookStatsForTest(); syncs != 1 {
		t.Fatalf("expected armPrefill(true) to call promo_sync once for in-flight promo, got %d", syncs)
	}
}

func TestMoECacheFiddlerCPUParityPatternA(t *testing.T) {
	const (
		dIn      = 32
		dFF      = 16
		nExperts = 8
		nSlots   = 4
		topK     = 3
	)

	rng := rand.New(rand.NewPCG(802, 2))
	randFloats := func(n int) []float32 {
		out := make([]float32, n)
		for i := range out {
			out[i] = (rng.Float32()*2 - 1) * 0.4
		}
		return out
	}

	wCtx := setup(t)
	b := wCtx.(*Context).b
	wGate := wCtx.FromFloats(randFloats(dIn*dFF*nExperts), dIn, dFF, nExperts).(*Tensor)
	wUp := wCtx.FromFloats(randFloats(dIn*dFF*nExperts), dIn, dFF, nExperts).(*Tensor)
	wDown := wCtx.FromFloats(randFloats(dFF*dIn*nExperts), dFF, dIn, nExperts).(*Tensor)

	cache, err := newMoECacheForTest(b, []*Tensor{wGate, wUp, wDown}, nSlots)
	if err != nil {
		t.Fatalf("newMoECacheForTest: %v", err)
	}
	defer cache.close()
	if cache.enableFiddlerForTest(b, 1) < 0 {
		t.Fatal("enableFiddlerForTest failed")
	}

	// Pre-populate expert 2 as RESIDENT so token [5, 2, 7] has 1 hit (slot 1) and 2 CPU misses (slots 0, 2).
	cache.tallyPrefillIDsForTest([]int32{2, 2, 2})
	cache.setPromoReadyForTest(true)
	cache.beginDecodeForTest()
	cache.stepPureForTest([]int32{2, 2, 2})
	cache.endDecodeForTest()
	cache.beginDecodeForTest() // commits expert 2 to RESIDENT

	xData := randFloats(dIn)
	chosen := []int32{5, 2, 7}
	if !cache.stepPureForTest(chosen) {
		t.Fatal("stepPureForTest failed")
	}

	for _, tc := range []struct {
		name  string
		gluOp int
		gelu  bool
	}{
		{"SWIGLU", gluOpSwigluForTest, false},
		{"GEGLU", gluOpGegluForTest, true},
	} {
		t.Run(tc.name, func(t *testing.T) {
			// Re-record pending misses for this subtest (runFiddlerCPUForTest clears pending_n_misses).
			cache.setPromoReadyForTest(false)
			if !cache.stepPureForTest(chosen) {
				t.Fatal("stepPureForTest failed")
			}

			// Reference uncached Gate + Up -> GLU -> Down on [5, 2, 7].
			logits := make([]float32, nExperts)
			for i := range logits {
				logits[i] = -10.0
			}
			logits[5], logits[2], logits[7] = 10.0, 9.0, 8.0
			refCtx := b.NewContext().Input()
			xRef := refCtx.FromFloats(xData, dIn, 1, 1)
			idsRef := refCtx.FromFloats(logits, nExperts, 1).TopK(refCtx, topK)
			gRef := wGate.MulmatID(refCtx, xRef, idsRef)
			uRef := wUp.MulmatID(refCtx, xRef, idsRef)
			var actRef ml.Tensor
			if tc.gelu {
				actRef = gRef.GELU(refCtx, uRef)
			} else {
				actRef = gRef.SILU(refCtx, uRef)
			}
			dRef := wDown.MulmatID(refCtx, actRef, idsRef)
			refCtx.Forward(dRef).Compute(dRef)
			want := dRef.Floats()
			refCtx.Close()

			got, outSlots := cache.runFiddlerCPUForTest(wGate, wUp, wDown, false, tc.gluOp, xData, topK)
			if len(outSlots) != 2 || outSlots[0] != 0 || outSlots[1] != 2 {
				t.Fatalf("outSlots = %v, want [0 2]", outSlots)
			}
			for m, k := range outSlots {
				for j := range dIn {
					gv := got[m*dIn+j]
					wv := want[k*dIn+j]
					if diff := math.Abs(float64(gv - wv)); diff > 1e-4 {
						t.Fatalf("slot %d elem %d: got %v, want %v (diff %v)", k, j, gv, wv, diff)
					}
				}
			}
		})
	}
}

func TestMoECacheFiddlerCPUParityPatternB(t *testing.T) {
	const (
		dIn      = 32
		dFF      = 16
		nExperts = 8
		nSlots   = 4
		topK     = 2
	)

	rng := rand.New(rand.NewPCG(802, 3))
	randFloats := func(n int) []float32 {
		out := make([]float32, n)
		for i := range out {
			out[i] = (rng.Float32()*2 - 1) * 0.4
		}
		return out
	}

	wCtx := setup(t)
	b := wCtx.(*Context).b
	wGateUp := wCtx.FromFloats(randFloats(dIn*(2*dFF)*nExperts), dIn, 2*dFF, nExperts).(*Tensor)
	wDown := wCtx.FromFloats(randFloats(dFF*dIn*nExperts), dFF, dIn, nExperts).(*Tensor)

	cache, err := newMoECacheForTest(b, []*Tensor{wGateUp, wDown}, nSlots)
	if err != nil {
		t.Fatalf("newMoECacheForTest: %v", err)
	}
	defer cache.close()
	if cache.enableFiddlerForTest(b, 1) < 0 {
		t.Fatal("enableFiddlerForTest failed")
	}

	xData := randFloats(dIn)
	chosen := []int32{3, 6}
	logits := make([]float32, nExperts)
	for i := range logits {
		logits[i] = -10.0
	}
	logits[3], logits[6] = 10.0, 9.0

	for _, swapped := range []bool{false, true} {
		name := "normal"
		if swapped {
			name = "swapped"
		}
		t.Run(name, func(t *testing.T) {
			cache.invalidateAllForTest()
			cache.setPromoReadyForTest(false)
			if !cache.stepPureForTest(chosen) {
				t.Fatal("stepPureForTest failed")
			}

			refCtx := b.NewContext().Input()
			xRef := refCtx.FromFloats(xData, dIn, 1, 1)
			idsRef := refCtx.FromFloats(logits, nExperts, 1).TopK(refCtx, topK)
			guRef := wGateUp.MulmatID(refCtx, xRef, idsRef)
			v0 := guRef.Slice(refCtx, 0, 0, dFF, 1)
			v1 := guRef.Slice(refCtx, 0, dFF, 2*dFF, 1)
			var actRef ml.Tensor
			if swapped {
				actRef = v1.GELU(refCtx, v0)
			} else {
				actRef = v0.GELU(refCtx, v1)
			}
			dRef := wDown.MulmatID(refCtx, actRef, idsRef)
			refCtx.Forward(dRef).Compute(dRef)
			want := dRef.Floats()
			refCtx.Close()

			got, outSlots := cache.runFiddlerCPUForTest(wGateUp, nil, wDown, swapped, gluOpGegluForTest, xData, topK)
			if len(outSlots) != 2 || outSlots[0] != 0 || outSlots[1] != 1 {
				t.Fatalf("outSlots = %v, want [0 1]", outSlots)
			}
			for m, k := range outSlots {
				for j := range dIn {
					gv := got[m*dIn+j]
					wv := want[k*dIn+j]
					if diff := math.Abs(float64(gv - wv)); diff > 1e-4 {
						t.Fatalf("slot %d elem %d: got %v, want %v (diff %v)", k, j, gv, wv, diff)
					}
				}
			}
		})
	}
}

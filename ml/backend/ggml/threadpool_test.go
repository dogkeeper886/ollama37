package ggml

import "testing"

func TestPersistentCPUThreadpoolLifecycle(t *testing.T) {
	initDevices()
	if len(cpus) == 0 {
		t.Skip("no CPU ggml device registered")
	}
	cpuBackend := backends[cpus[0]]
	if cpuBackend == nil {
		t.Skip("nil CPU backend")
	}

	// nThreads <= 1 returns nil without allocating a pool.
	if b, tp := acquireCPUThreadpool(cpuBackend, 1); b != nil || tp != nil {
		releaseCPUThreadpool(b, tp)
		t.Fatalf("expected nil threadpool for nThreads=1, got %v %v", b, tp)
	}

	// First acquire creates a persistent pool and sets refcount=1.
	b1, tp1 := acquireCPUThreadpool(cpuBackend, 4)
	if tp1 == nil {
		t.Fatal("expected non-nil persistent CPU threadpool for nThreads=4")
	}
	if b1 != cpuBackend {
		t.Fatalf("expected cpuBackend %v, got %v", cpuBackend, b1)
	}

	// Overlapping second acquire (e.g. alloc + commit) reuses the exact same pool.
	b2, tp2 := acquireCPUThreadpool(cpuBackend, 4)
	if tp2 != tp1 {
		releaseCPUThreadpool(b2, tp2)
		releaseCPUThreadpool(b1, tp1)
		t.Fatalf("expected overlapping acquire to reuse pool %p, got %p", tp1, tp2)
	}

	// Releasing one ref keeps the pool alive.
	releaseCPUThreadpool(b1, tp1)
	cpuThreadpoolMu.Lock()
	refsAfterFirst := cpuThreadpoolRefs
	poolAfterFirst := cpuThreadpool
	cpuThreadpoolMu.Unlock()
	if refsAfterFirst != 1 || poolAfterFirst != tp1 {
		releaseCPUThreadpool(b2, tp2)
		t.Fatalf("expected pool alive with refs=1, got refs=%d pool=%p", refsAfterFirst, poolAfterFirst)
	}

	// Releasing the final ref detaches and frees the pool cleanly.
	releaseCPUThreadpool(b2, tp2)
	cpuThreadpoolMu.Lock()
	refsAfterAll := cpuThreadpoolRefs
	poolAfterAll := cpuThreadpool
	cpuThreadpoolMu.Unlock()
	if refsAfterAll != 0 || poolAfterAll != nil {
		t.Fatalf("expected pool freed with refs=0, got refs=%d pool=%p", refsAfterAll, poolAfterAll)
	}

	// Re-acquiring after full close works with a different thread count.
	b3, tp3 := acquireCPUThreadpool(cpuBackend, 2)
	if tp3 == nil {
		t.Fatal("expected re-acquire after close to succeed")
	}
	releaseCPUThreadpool(b3, tp3)
}

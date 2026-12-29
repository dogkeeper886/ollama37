package common

import (
	"testing"
	"time"
)

func TestTelemetryLifecycle(t *testing.T) {
	var tel Telemetry

	tel.PrefillUpdate(0, 512, 1536, 2*time.Second)
	tel.PrefillUpdate(0, 1024, 1024, 6*time.Second)
	snap := tel.Snapshot()
	if snap.Prefill == nil || !snap.Prefill.Active {
		t.Fatalf("expected active prefill, got %+v", snap.Prefill)
	}
	// Recent interval: 512 tokens / 4s = 128 tok/s
	if snap.Prefill.TokensDone != 1024 || snap.Prefill.Remaining != 1024 || snap.Prefill.SpeedTPS != 128 {
		t.Fatalf("unexpected prefill snapshot: %+v", snap.Prefill)
	}

	tel.PrefillDone(0)
	tel.DecodeUpdate(0, 20, 2*time.Second)
	snap = tel.Snapshot()
	if snap.Prefill != nil {
		t.Fatalf("expected prefill cleared after PrefillDone, got %+v", snap.Prefill)
	}
	if snap.Decode == nil || !snap.Decode.Active || snap.Decode.TokensDone != 20 || snap.Decode.SpeedTPS != 10 {
		t.Fatalf("unexpected decode snapshot: %+v", snap.Decode)
	}

	tel.RecordHostCacheSave(4096, 8192)
	tel.RecordHostCacheLoad(2000)
	tel.RecordMTPDrafts(30, 18)
	tel.SeqDone(0)

	snap = tel.Snapshot()
	if snap.Prefill != nil || snap.Decode != nil {
		t.Fatalf("expected idle after SeqDone, got prefill=%+v decode=%+v", snap.Prefill, snap.Decode)
	}
	if snap.HostCacheSaves != 1 || snap.HostCacheSavedBytes != 4096 || snap.HostCacheUsedBytes != 8192 {
		t.Fatalf("unexpected host cache save metrics: %+v", snap)
	}
	if snap.HostCacheLoads != 1 || snap.HostCacheRestoredTokens != 2000 {
		t.Fatalf("unexpected host cache load metrics: %+v", snap)
	}
	if snap.MTPDraftsProposed != 30 || snap.MTPDraftsAccepted != 18 {
		t.Fatalf("unexpected mtp metrics: %+v", snap)
	}
}

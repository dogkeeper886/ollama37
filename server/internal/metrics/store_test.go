package metrics

import (
	"bytes"
	"strings"
	"testing"
	"time"
)

func TestStoreCompletionAndSessionBounds(t *testing.T) {
	s := NewStore(2)
	t0 := time.Date(2026, 12, 29, 12, 0, 0, 0, time.UTC)

	s.RecordCompletion(CompletionEvent{
		Model:           "qwen3.5:9b",
		SessionID:       "sess-a",
		Reason:          "stop",
		PromptTokens:    10000,
		CachedTokens:    1000,
		PrefillTokens:   9000,
		PrefillDuration: 30 * time.Second,
		DecodeTokens:    200,
		DecodeDuration:  10 * time.Second,
		LoadDuration:    12 * time.Second,
		CompletedAt:     t0,
	})
	s.RecordCompletion(CompletionEvent{
		Model:           "qwen3.5:9b",
		SessionID:       "sess-b",
		Reason:          "length",
		PromptTokens:    10500,
		CachedTokens:    10000,
		PrefillTokens:   500,
		PrefillDuration: 2 * time.Second,
		DecodeTokens:    100,
		DecodeDuration:  5 * time.Second,
		CompletedAt:     t0.Add(time.Minute),
	})
	// Third distinct session must evict the oldest ("sess-a").
	s.RecordCompletion(CompletionEvent{
		Model:           "gemma4:12b",
		SessionID:       "sess-c",
		Reason:          "stop",
		PromptTokens:    400,
		CachedTokens:    0,
		PrefillTokens:   400,
		PrefillDuration: time.Second,
		DecodeTokens:    50,
		DecodeDuration:  2 * time.Second,
		CompletedAt:     t0.Add(2 * time.Minute),
	})

	snap := s.Snapshot()
	if len(snap.Models) != 2 {
		t.Fatalf("models len = %d, want 2", len(snap.Models))
	}
	// Sorted alphabetically: gemma4:12b, qwen3.5:9b.
	qwen := snap.Models[1]
	if qwen.Model != "qwen3.5:9b" || qwen.Requests != 2 {
		t.Fatalf("unexpected qwen model totals: %+v", qwen)
	}
	if qwen.PromptTokens != 20500 || qwen.CachedTokens != 11000 || qwen.PrefillTokens != 9500 || qwen.DecodeTokens != 300 {
		t.Fatalf("token totals mismatch: %+v", qwen)
	}
	if qwen.Rereads != 1 || qwen.RereadSeconds != 30 {
		t.Fatalf("rereads = %d (%vs), want 1 (30s)", qwen.Rereads, qwen.RereadSeconds)
	}
	if qwen.RequestsByReason["stop"] != 1 || qwen.RequestsByReason["length"] != 1 {
		t.Fatalf("reasons = %+v, want stop=1 length=1", qwen.RequestsByReason)
	}

	if len(snap.Sessions) != 2 {
		t.Fatalf("sessions len = %d, want 2 (bounded)", len(snap.Sessions))
	}
	if snap.Sessions[0].SessionID != "sess-c" || snap.Sessions[1].SessionID != "sess-b" {
		t.Fatalf("expected sess-c then sess-b (sess-a evicted), got %+v", snap.Sessions)
	}
}

func TestObserveRunnerMonotonicAcrossRestart(t *testing.T) {
	s := NewStore(4)
	s.ObserveRunner(1, "gemma4:26b", RunnerSnapshot{
		HostCacheSaves:          2,
		HostCacheSavedBytes:     1024,
		HostCacheUsedBytes:      512,
		MTPDraftsProposed:       40,
		MTPDraftsAccepted:       25,
	})
	// Repeated scrape with same values must not double-count.
	s.ObserveRunner(1, "gemma4:26b", RunnerSnapshot{
		HostCacheSaves:          2,
		HostCacheSavedBytes:     1024,
		HostCacheUsedBytes:      512,
		MTPDraftsProposed:       40,
		MTPDraftsAccepted:       25,
	})
	s.DropRunner(1)
	// New runner instance after reload starts from 0 and adds 1 more save.
	s.ObserveRunner(2, "gemma4:26b", RunnerSnapshot{
		HostCacheSaves:          1,
		HostCacheSavedBytes:     256,
		HostCacheUsedBytes:      256,
		MTPDraftsProposed:       10,
		MTPDraftsAccepted:       7,
	})

	snap := s.Snapshot()
	m := snap.Models[0]
	if m.HostCacheSaves != 3 || m.HostCacheSavedBytes != 1280 || m.HostCacheUsedBytes != 256 {
		t.Fatalf("host cache mismatch: %+v", m)
	}
	if m.MTPDraftsProposed != 50 || m.MTPDraftsAccepted != 32 {
		t.Fatalf("mtp mismatch: %+v", m)
	}
}

func TestRenderPrometheus(t *testing.T) {
	s := NewStore(4)
	now := time.Date(2026, 12, 29, 12, 5, 0, 0, time.UTC)
	s.RecordCompletion(CompletionEvent{
		Model:           "qwen3.5:9b",
		SessionID:       "slot:0",
		Reason:          "stop",
		PromptTokens:    2410,
		CachedTokens:    2409,
		PrefillTokens:   1,
		PrefillDuration: 128 * time.Millisecond,
		DecodeTokens:    50,
		DecodeDuration:  4 * time.Second,
		CompletedAt:     now.Add(-10 * time.Second),
	})
	s.RecordModelLoad("qwen3.5:9b", 25*time.Second)

	var buf bytes.Buffer
	err := RenderPrometheus(&buf, PrometheusInput{
		Now:     now,
		Version: "2.3.10",
		Store:   s.Snapshot(),
		Errors:  ServerErrors{EvictionsTotal: 3},
		GPUs: []GPUState{
			{ID: "GPU-0", Name: "Tesla K80", VRAMTotal: 12000, VRAMUsed: 9000, VRAMFree: 3000, VRAMAccounted: 8800, VRAMUnaccounted: 200},
		},
		LoadedModels: []LoadedModelState{
			{Name: "qwen3.5:9b", Engine: "ollama", ContextLength: 8192, VRAMByGPU: map[string]uint64{"GPU-0": 8800}},
		},
		LivePrefill: &LivePrefill{
			Model:      "qwen3.5:9b",
			Active:     true,
			TokensDone: 1024,
			Remaining:  2048,
			ElapsedSec: 4.0,
			SpeedTPS:   256.0,
			UpdatedAt:  now.Add(-2 * time.Second),
		},
	})
	if err != nil {
		t.Fatalf("RenderPrometheus error: %v", err)
	}
	out := buf.String()
	for _, want := range []string{
		`ollama_prefill_active{model="qwen3.5:9b"} 1`,
		`ollama_prefill_elapsed_seconds{model="qwen3.5:9b"} 6`,
		`ollama_prefill_eta_seconds{model="qwen3.5:9b"} 6`,
		`ollama_decode_active 0`,
		`ollama_prompt_tokens_total{model="qwen3.5:9b"} 2410`,
		`ollama_prompt_cached_tokens_total{model="qwen3.5:9b"} 2409`,
		`ollama_prefill_tokens_total{model="qwen3.5:9b"} 1`,
		`ollama_evictions_total 3`,
		`ollama_model_vram_bytes{model="qwen3.5:9b",gpu="GPU-0"} 8800`,
		`ollama_gpu_vram_used_bytes{gpu="GPU-0",name="Tesla K80"} 9000`,
		`ollama_server_info{version="2.3.10"} 1`,
	} {
		if !strings.Contains(out, want) {
			t.Errorf("prometheus output missing %q\n---\n%s", want, out)
		}
	}
	if strings.Contains(out, "slot:0") {
		t.Errorf("prometheus output must not contain session_id label")
	}
}

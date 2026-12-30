package server

import (
	"context"
	"encoding/json"
	"net/http"
	"net/http/httptest"
	"strings"
	"testing"
	"time"

	"github.com/gin-gonic/gin"

	"github.com/ollama/ollama/llm"
	"github.com/ollama/ollama/ml"
	metricsstore "github.com/ollama/ollama/server/internal/metrics"
)

// TestAttributeGPUUsage covers the per-GPU attribution derived in
// attributeGPUUsage: physical used vs model-accounted, the unaccounted gap, the
// has-layers flag, and ghost detection (usage above idle on a layerless GPU).
func TestAttributeGPUUsage(t *testing.T) {
	const mib = uint64(1024 * 1024)

	gpus := []GPUMetrics{
		{ID: "model-gpu", VRAMTotal: 12000 * mib, VRAMFree: 2000 * mib},  // used 10000, has layers
		{ID: "ghost-gpu", VRAMTotal: 12000 * mib, VRAMFree: 11900 * mib}, // used 100, no layers -> ghost
		{ID: "idle-gpu", VRAMTotal: 12000 * mib, VRAMFree: 11996 * mib},  // used 4, below idle baseline
	}
	models := []ModelMetrics{
		{GPUs: []string{"model-gpu"}, VRAMByGPU: map[string]uint64{"model-gpu": 9800 * mib}},
	}

	attributeGPUUsage(gpus, models)

	model, ghost, idle := gpus[0], gpus[1], gpus[2]

	// Model GPU: accounted, with a small unaccounted remainder; not a ghost.
	if !model.HasModelLayers || model.Ghost {
		t.Errorf("model-gpu HasModelLayers=%v Ghost=%v; want true/false", model.HasModelLayers, model.Ghost)
	}
	if model.VRAMUsed != 10000*mib || model.VRAMAccounted != 9800*mib || model.VRAMUnaccounted != 200*mib {
		t.Errorf("model-gpu used=%d accounted=%d unaccounted=%d; want %d/%d/%d",
			model.VRAMUsed, model.VRAMAccounted, model.VRAMUnaccounted, 10000*mib, 9800*mib, 200*mib)
	}

	// Ghost GPU: usage above idle, no layers -> flagged; all of it unaccounted.
	if ghost.HasModelLayers || !ghost.Ghost {
		t.Errorf("ghost-gpu HasModelLayers=%v Ghost=%v; want false/true", ghost.HasModelLayers, ghost.Ghost)
	}
	if ghost.VRAMUnaccounted != 100*mib {
		t.Errorf("ghost-gpu unaccounted=%d; want %d", ghost.VRAMUnaccounted, 100*mib)
	}

	// Idle GPU: usage below the baseline -> not a ghost.
	if idle.HasModelLayers || idle.Ghost {
		t.Errorf("idle-gpu HasModelLayers=%v Ghost=%v; want false/false", idle.HasModelLayers, idle.Ghost)
	}
}

func TestMetricsAndPrometheusHandlers(t *testing.T) {
	gin.SetMode(gin.TestMode)
	sched := InitScheduler(t.Context())
	sched.getGpuFn = func(ctx context.Context, runners []ml.FilteredRunnerDiscovery) []ml.DeviceInfo {
		return nil
	}
	srv := &Server{sched: sched}

	// Record one request with explicit session header and one falling back to slot:2.
	cached := 2409
	req1 := httptest.NewRequest(http.MethodPost, "/api/chat", nil)
	req1.Header.Set("X-Ollama-Session-Id", "opencode-42")
	c1, _ := gin.CreateTestContext(httptest.NewRecorder())
	c1.Request = req1
	srv.recordCompletion(c1, "qwen3.5:9b", llm.CompletionResponse{
		Done:                  true,
		DoneReason:            llm.DoneReasonStop,
		PromptEvalCount:       2410,
		PromptEvalCachedCount: &cached,
		PromptPrefillCount:    1,
		PromptEvalDuration:    128 * time.Millisecond,
		EvalCount:             20,
		EvalDuration:          2 * time.Second,
		CacheSlot:             0,
	}, 0)

	zero := 0
	req2 := httptest.NewRequest(http.MethodPost, "/v1/messages", nil)
	c2, _ := gin.CreateTestContext(httptest.NewRecorder())
	c2.Request = req2
	srv.recordCompletion(c2, "qwen3.5:9b", llm.CompletionResponse{
		Done:                  true,
		DoneReason:            llm.DoneReasonLength,
		PromptEvalCount:       500,
		PromptEvalCachedCount: &zero,
		PromptPrefillCount:    500,
		PromptEvalDuration:    time.Second,
		EvalCount:             10,
		EvalDuration:          time.Second,
		CacheSlot:             2,
	}, 0)

	// Verify GET /api/metrics JSON preserves existing fields and adds tokens + sessions.
	wJSON := httptest.NewRecorder()
	cJSON, _ := gin.CreateTestContext(wJSON)
	cJSON.Request = httptest.NewRequest(http.MethodGet, "/api/metrics", nil)
	srv.MetricsHandler(cJSON)
	if wJSON.Code != http.StatusOK {
		t.Fatalf("GET /api/metrics status = %d, want 200", wJSON.Code)
	}
	var resp MetricsResponse
	if err := json.Unmarshal(wJSON.Body.Bytes(), &resp); err != nil {
		t.Fatalf("unmarshal /api/metrics: %v", err)
	}
	if len(resp.Tokens) != 1 || resp.Tokens[0].PromptTokens != 2910 || resp.Tokens[0].CachedTokens != 2409 || resp.Tokens[0].PrefillTokens != 501 {
		t.Fatalf("unexpected tokens: %+v", resp.Tokens)
	}
	if len(resp.Sessions) != 2 {
		t.Fatalf("expected 2 sessions, got %+v", resp.Sessions)
	}
	seen := map[string]bool{}
	for _, sess := range resp.Sessions {
		seen[sess.SessionID] = true
	}
	if !seen["opencode-42"] || !seen["slot:2"] {
		t.Fatalf("expected sessions opencode-42 and slot:2, got %+v", resp.Sessions)
	}

	// Verify GET /metrics Prometheus exposition contains per-model totals and no session_id labels.
	wProm := httptest.NewRecorder()
	cProm, _ := gin.CreateTestContext(wProm)
	cProm.Request = httptest.NewRequest(http.MethodGet, "/metrics", nil)
	srv.PrometheusMetricsHandler(cProm)
	if wProm.Code != http.StatusOK {
		t.Fatalf("GET /metrics status = %d, want 200", wProm.Code)
	}
	if ct := wProm.Header().Get("Content-Type"); !strings.HasPrefix(ct, "text/plain") {
		t.Fatalf("Content-Type = %q, want text/plain...", ct)
	}
	body := wProm.Body.String()
	for _, want := range []string{
		`ollama_prompt_tokens_total{model="qwen3.5:9b"} 2910`,
		`ollama_prompt_cached_tokens_total{model="qwen3.5:9b"} 2409`,
		`ollama_prefill_tokens_total{model="qwen3.5:9b"} 501`,
		`ollama_decode_tokens_total{model="qwen3.5:9b"} 30`,
		`ollama_requests_total{model="qwen3.5:9b",reason="stop"} 1`,
		`ollama_requests_total{model="qwen3.5:9b",reason="length"} 1`,
		`ollama_prefill_active 0`,
		`ollama_decode_active 0`,
	} {
		if !strings.Contains(body, want) {
			t.Errorf("GET /metrics missing %q\n%s", want, body)
		}
	}
	if strings.Contains(body, "opencode-42") || strings.Contains(body, "slot:2") {
		t.Errorf("GET /metrics must not leak session IDs into Prometheus labels")
	}

	// Ensure unused import check isn't tripped by verifying Snapshot type.
	var _ metricsstore.StoreSnapshot = sched.store.Snapshot()
}

func TestMetricsSkipsRunnersWhileModelLoading(t *testing.T) {
	gin.SetMode(gin.TestMode)
	sched := InitScheduler(t.Context())
	var sawRunners int
	sched.getGpuFn = func(ctx context.Context, runners []ml.FilteredRunnerDiscovery) []ml.DeviceInfo {
		sawRunners = len(runners)
		return []ml.DeviceInfo{
			{DeviceID: ml.DeviceID{ID: "GPU-0", Library: "CUDA"}, TotalMemory: 11 << 30, FreeMemory: 10 << 30},
		}
	}
	sched.loadedMu.Lock()
	sched.loaded["loaded-model"] = &runnerRef{}
	sched.activeLoading = &mockLlm{}
	sched.loadedMu.Unlock()

	srv := &Server{sched: sched}
	w := httptest.NewRecorder()
	c, _ := gin.CreateTestContext(w)
	c.Request = httptest.NewRequest(http.MethodGet, "/metrics", nil)
	srv.PrometheusMetricsHandler(c)
	if w.Code != http.StatusOK {
		t.Fatalf("GET /metrics status = %d, want 200", w.Code)
	}
	if sawRunners != 0 {
		t.Fatalf("expected 0 runners passed to getGpuFn while activeLoading != nil, got %d", sawRunners)
	}

	sched.loadedMu.Lock()
	sched.activeLoading = nil
	sched.loadedMu.Unlock()

	w2 := httptest.NewRecorder()
	c2, _ := gin.CreateTestContext(w2)
	c2.Request = httptest.NewRequest(http.MethodGet, "/metrics", nil)
	srv.PrometheusMetricsHandler(c2)
	if sawRunners != 1 {
		t.Fatalf("expected 1 runner passed to getGpuFn when idle, got %d", sawRunners)
	}
}

package server

import (
	"context"
	"fmt"
	"net/http"
	"strconv"
	"strings"
	"sync/atomic"
	"time"

	"github.com/gin-gonic/gin"

	"github.com/ollama/ollama/discover"
	"github.com/ollama/ollama/llm"
	"github.com/ollama/ollama/ml"
	metricsstore "github.com/ollama/ollama/server/internal/metrics"
)

// serverMetrics holds atomic counters for server-wide events that are otherwise
// only visible via logs. Counters are monotonic; handlers expose them as-is.
// Per-model / per-request metrics are snapshotted on demand from the scheduler
// and do not live here.
type serverMetrics struct {
	loadFailures    atomic.Uint64 // NewLlamaServer returned an error
	loadRequireFull atomic.Uint64 // Load returned ErrLoadRequiredFull and was surfaced to the user (not counting scheduler retries)
	loadOther       atomic.Uint64 // Load returned a non-ErrLoadRequiredFull error
	evictionsTotal  atomic.Uint64 // runner unloaded — counts both idle-timer expirations and make-room evictions
}

// LiveActivity captures any currently running prefill or decode phase.
type LiveActivity struct {
	Prefill *metricsstore.LivePrefill `json:"prefill,omitempty"`
	Decode  *metricsstore.LiveDecode  `json:"decode,omitempty"`
}

// MetricsResponse is the JSON payload returned by GET /api/metrics.
type MetricsResponse struct {
	GPUs     []GPUMetrics                 `json:"gpus"`
	Models   []ModelMetrics               `json:"models"`
	Errors   ErrorCounters                `json:"errors"`
	Totals   ServerTotals                 `json:"totals"`
	Tokens   []metricsstore.ModelTotals   `json:"tokens,omitempty"`
	Sessions []metricsstore.SessionTotals `json:"sessions,omitempty"`
	LastTurn *metricsstore.LastTurn       `json:"last_turn,omitempty"`
	Live     *LiveActivity                `json:"live,omitempty"`
}

type GPUMetrics struct {
	ID          string `json:"id"`
	Name        string `json:"name"`
	VRAMTotal   uint64 `json:"vram_total"`
	VRAMFree    uint64 `json:"vram_free,omitempty"`
	ComputeCap  string `json:"compute_cap,omitempty"` // e.g. "3.7"
	LibraryPath string `json:"library_path,omitempty"`

	// Allocation attribution (derived). VRAMUsed is the physical usage on the
	// device (total - free, from NVML). VRAMAccounted is the sum that loaded
	// models report placing here. VRAMUnaccounted = used - accounted is
	// allocation the model layout does not explain — CUDA primary contexts,
	// "ghost" allocations, or other processes sharing the device.
	VRAMUsed        uint64 `json:"vram_used,omitempty"`
	VRAMAccounted   uint64 `json:"vram_accounted,omitempty"`
	VRAMUnaccounted uint64 `json:"vram_unaccounted,omitempty"`
	// HasModelLayers is true when a loaded model placed layers on this device.
	// The labeled components of the unaccounted memory (context, cuBLAS) are
	// reported per model in ModelMetrics.VRAMBreakdown (#98), since they are
	// only measurable in the model-runner process.
	HasModelLayers bool `json:"has_model_layers"`
	// Ghost flags a device carrying physical usage above idle while holding no
	// model layers — the signature of the 93 MiB ghost allocation (#98/#138)
	// that wakes an otherwise-idle GPU. NOTE: VRAMUsed is physical and includes
	// any other process on the device, so treat Ghost as a flag to investigate,
	// not proof of an ollama-created context.
	Ghost bool `json:"ghost,omitempty"`
}

type ModelMetrics struct {
	Name          string                    `json:"name"`
	Engine        string                    `json:"engine"`                   // "ollama" | "llamacpp"
	GPUs          []string                  `json:"gpus"`                     // device IDs
	VRAMTotal     uint64                    `json:"vram_total"`               // sum across GPUs
	VRAMByGPU     map[string]uint64         `json:"vram_by_gpu,omitempty"`    // per-device total
	VRAMBreakdown map[string]*VRAMBreakdown `json:"vram_breakdown,omitempty"` // ollama engine only, keyed by device ID
	ContextLength int                       `json:"context_length,omitempty"`
}

// VRAMBreakdown decomposes VRAM usage into its three components. Only the Go
// engine (ollamaServer) tracks this; for llamacpp models it is omitted.
type VRAMBreakdown struct {
	Weights uint64 `json:"weights"`           // model weights on GPU
	KVCache uint64 `json:"kv_cache"`          // K/V attention cache
	Graph   uint64 `json:"graph"`             // scratch compute buffer
	Context uint64 `json:"context,omitempty"` // CUDA primary context + driver/kernel baseline (#98)
	Cublas  uint64 `json:"cublas,omitempty"`  // cuBLAS GEMM workspace (#98)
}

type ErrorCounters struct {
	LoadFailures    uint64 `json:"load_failures"`     // runner process creation failed
	LoadRequireFull uint64 `json:"load_require_full"` // model didn't fit, surfaced to user (excludes scheduler retries)
	LoadOther       uint64 `json:"load_other"`        // any other load error
	EvictionsTotal  uint64 `json:"evictions_total"`   // runner unloaded (idle OR make-room; see design notes)
}

type ServerTotals struct {
	LoadedModels int `json:"loaded_models"`
	GPUCount     int `json:"gpu_count"`
}

func (s *Server) collectMetricsSnapshot(ctx context.Context) ([]GPUMetrics, []ModelMetrics, *metricsstore.LivePrefill, *metricsstore.LiveDecode) {
	s.sched.loadedMu.Lock()
	loadingInFlight := s.sched.activeLoading != nil
	runners := make([]*runnerRef, 0, len(s.sched.loaded))
	for _, r := range s.sched.loaded {
		runners = append(runners, r)
	}
	s.sched.loadedMu.Unlock()

	// Discover GPUs via the scheduler's discovery hook, but never spawn
	// bootstrap CUDA runner subprocesses on /metrics scrapes (#801). While a
	// model load is in flight, skip querying runners too so /metrics reads the
	// cached snapshot without contending with active GPU allocations.
	discCtx, cancel := context.WithTimeout(discover.WithNoBootstrapRefresh(ctx), 2*time.Second)
	defer cancel()

	var runnersForDiscovery []ml.FilteredRunnerDiscovery
	if !loadingInFlight {
		runnersForDiscovery = make([]ml.FilteredRunnerDiscovery, 0, len(runners))
		for _, r := range runners {
			runnersForDiscovery = append(runnersForDiscovery, r)
		}
	}
	devices := s.sched.getGpuFn(discCtx, runnersForDiscovery)

	gpus := make([]GPUMetrics, 0, len(devices))
	for _, d := range devices {
		compute := ""
		// ComputeMajor == -1 means the backend didn't report capability;
		// real GPUs are always >= 1. Skip the "0.0" edge case.
		if d.ComputeMajor > 0 {
			compute = gpuComputeString(d.ComputeMajor, d.ComputeMinor)
		}
		libPath := ""
		if len(d.LibraryPath) > 0 {
			libPath = d.LibraryPath[0]
		}
		// Prefer the user-friendly Description (e.g. "Tesla K80") over the
		// backend's Name field, which is the runtime enumeration label
		// (e.g. "CUDA0"). Name is what humans look at when answering "what
		// hardware is this?" — Description matches that intent. Fall back
		// to Name if Description is empty (some backends may not set it).
		name := d.Description
		if name == "" {
			name = d.Name
		}
		gpus = append(gpus, GPUMetrics{
			ID:          d.DeviceID.ID,
			Name:        name,
			VRAMTotal:   d.TotalMemory,
			VRAMFree:    d.FreeMemory,
			ComputeCap:  compute,
			LibraryPath: libPath,
		})
	}

	models := make([]ModelMetrics, 0, len(runners))
	var livePrefill *metricsstore.LivePrefill
	var liveDecode *metricsstore.LiveDecode
	for _, r := range runners {
		if r.llama == nil || r.model == nil {
			continue
		}

		gpuIDs := make([]string, 0, len(r.gpus))
		vramByGPU := make(map[string]uint64, len(r.gpus))
		for _, g := range r.gpus {
			gpuIDs = append(gpuIDs, g.ID)
			vramByGPU[g.ID] = r.llama.VRAMByGPU(g)
		}

		m := ModelMetrics{
			Name:      r.model.ShortName,
			Engine:    r.llama.Engine(),
			GPUs:      gpuIDs,
			VRAMTotal: r.vramSize,
			VRAMByGPU: vramByGPU,
		}
		if r.Options != nil {
			m.ContextLength = r.Options.NumCtx
		}
		if mem := r.llama.MemoryBreakdown(); mem != nil {
			m.VRAMBreakdown = perGPUBreakdown(mem)
		}
		models = append(models, m)

		if lp, ld := s.sched.pollRunnerTelemetry(ctx, r); lp != nil || ld != nil {
			if lp != nil && (livePrefill == nil || lp.UpdatedAt.After(livePrefill.UpdatedAt)) {
				livePrefill = lp
			}
			if ld != nil && (liveDecode == nil || ld.UpdatedAt.After(liveDecode.UpdatedAt)) {
				liveDecode = ld
			}
		}
	}

	attributeGPUUsage(gpus, models)
	return gpus, models, livePrefill, liveDecode
}

func (s *Scheduler) snapshotRunnerTelemetry(r *runnerRef) {
	ctx, cancel := context.WithTimeout(context.Background(), 200*time.Millisecond)
	defer cancel()
	s.pollRunnerTelemetry(ctx, r)
}

func (s *Scheduler) pollRunnerTelemetry(ctx context.Context, r *runnerRef) (*metricsstore.LivePrefill, *metricsstore.LiveDecode) {
	if s == nil || r == nil || r.llama == nil || r.model == nil || r.loading {
		return nil, nil
	}
	pollCtx, cancel := context.WithTimeout(ctx, 500*time.Millisecond)
	defer cancel()
	snap, err := r.llama.RunnerMetrics(pollCtx)
	if err != nil || snap == nil {
		return nil, nil
	}
	rs := metricsstore.RunnerSnapshot{
		HostCacheSaves:          snap.HostCacheSaves,
		HostCacheSavedBytes:     snap.HostCacheSavedBytes,
		HostCacheLoads:          snap.HostCacheLoads,
		HostCacheRestoredTokens: snap.HostCacheRestoredTokens,
		HostCacheUsedBytes:      snap.HostCacheUsedBytes,
		MTPDraftsProposed:       snap.MTPDraftsProposed,
		MTPDraftsAccepted:       snap.MTPDraftsAccepted,
	}
	s.store.ObserveRunner(r.id, r.model.ShortName, rs)

	var lp *metricsstore.LivePrefill
	if snap.Prefill != nil && snap.Prefill.Active {
		lp = &metricsstore.LivePrefill{
			Model:      r.model.ShortName,
			Active:     true,
			TokensDone: snap.Prefill.TokensDone,
			Remaining:  snap.Prefill.Remaining,
			ElapsedSec: snap.Prefill.ElapsedSec,
			SpeedTPS:   snap.Prefill.SpeedTPS,
			UpdatedAt:  snap.Prefill.UpdatedAt,
		}
	}
	var ld *metricsstore.LiveDecode
	if snap.Decode != nil && snap.Decode.Active {
		ld = &metricsstore.LiveDecode{
			Model:      r.model.ShortName,
			Active:     true,
			TokensDone: snap.Decode.TokensDone,
			ElapsedSec: snap.Decode.ElapsedSec,
			SpeedTPS:   snap.Decode.SpeedTPS,
			UpdatedAt:  snap.Decode.UpdatedAt,
		}
	}
	return lp, ld
}

func (s *Server) recordCompletion(c *gin.Context, modelName string, cr llm.CompletionResponse, loadDur time.Duration) {
	if s == nil || s.sched == nil || s.sched.store == nil {
		return
	}
	sessionID := ""
	if c != nil {
		sessionID = strings.TrimSpace(c.GetHeader("X-Ollama-Session-Id"))
	}
	if sessionID == "" {
		sessionID = fmt.Sprintf("slot:%d", cr.CacheSlot)
	}
	cached := 0
	if cr.PromptEvalCachedCount != nil {
		cached = max(0, *cr.PromptEvalCachedCount)
	}
	prefill := cr.PromptPrefillCount
	if prefill <= 0 && cr.PromptEvalCount > cached {
		prefill = cr.PromptEvalCount - cached
	}
	s.sched.store.RecordCompletion(metricsstore.CompletionEvent{
		Model:           modelName,
		SessionID:       sessionID,
		Reason:          cr.DoneReason.String(),
		PromptTokens:    cr.PromptEvalCount,
		CachedTokens:    cached,
		PrefillTokens:   prefill,
		PrefillDuration: cr.PromptEvalDuration,
		DecodeTokens:    cr.EvalCount,
		DecodeDuration:  cr.EvalDuration,
		LoadDuration:    loadDur,
		CompletedAt:     time.Now(),
	})
}

func (s *Server) recordClientAbort(modelName string) {
	if s == nil || s.sched == nil || s.sched.store == nil {
		return
	}
	s.sched.store.RecordClientAbort(modelName)
}

func (s *Server) MetricsHandler(c *gin.Context) {
	gpus, models, livePrefill, liveDecode := s.collectMetricsSnapshot(c.Request.Context())
	storeSnap := s.sched.store.Snapshot()

	var live *LiveActivity
	if livePrefill != nil || liveDecode != nil {
		live = &LiveActivity{Prefill: livePrefill, Decode: liveDecode}
	}

	c.JSON(http.StatusOK, MetricsResponse{
		GPUs:     gpus,
		Models:   models,
		Errors:   s.sched.metrics.snapshot(),
		Totals:   ServerTotals{LoadedModels: len(models), GPUCount: len(gpus)},
		Tokens:   storeSnap.Models,
		Sessions: storeSnap.Sessions,
		LastTurn: storeSnap.LastTurn,
		Live:     live,
	})
}

func (m *serverMetrics) snapshot() ErrorCounters {
	if m == nil {
		return ErrorCounters{}
	}
	return ErrorCounters{
		LoadFailures:    m.loadFailures.Load(),
		LoadRequireFull: m.loadRequireFull.Load(),
		LoadOther:       m.loadOther.Load(),
		EvictionsTotal:  m.evictionsTotal.Load(),
	}
}

// attributeGPUUsage fills the derived per-GPU attribution fields (VRAMUsed,
// VRAMAccounted, VRAMUnaccounted, HasModelLayers, Ghost) in place, from physical
// device usage and what loaded models report placing on each device. A device
// carrying usage above idle while holding no model layers is flagged as a ghost
// to investigate (#98/#138). VRAMUsed is physical, so it includes any other
// process on the device — Ghost is a flag, not proof of an ollama context.
func attributeGPUUsage(gpus []GPUMetrics, models []ModelMetrics) {
	const idleBaselineBytes = 20 * 1024 * 1024 // K80 idle is ~4 MiB; allow margin
	accountedByGPU := make(map[string]uint64, len(gpus))
	layersByGPU := make(map[string]bool, len(gpus))
	for _, m := range models {
		for id, v := range m.VRAMByGPU {
			accountedByGPU[id] += v
		}
		for _, id := range m.GPUs {
			layersByGPU[id] = true
		}
	}
	for i := range gpus {
		g := &gpus[i]
		if g.VRAMTotal > g.VRAMFree {
			g.VRAMUsed = g.VRAMTotal - g.VRAMFree
		}
		g.VRAMAccounted = accountedByGPU[g.ID]
		if g.VRAMUsed > g.VRAMAccounted {
			g.VRAMUnaccounted = g.VRAMUsed - g.VRAMAccounted
		}
		g.HasModelLayers = layersByGPU[g.ID]
		if !g.HasModelLayers && g.VRAMUsed > idleBaselineBytes {
			g.Ghost = true
		}
	}
}

// perGPUBreakdown returns per-device weights/cache/graph. Multi-GPU layouts
// keep device-level attribution so callers can answer "how much weight memory
// is on GPU 0" — the reason this endpoint exists.
func perGPUBreakdown(mem *ml.BackendMemory) map[string]*VRAMBreakdown {
	if mem == nil || len(mem.GPUs) == 0 {
		return nil
	}
	out := make(map[string]*VRAMBreakdown, len(mem.GPUs))
	for _, g := range mem.GPUs {
		b := &VRAMBreakdown{Graph: g.Graph, Context: g.Context, Cublas: g.Cublas}
		for _, w := range g.Weights {
			b.Weights += w
		}
		for _, c := range g.Cache {
			b.KVCache += c
		}
		out[g.DeviceID.ID] = b
	}
	return out
}

func gpuComputeString(major, minor int) string {
	return strconv.Itoa(major) + "." + strconv.Itoa(minor)
}

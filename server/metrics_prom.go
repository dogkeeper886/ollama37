package server

import (
	"net/http"
	"time"

	"github.com/gin-gonic/gin"

	metricsstore "github.com/ollama/ollama/server/internal/metrics"
	"github.com/ollama/ollama/version"
)

// PrometheusMetricsHandler serves GET /metrics in Prometheus 0.0.4 text exposition format.
func (s *Server) PrometheusMetricsHandler(c *gin.Context) {
	gpus, models, livePrefill, liveDecode := s.collectMetricsSnapshot(c.Request.Context())
	errs := s.sched.metrics.snapshot()

	gpuStates := make([]metricsstore.GPUState, 0, len(gpus))
	for _, g := range gpus {
		gpuStates = append(gpuStates, metricsstore.GPUState{
			ID:              g.ID,
			Name:            g.Name,
			VRAMTotal:       g.VRAMTotal,
			VRAMUsed:        g.VRAMUsed,
			VRAMFree:        g.VRAMFree,
			VRAMAccounted:   g.VRAMAccounted,
			VRAMUnaccounted: g.VRAMUnaccounted,
			Ghost:           g.Ghost,
		})
	}

	loadedModels := make([]metricsstore.LoadedModelState, 0, len(models))
	for _, m := range models {
		loadedModels = append(loadedModels, metricsstore.LoadedModelState{
			Name:          m.Name,
			Engine:        m.Engine,
			ContextLength: m.ContextLength,
			VRAMByGPU:     m.VRAMByGPU,
		})
	}

	c.Header("Content-Type", "text/plain; version=0.0.4; charset=utf-8")
	c.Status(http.StatusOK)
	_ = metricsstore.RenderPrometheus(c.Writer, metricsstore.PrometheusInput{
		Now:     time.Now(),
		Version: version.Version,
		Store:   s.sched.store.Snapshot(),
		Errors: metricsstore.ServerErrors{
			LoadFailures:    errs.LoadFailures,
			LoadRequireFull: errs.LoadRequireFull,
			LoadOther:       errs.LoadOther,
			EvictionsTotal:  errs.EvictionsTotal,
		},
		GPUs:         gpuStates,
		LoadedModels: loadedModels,
		LivePrefill:  livePrefill,
		LiveDecode:   liveDecode,
	})
}

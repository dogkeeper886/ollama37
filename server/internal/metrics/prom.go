package metrics

import (
	"fmt"
	"io"
	"sort"
	"strconv"
	"strings"
	"time"
)

// GPUState is a transport-neutral snapshot of one GPU for Prometheus rendering.
type GPUState struct {
	ID              string
	Name            string
	VRAMTotal       uint64
	VRAMUsed        uint64
	VRAMFree        uint64
	VRAMAccounted   uint64
	VRAMUnaccounted uint64
	Ghost           bool
}

// LoadedModelState describes one currently resident model for Prometheus gauges.
type LoadedModelState struct {
	Name          string
	Engine        string
	ContextLength int
	VRAMByGPU     map[string]uint64
}

// ServerErrors holds monotonic server-wide load and eviction counters.
type ServerErrors struct {
	LoadFailures    uint64
	LoadRequireFull uint64
	LoadOther       uint64
	EvictionsTotal  uint64
}

// PrometheusInput bundles everything needed to render GET /metrics in one pass.
type PrometheusInput struct {
	Now          time.Time
	Version      string
	Store        StoreSnapshot
	Errors       ServerErrors
	GPUs         []GPUState
	LoadedModels []LoadedModelState
	LivePrefill  *LivePrefill
	LiveDecode   *LiveDecode
}

type labelPair struct {
	k string
	v string
}

type sample struct {
	labels []labelPair
	value  float64
}

// RenderPrometheus writes Prometheus 0.0.4 text exposition format with zero
// external dependencies.
func RenderPrometheus(w io.Writer, in PrometheusInput) error {
	now := in.Now
	if now.IsZero() {
		now = time.Now()
	}

	var b strings.Builder

	writeMetric := func(name, kind, help string, samples []sample) {
		fmt.Fprintf(&b, "# HELP %s %s\n", name, help)
		fmt.Fprintf(&b, "# TYPE %s %s\n", name, kind)
		for _, s := range samples {
			b.WriteString(name)
			writeLabels(&b, s.labels)
			b.WriteByte(' ')
			b.WriteString(strconv.FormatFloat(s.value, 'g', -1, 64))
			b.WriteByte('\n')
		}
	}

	// Live prefill / decode gauges (always emit a 0 sample when idle so Grafana
	// stat and timeseries panels stay continuous without gaps).
	prefill := in.LivePrefill
	if prefill != nil && (!prefill.Active || (!prefill.UpdatedAt.IsZero() && now.Sub(prefill.UpdatedAt) > LiveIdleAfter)) {
		prefill = nil
	}
	decode := in.LiveDecode
	if decode != nil && (!decode.Active || (!decode.UpdatedAt.IsZero() && now.Sub(decode.UpdatedAt) > LiveIdleAfter)) {
		decode = nil
	}

	var pm []labelPair
	var prefillActive, prefillDone, prefillRem, prefillElapsed, prefillSpeed, prefillETA float64
	if prefill != nil {
		if prefill.Model != "" {
			pm = []labelPair{{k: "model", v: prefill.Model}}
		}
		since := 0.0
		if !prefill.UpdatedAt.IsZero() {
			since = max(0.0, now.Sub(prefill.UpdatedAt).Seconds())
		}
		prefillActive = 1
		prefillDone = float64(prefill.TokensDone)
		prefillRem = float64(prefill.Remaining)
		prefillElapsed = prefill.ElapsedSec + since
		prefillSpeed = prefill.SpeedTPS
		if prefillSpeed > 0 {
			prefillETA = max(0.0, prefillRem/prefillSpeed-since)
		}
	}
	writeMetric("ollama_prefill_active", "gauge", "1 while a prompt is being read.", []sample{{labels: pm, value: prefillActive}})
	writeMetric("ollama_prefill_tokens_done", "gauge", "Uncached prompt tokens read so far in the active request.", []sample{{labels: pm, value: prefillDone}})
	writeMetric("ollama_prefill_tokens_remaining", "gauge", "Uncached prompt tokens remaining in the active request.", []sample{{labels: pm, value: prefillRem}})
	writeMetric("ollama_prefill_elapsed_seconds", "gauge", "Seconds spent reading the active prompt.", []sample{{labels: pm, value: prefillElapsed}})
	writeMetric("ollama_prefill_tokens_per_second", "gauge", "Recent prefill rate in tokens per second.", []sample{{labels: pm, value: prefillSpeed}})
	writeMetric("ollama_prefill_eta_seconds", "gauge", "Estimated seconds remaining to finish prefill.", []sample{{labels: pm, value: prefillETA}})

	var dm []labelPair
	var decodeActive, decodeDone, decodeElapsed, decodeSpeed float64
	if decode != nil {
		if decode.Model != "" {
			dm = []labelPair{{k: "model", v: decode.Model}}
		}
		since := 0.0
		if !decode.UpdatedAt.IsZero() {
			since = max(0.0, now.Sub(decode.UpdatedAt).Seconds())
		}
		decodeActive = 1
		decodeDone = float64(decode.TokensDone)
		decodeElapsed = decode.ElapsedSec + since
		decodeSpeed = decode.SpeedTPS
	}
	writeMetric("ollama_decode_active", "gauge", "1 while a reply is being generated.", []sample{{labels: dm, value: decodeActive}})
	writeMetric("ollama_decode_tokens_done", "gauge", "Tokens generated so far in the active request.", []sample{{labels: dm, value: decodeDone}})
	writeMetric("ollama_decode_elapsed_seconds", "gauge", "Seconds spent generating the active reply.", []sample{{labels: dm, value: decodeElapsed}})
	writeMetric("ollama_decode_tokens_per_second", "gauge", "Recent generation rate in tokens per second.", []sample{{labels: dm, value: decodeSpeed}})

	// Last finished turn.
	if lt := in.Store.LastTurn; lt != nil {
		tl := []labelPair{{k: "model", v: lt.Model}, {k: "reason", v: lt.Reason}}
		writeMetric("ollama_last_turn_timestamp_seconds", "gauge", "Unix timestamp when the last request completed.", []sample{{labels: tl, value: lt.TimestampSeconds}})
		writeMetric("ollama_last_turn_prompt_tokens", "gauge", "Whole prompt token count of the last completed request.", []sample{{labels: tl, value: float64(lt.PromptTokens)}})
		writeMetric("ollama_last_turn_cached_tokens", "gauge", "Prompt tokens reused from cache in the last completed request.", []sample{{labels: tl, value: float64(lt.CachedTokens)}})
		writeMetric("ollama_last_turn_prefill_tokens", "gauge", "Uncached prompt tokens prefilled in the last completed request.", []sample{{labels: tl, value: float64(lt.PrefillTokens)}})
		writeMetric("ollama_last_turn_prefill_seconds", "gauge", "Seconds spent prefilling the last completed request.", []sample{{labels: tl, value: lt.PrefillSeconds}})
		writeMetric("ollama_last_turn_decode_tokens", "gauge", "Tokens generated by the last completed request.", []sample{{labels: tl, value: float64(lt.DecodeTokens)}})
		writeMetric("ollama_last_turn_decode_seconds", "gauge", "Seconds spent generating the last completed request.", []sample{{labels: tl, value: lt.DecodeSeconds}})
		writeMetric("ollama_last_turn_model_load_seconds", "gauge", "Model load seconds attributed to the last completed request.", []sample{{labels: tl, value: lt.ModelLoadSeconds}})
	}

	// Per-model monotonic counters.
	if len(in.Store.Models) > 0 {
		var reqSamples, promptSamples, cachedSamples, prefillTokSamples, prefillSecSamples []sample
		var decodeTokSamples, decodeSecSamples, rereadSamples, rereadSecSamples []sample
		var loadSamples, abortSamples []sample
		var hcSaveSamples, hcBytesSamples, hcLoadSamples, hcRestoredSamples, hcUsedSamples []sample
		var mtpPropSamples, mtpAccSamples []sample

		for _, m := range in.Store.Models {
			ml := []labelPair{{k: "model", v: m.Model}}
			reasons := make([]string, 0, len(m.RequestsByReason))
			for r := range m.RequestsByReason {
				reasons = append(reasons, r)
			}
			sort.Strings(reasons)
			for _, r := range reasons {
				reqSamples = append(reqSamples, sample{
					labels: []labelPair{{k: "model", v: m.Model}, {k: "reason", v: r}},
					value:  float64(m.RequestsByReason[r]),
				})
			}
			promptSamples = append(promptSamples, sample{labels: ml, value: float64(m.PromptTokens)})
			cachedSamples = append(cachedSamples, sample{labels: ml, value: float64(m.CachedTokens)})
			prefillTokSamples = append(prefillTokSamples, sample{labels: ml, value: float64(m.PrefillTokens)})
			prefillSecSamples = append(prefillSecSamples, sample{labels: ml, value: m.PrefillSeconds})
			decodeTokSamples = append(decodeTokSamples, sample{labels: ml, value: float64(m.DecodeTokens)})
			decodeSecSamples = append(decodeSecSamples, sample{labels: ml, value: m.DecodeSeconds})
			if m.Rereads > 0 {
				rereadSamples = append(rereadSamples, sample{labels: ml, value: float64(m.Rereads)})
				rereadSecSamples = append(rereadSecSamples, sample{labels: ml, value: m.RereadSeconds})
			}
			if m.ModelLoads > 0 {
				loadSamples = append(loadSamples, sample{labels: ml, value: float64(m.ModelLoads)})
			}
			if m.ClientAborts > 0 {
				abortSamples = append(abortSamples, sample{labels: ml, value: float64(m.ClientAborts)})
			}
			if m.HostCacheSaves > 0 {
				hcSaveSamples = append(hcSaveSamples, sample{labels: ml, value: float64(m.HostCacheSaves)})
				hcBytesSamples = append(hcBytesSamples, sample{labels: ml, value: float64(m.HostCacheSavedBytes)})
			}
			if m.HostCacheLoads > 0 {
				hcLoadSamples = append(hcLoadSamples, sample{labels: ml, value: float64(m.HostCacheLoads)})
				hcRestoredSamples = append(hcRestoredSamples, sample{labels: ml, value: float64(m.HostCacheRestoredTokens)})
			}
			if m.HostCacheUsedBytes > 0 {
				hcUsedSamples = append(hcUsedSamples, sample{labels: ml, value: float64(m.HostCacheUsedBytes)})
			}
			if m.MTPDraftsProposed > 0 {
				mtpPropSamples = append(mtpPropSamples, sample{labels: ml, value: float64(m.MTPDraftsProposed)})
				mtpAccSamples = append(mtpAccSamples, sample{labels: ml, value: float64(m.MTPDraftsAccepted)})
			}
		}

		if len(reqSamples) > 0 {
			writeMetric("ollama_requests_total", "counter", "Completed inference requests by model and finish reason.", reqSamples)
		}
		writeMetric("ollama_prompt_tokens_total", "counter", "Total prompt tokens received (cached plus prefilled).", promptSamples)
		writeMetric("ollama_prompt_cached_tokens_total", "counter", "Total prompt tokens reused from KV or host cache.", cachedSamples)
		writeMetric("ollama_prefill_tokens_total", "counter", "Total uncached prompt tokens computed on prefill.", prefillTokSamples)
		writeMetric("ollama_prefill_seconds_total", "counter", "Cumulative seconds spent in prefill.", prefillSecSamples)
		writeMetric("ollama_decode_tokens_total", "counter", "Total output tokens generated.", decodeTokSamples)
		writeMetric("ollama_decode_seconds_total", "counter", "Cumulative seconds spent in decode.", decodeSecSamples)
		if len(rereadSamples) > 0 {
			writeMetric("ollama_rereads_total", "counter", "Requests whose uncached prefill met or exceeded the reread threshold.", rereadSamples)
			writeMetric("ollama_reread_seconds_total", "counter", "Cumulative prefill seconds spent on reread requests.", rereadSecSamples)
		}
		if len(loadSamples) > 0 {
			writeMetric("ollama_model_loads_total", "counter", "Total model runner loads.", loadSamples)
		}
		if len(abortSamples) > 0 {
			writeMetric("ollama_client_aborts_total", "counter", "Requests aborted because the client closed the connection.", abortSamples)
		}
		if len(hcSaveSamples) > 0 {
			writeMetric("ollama_host_cache_saves_total", "counter", "Total prompt cache snapshots saved to host RAM.", hcSaveSamples)
			writeMetric("ollama_host_cache_saved_bytes_total", "counter", "Total bytes written to the host prompt cache.", hcBytesSamples)
		}
		if len(hcLoadSamples) > 0 {
			writeMetric("ollama_host_cache_loads_total", "counter", "Total prompt cache snapshots restored from host RAM.", hcLoadSamples)
			writeMetric("ollama_host_cache_restored_tokens_total", "counter", "Total prompt tokens restored from host RAM.", hcRestoredSamples)
		}
		if len(hcUsedSamples) > 0 {
			writeMetric("ollama_host_cache_used_bytes", "gauge", "Host RAM bytes currently held by saved prompt caches.", hcUsedSamples)
		}
		if len(mtpPropSamples) > 0 {
			writeMetric("ollama_mtp_drafts_proposed_total", "counter", "Total speculative MTP draft tokens proposed.", mtpPropSamples)
			writeMetric("ollama_mtp_drafts_accepted_total", "counter", "Total speculative MTP draft tokens accepted.", mtpAccSamples)
		}

		writeHistogramFamily(&b, "ollama_prefill_seconds", "Distribution of prefill duration in seconds.", in.Store.Models, func(m ModelTotals) Histogram { return m.PrefillSecondsHist })
		writeHistogramFamily(&b, "ollama_prefill_tokens", "Distribution of uncached prefill tokens per request.", in.Store.Models, func(m ModelTotals) Histogram { return m.PrefillTokensHist })
		writeHistogramFamily(&b, "ollama_model_load_seconds", "Distribution of model load duration in seconds.", in.Store.Models, func(m ModelTotals) Histogram { return m.ModelLoadSecondsHist })
	}

	// Server-wide error and lifecycle counters.
	writeMetric("ollama_load_failures_total", "counter", "Runner process creation failures.", []sample{{value: float64(in.Errors.LoadFailures)}})
	writeMetric("ollama_load_require_full_total", "counter", "Model loads surfaced as ErrLoadRequiredFull.", []sample{{value: float64(in.Errors.LoadRequireFull)}})
	writeMetric("ollama_load_other_errors_total", "counter", "Other runner load errors.", []sample{{value: float64(in.Errors.LoadOther)}})
	writeMetric("ollama_evictions_total", "counter", "Model runner unloads (idle expiry or make-room eviction).", []sample{{value: float64(in.Errors.EvictionsTotal)}})

	// Loaded models & GPU VRAM gauges (replaces ollama-exporter).
	writeMetric("ollama_loaded_models", "gauge", "Number of models currently loaded in memory.", []sample{{value: float64(len(in.LoadedModels))}})

	var modelVRAMSamples, modelCtxSamples []sample
	for _, lm := range in.LoadedModels {
		if lm.ContextLength > 0 {
			modelCtxSamples = append(modelCtxSamples, sample{
				labels: []labelPair{{k: "model", v: lm.Name}, {k: "engine", v: lm.Engine}},
				value:  float64(lm.ContextLength),
			})
		}
		gpuIDs := make([]string, 0, len(lm.VRAMByGPU))
		for id := range lm.VRAMByGPU {
			gpuIDs = append(gpuIDs, id)
		}
		sort.Strings(gpuIDs)
		for _, id := range gpuIDs {
			modelVRAMSamples = append(modelVRAMSamples, sample{
				labels: []labelPair{{k: "model", v: lm.Name}, {k: "gpu", v: id}},
				value:  float64(lm.VRAMByGPU[id]),
			})
		}
	}
	writeMetric("ollama_model_vram_bytes", "gauge", "VRAM bytes attributed to a loaded model per GPU.", modelVRAMSamples)
	if len(modelCtxSamples) > 0 {
		writeMetric("ollama_model_context_length", "gauge", "Configured context length of a loaded model.", modelCtxSamples)
	}

	if len(in.GPUs) > 0 {
		var totS, usedS, freeS, accS, unaccS, ghostS []sample
		for _, g := range in.GPUs {
			gl := []labelPair{{k: "gpu", v: g.ID}, {k: "name", v: g.Name}}
			totS = append(totS, sample{labels: gl, value: float64(g.VRAMTotal)})
			usedS = append(usedS, sample{labels: gl, value: float64(g.VRAMUsed)})
			freeS = append(freeS, sample{labels: gl, value: float64(g.VRAMFree)})
			accS = append(accS, sample{labels: gl, value: float64(g.VRAMAccounted)})
			unaccS = append(unaccS, sample{labels: gl, value: float64(g.VRAMUnaccounted)})
			ghostVal := 0.0
			if g.Ghost {
				ghostVal = 1
			}
			ghostS = append(ghostS, sample{labels: gl, value: ghostVal})
		}
		writeMetric("ollama_gpu_vram_total_bytes", "gauge", "Total physical VRAM bytes on GPU.", totS)
		writeMetric("ollama_gpu_vram_used_bytes", "gauge", "Physical VRAM bytes currently in use on GPU.", usedS)
		writeMetric("ollama_gpu_vram_free_bytes", "gauge", "Physical VRAM bytes currently free on GPU.", freeS)
		writeMetric("ollama_gpu_vram_accounted_bytes", "gauge", "VRAM bytes accounted to loaded models on GPU.", accS)
		writeMetric("ollama_gpu_vram_unaccounted_bytes", "gauge", "Physical VRAM bytes not accounted to loaded models on GPU.", unaccS)
		writeMetric("ollama_gpu_ghost", "gauge", "1 if GPU has above-idle VRAM use with no model layers loaded.", ghostS)
	}

	if in.Version != "" {
		writeMetric("ollama_server_info", "gauge", "ollama37 server version info.", []sample{{
			labels: []labelPair{{k: "version", v: in.Version}},
			value:  1,
		}})
	}

	_, err := io.WriteString(w, b.String())
	return err
}

func writeHistogramFamily(b *strings.Builder, name, help string, models []ModelTotals, get func(ModelTotals) Histogram) {
	hasAny := false
	for _, m := range models {
		if get(m).Count > 0 {
			hasAny = true
			break
		}
	}
	if !hasAny {
		return
	}
	fmt.Fprintf(b, "# HELP %s %s\n", name, help)
	fmt.Fprintf(b, "# TYPE %s histogram\n", name)
	for _, m := range models {
		h := get(m)
		if h.Count == 0 {
			continue
		}
		for i, upper := range h.Buckets {
			b.WriteString(name)
			b.WriteString("_bucket")
			writeLabels(b, []labelPair{{k: "model", v: m.Model}, {k: "le", v: strconv.FormatFloat(upper, 'g', -1, 64)}})
			fmt.Fprintf(b, " %d\n", h.Counts[i])
		}
		b.WriteString(name)
		b.WriteString("_bucket")
		writeLabels(b, []labelPair{{k: "model", v: m.Model}, {k: "le", v: "+Inf"}})
		fmt.Fprintf(b, " %d\n", h.Count)
		b.WriteString(name)
		b.WriteString("_sum")
		writeLabels(b, []labelPair{{k: "model", v: m.Model}})
		b.WriteByte(' ')
		b.WriteString(strconv.FormatFloat(h.Sum, 'g', -1, 64))
		b.WriteByte('\n')
		b.WriteString(name)
		b.WriteString("_count")
		writeLabels(b, []labelPair{{k: "model", v: m.Model}})
		fmt.Fprintf(b, " %d\n", h.Count)
	}
}

func writeLabels(b *strings.Builder, pairs []labelPair) {
	if len(pairs) == 0 {
		return
	}
	b.WriteByte('{')
	for i, p := range pairs {
		if i > 0 {
			b.WriteByte(',')
		}
		b.WriteString(p.k)
		b.WriteString(`="`)
		b.WriteString(escapeLabelValue(p.v))
		b.WriteByte('"')
	}
	b.WriteByte('}')
}

func escapeLabelValue(v string) string {
	r := strings.NewReplacer(`\`, `\\`, "\n", `\n`, `"`, `\"`)
	return r.Replace(v)
}

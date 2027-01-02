package llm

import (
	"fmt"
	"log/slog"
	"runtime"
	"slices"
	"sort"
	"strings"

	"github.com/ollama/ollama/envconfig"
	"github.com/ollama/ollama/format"
	"github.com/ollama/ollama/fs/ggml"
	"github.com/ollama/ollama/logutil"
	"github.com/ollama/ollama/ml"
)

// shouldUseStreamedPrefillBatch2048 reports whether an oversized MoE model on a
// Pascal+ (compute_major >= 6) CUDA rig will use #802's GPU-streamed prefill ring
// and should double its default MoE batch size from 1024 to 2048 to halve PCIe
// H2D weight traffic across long prompts.
func shouldUseStreamedPrefillBatch2048(gpus []ml.DeviceInfo, modelBytes uint64, moeCacheEnabled bool) bool {
	if len(gpus) == 0 || modelBytes == 0 || !moeCacheEnabled {
		return false
	}
	var totalFree uint64
	for _, g := range gpus {
		if g.Library != "CUDA" || g.ComputeMajor < 6 {
			return false
		}
		totalFree += g.FreeMemory
	}
	return modelBytes > totalFree
}

// resolveFlashAttentionAndKV determines whether FlashAttention and a requested
// KV cache type should be enabled for (f, gpus). Default f16 KV keeps
// FlashAttention off on pre-Volta GPUs (#337, #385); an explicit quantized KV
// request (q8_0/q4_0) unlocks FlashAttention on sm_37/sm_61+ unless the user
// explicitly disabled OLLAMA_FLASH_ATTENTION=0 (#788).
func resolveFlashAttentionAndKV(f *ggml.GGML, gpus []ml.DeviceInfo) (fa bool, kvct string) {
	requestedKV := strings.ToLower(envconfig.KvCacheType())
	wantQuantKV := requestedKV != "" && requestedKV != "f16"

	if ml.FlashAttentionSupported(gpus) {
		fa = envconfig.FlashAttention(f.FlashAttention()) && f.SupportsFlashAttention()
		if !fa && wantQuantKV && envconfig.FlashAttention(true) && f.SupportsFlashAttention() && f.SupportsKVCacheType(requestedKV) {
			fa = true
		}
	} else if wantQuantKV && envconfig.FlashAttention(true) && ml.QuantizedKVSupported(gpus) && f.SupportsFlashAttention() && f.SupportsKVCacheType(requestedKV) {
		fa = true
	}

	if fa && f.SupportsKVCacheType(requestedKV) {
		kvct = requestedKV
	}
	return fa, kvct
}

func totalExpertCacheBytes(caches []ml.GPUExpertCache) uint64 {
	var sum uint64
	for _, c := range caches {
		sum += c.Bytes
	}
	return sum
}

func activeDeviceInfos(gpus []ml.DeviceInfo, layers ml.GPULayersList) []ml.DeviceInfo {
	active := make([]ml.DeviceInfo, 0, len(layers))
	for _, gl := range layers {
		if len(gl.Layers) == 0 {
			continue
		}
		for _, g := range gpus {
			if g.DeviceID == gl.DeviceID {
				active = append(active, g)
				break
			}
		}
	}
	return active
}

// isAllKeplerCUDA reports whether every active GPU is a Kepler-class CUDA device
// (compute major < 5, e.g. Tesla K80 sm_37). On PLX-shared K80 rigs, AVX2 CPU MoE
// beats dynamic PCIe H2D slab miss-reloads, so auto mode leaves VRAM for static
// whole layers unless the user explicitly forces OLLAMA_MOE_CACHE (#799).
func isAllKeplerCUDA(gpus []ml.DeviceInfo) bool {
	if len(gpus) == 0 {
		return false
	}
	for _, g := range gpus {
		if g.Library != "CUDA" || g.ComputeMajor == 0 || g.ComputeMajor >= 5 {
			return false
		}
	}
	return true
}

const (
	// Minimum reclaimed VRAM before triggering a Pass-2 ExpertCache growth pass (#787).
	expertCacheGrowthMinBytes = 64 * format.MebiByte
	// Hard cap on ExpertCache growth iterations per LoadOperation to guarantee convergence.
	maxExpertCacheGrowths = 2
	// Finer VRAM backoff step when dynamic MoE ExpertCache is active (#823): 4% (~460 MiB
	// on a 12 GiB GPU) avoids discarding >1.1 GiB per OOM retry while converging quickly.
	expertCacheBackoffStep float32 = 0.04
)

func nextLoadBackoff(backoff float32, hasExpertCache bool) float32 {
	if hasExpertCache {
		return backoff + expertCacheBackoffStep
	}
	return backoff + 0.1
}

// reclaimBackoffForGraphGrowth reduces backoff after a successful allocation when
// measured compute-graph memory grew compared to the prior estimate (#823). Because
// buildLayout subtracts both backoff*FreeMemory and memory.GPUs[j].Graph, keeping
// backoff unchanged double-subtracts the newly measured graph growth and shrinks
// ExpertCache unnecessarily. Taking the conservative minimum reduction across GPUs
// guarantees reserved VRAM never drops below the allocation that just succeeded.
func reclaimBackoffForGraphGrowth(backoff float32, gpus []ml.DeviceInfo, prevMem, curMem *ml.BackendMemory) float32 {
	if backoff <= 0 || prevMem == nil || curMem == nil || len(gpus) == 0 {
		return backoff
	}
	prevGraph := make(map[ml.DeviceID]uint64, len(prevMem.GPUs))
	for _, g := range prevMem.GPUs {
		prevGraph[g.DeviceID] = g.Graph
	}
	freeByID := make(map[ml.DeviceID]uint64, len(gpus))
	for _, g := range gpus {
		freeByID[g.DeviceID] = g.FreeMemory
	}
	var minDeltaFrac float32 = -1
	for _, g := range curMem.GPUs {
		free := freeByID[g.DeviceID]
		if free == 0 {
			continue
		}
		pg := prevGraph[g.DeviceID]
		var deltaFrac float32
		if g.Graph > pg {
			deltaFrac = float32(g.Graph-pg) / float32(free)
		}
		if minDeltaFrac < 0 || deltaFrac < minDeltaFrac {
			minDeltaFrac = deltaFrac
		}
	}
	if minDeltaFrac <= 0 {
		return backoff
	}
	if minDeltaFrac >= backoff {
		return 0
	}
	return backoff - minDeltaFrac
}

// shouldAcceptLayoutUpdate decides whether Load() should transition to a newly computed
// layout. Tighter layouts (fewer GPU layers, more host-expert layers, or smaller/equal
// expert cache) are always accepted; bounded ExpertCache growth is accepted when Pass-2
// graph shrinkage frees meaningful VRAM on an already-successful layout (#787).
func shouldAcceptLayoutUpdate(
	oldLayers, newLayers int,
	oldHostExperts, newHostExperts int,
	oldCacheBytes, newCacheBytes uint64,
	respSuccess bool,
	cacheGrowths int,
) (accept bool, grewCache bool) {
	if newLayers < oldLayers {
		return true, false
	}
	if newLayers > oldLayers {
		return false, false
	}
	if newHostExperts > oldHostExperts {
		return true, false
	}
	if newHostExperts < oldHostExperts {
		return false, false
	}
	if newCacheBytes <= oldCacheBytes {
		return true, false
	}
	if respSuccess && newHostExperts > 0 && cacheGrowths < maxExpertCacheGrowths &&
		newCacheBytes-oldCacheBytes >= expertCacheGrowthMinBytes {
		return true, true
	}
	return false, false
}

func layoutHash(gpuLayers ml.GPULayersList, hostExpertLayers []int, expertCache []ml.GPUExpertCache) uint64 {
	h := gpuLayers.Hash()
	for _, l := range hostExpertLayers {
		h ^= uint64(l+1)*0x9e3779b97f4a7c15 + (h << 6) + (h >> 2)
	}
	for _, c := range expertCache {
		// Quantize to 16 MiB buckets in the hash so tiny jitter doesn't cause extra passes.
		h ^= (c.Bytes>>24+1)*0xbf58476d1ce4e5b9 + (h << 6) + (h >> 2)
	}
	return h
}

// createLayout uses the current best view of memory requirements and creates a layout of model layers on GPUs.
// It does this by:
//   - Calculating how much space each layer requires
//   - Calculating how much space each GPU has available for layers, based on free memory and space occupied by the graph
//   - Assigning layers (and, for MoE models that exceed VRAM, selectively offloading routed experts to host RAM,
//     optionally reserving remaining GPU VRAM for the dynamic per-expert LRU cache slab #780)
//   - Ensuring that we don't exceed limits, such as requirements about partial offloading or system memory
func (s *ollamaServer) createLayout(systemInfo ml.SystemInfo, systemGPUs []ml.DeviceInfo, memory *ml.BackendMemory, requireFull bool, backoff float32, prevHostExperts []int) (ml.GPULayersList, []int, []ml.GPUExpertCache, error) {
	if memory == nil {
		memory = &ml.BackendMemory{CPU: ml.DeviceMemory{
			Weights: make([]uint64, s.totalLayers),
			Cache:   make([]uint64, s.totalLayers),
		}}
	}
	gpuLayers, hostExperts, expertCache, fullLayers, baseLayers, err := s.buildLayout(systemGPUs, memory, requireFull, backoff, prevHostExperts)
	if err != nil {
		return nil, nil, nil, err
	}
	err = s.verifyLayout(systemInfo, memory, requireFull, gpuLayers, hostExperts, prevHostExperts, fullLayers, baseLayers)
	if err != nil {
		return nil, nil, nil, err
	}
	return gpuLayers, hostExperts, expertCache, nil
}

func (s *ollamaServer) buildLayout(systemGPUs []ml.DeviceInfo, memory *ml.BackendMemory, requireFull bool, backoff float32, prevHostExperts []int) (ml.GPULayersList, []int, []ml.GPUExpertCache, []uint64, []uint64, error) {
	gpus := append(make([]ml.DeviceInfo, 0, len(systemGPUs)), systemGPUs...)
	sort.Sort(sort.Reverse(ml.BySchedulingPreference(gpus)))

	n := len(memory.CPU.Weights)
	fullLayers := make([]uint64, n)
	baseLayers := make([]uint64, n)
	hasExperts := false
	for i := range n {
		var cur uint64
		for j := range memory.GPUs {
			cur += memory.GPUs[j].Weights[i]
			cur += memory.GPUs[j].Cache[i]
		}
		cur += memory.CPU.Weights[i]
		cur += memory.CPU.Cache[i]

		var exp uint64
		if i < len(memory.ExpertWeights) {
			exp = memory.ExpertWeights[i]
		}
		if exp > 0 {
			hasExperts = true
		}

		if slices.Contains(prevHostExperts, i) {
			baseLayers[i] = cur
			fullLayers[i] = cur + exp
		} else {
			fullLayers[i] = cur
			if cur > exp {
				baseLayers[i] = cur - exp
			}
		}
		logutil.Trace("layer to assign", "layer", i, "size", format.HumanBytes2(fullLayers[i]), "base", format.HumanBytes2(baseLayers[i]))
	}

	// Per-GPU memory rollup. When a hybrid model (e.g. qwen35) under-reports
	// per-layer cache, this log reveals which GPU is missing the recurrent
	// state contribution that buildLayout would otherwise size correctly.
	// See issue #138.
	for j := range memory.GPUs {
		var weights, cache uint64
		for i := range memory.GPUs[j].Weights {
			weights += memory.GPUs[j].Weights[i]
			cache += memory.GPUs[j].Cache[i]
		}
		slog.Debug("buildLayout: gpu rollup",
			"id", memory.GPUs[j].ID,
			"weights", format.HumanBytes2(weights),
			"cache", format.HumanBytes2(cache),
			"graph", format.HumanBytes2(memory.GPUs[j].Graph))
	}

	gpuLayers := ml.GPULayersList{}
	var hostExperts []int
	var expertCache []ml.GPUExpertCache
	moeCacheOn, moeCacheMaxMiB, moeCacheAuto := envconfig.MoeCache()
	for _, gl := range ml.ByLibrary(gpus) {
		lastUsedGPU := 0
		for i := range gl {
			found := false
			for j := range memory.GPUs {
				if gl[i].DeviceID == memory.GPUs[j].DeviceID {
					gpuHasLayerData := false
					for k := range memory.GPUs[j].Weights {
						if memory.GPUs[j].Weights[k] != 0 || memory.GPUs[j].Cache[k] != 0 {
							gpuHasLayerData = true
							break
						}
					}
					if gpuHasLayerData {
						lastUsedGPU = i
					}

					reserved := uint64(float32(gl[i].FreeMemory)*backoff) + gl[i].MinimumMemory() + envconfig.GpuOverhead() + memory.GPUs[j].Graph
					if gl[i].FreeMemory > reserved {
						gl[i].FreeMemory -= reserved
					} else {
						gl[i].FreeMemory = 0
					}

					slog.Debug("available gpu", "id", gl[i].ID, "library", gl[i].Library,
						"available layer vram", format.HumanBytes2(gl[i].FreeMemory),
						"backoff", fmt.Sprintf("%.2f", backoff), "minimum", format.HumanBytes2(gl[i].MinimumMemory()),
						"overhead", format.HumanBytes2(envconfig.GpuOverhead()),
						"graph", format.HumanBytes2(memory.GPUs[j].Graph),
						"has_layer_data", gpuHasLayerData)

					found = true
					break
				}
			}
			if !found {
				// The runner doesn't report seeing this GPU
				gl[i].FreeMemory = 0
			}
		}

		slog.Debug("buildLayout: stickiness pinned",
			"library", gl[0].Library,
			"last_used_gpu", lastUsedGPU,
			"n_gpus_in_library", len(gl))

		libraryGpuLayers := assignLayers(fullLayers, gl, requireFull, s.options.NumGPU, lastUsedGPU, s.moe, true)
		var libraryHostExperts []int
		var libraryExpertCache []ml.GPUExpertCache

		// Selective MoE expert offload (#753): when an MoE model overflows VRAM under automatic
		// placement, keep attention, KV cache, norms, shared FFN, and output on the GPU and spill
		// only routed expert tensors (ffn_*_exps) to host RAM for the layers that don't fit.
		// Because fullLayers already overflowed all GPUs in gl, spread baseLayers across every
		// GPU with free VRAM rather than letting assignLayers stop at the first die that holds
		// baseLayers alone (#779). Order GPUs slowest-to-fastest so greedyFit places the top
		// layers and output head on the fastest GPU while still spreading baseLayers evenly.
		// When OLLAMA_MOE_CACHE is active (#780), GPUs whose own layers' experts overflow reserve
		// their remaining VRAM as a dynamic per-expert LRU cache slab instead of statically pinning
		// whole layers.
		if libraryGpuLayers.Sum() < len(fullLayers) && s.moe && s.options.NumGPU < 0 && !requireFull && hasExperts {
			spreadLastGPU := lastUsedGPU
			for i := len(gl) - 1; i > spreadLastGPU; i-- {
				if gl[i].FreeMemory > 0 {
					spreadLastGPU = i
					break
				}
			}
			var baseGpuLayers ml.GPULayersList
			if isHeterogeneousGPUs(gl[:spreadLastGPU+1]) {
				baseGpuLayers = assignHeterogeneousMoEBaseLayers(fullLayers, baseLayers, gl[:spreadLastGPU+1])
			}
			if baseGpuLayers.Sum() == 0 {
				spreadGPUs := gl
				if isHeterogeneousGPUs(gl[:spreadLastGPU+1]) {
					spreadGPUs = make([]ml.DeviceInfo, spreadLastGPU+1)
					for i := range spreadGPUs {
						spreadGPUs[i] = gl[spreadLastGPU-i]
					}
				}
				baseGpuLayers = assignLayers(baseLayers, spreadGPUs, requireFull, s.options.NumGPU, spreadLastGPU, s.moe, false)
			}
			if baseGpuLayers.Sum() > libraryGpuLayers.Sum() {
				remaining := make(map[ml.DeviceID]uint64, len(gl))
				for _, g := range gl {
					remaining[g.DeviceID] = g.FreeMemory
				}
				layerOwner := make(map[int]ml.DeviceID, baseGpuLayers.Sum())
				devExpertTotal := make(map[ml.DeviceID]uint64, len(gl))
				for _, g := range baseGpuLayers {
					for _, l := range g.Layers {
						layerOwner[l] = g.DeviceID
						if remaining[g.DeviceID] > baseLayers[l] {
							remaining[g.DeviceID] -= baseLayers[l]
						} else {
							remaining[g.DeviceID] = 0
						}
						if l < len(memory.ExpertWeights) {
							devExpertTotal[g.DeviceID] += memory.ExpertWeights[l]
						}
					}
				}

				const (
					moeCacheSafetyMargin = 128 * format.MebiByte
					moeCacheMinBytes     = 256 * format.MebiByte
				)
				cachedGPUs := make(map[ml.DeviceID]bool, len(gl))
				staticKept := make(map[int]bool)
				useMoECache := moeCacheOn
				if useMoECache && moeCacheAuto && isAllKeplerCUDA(activeDeviceInfos(gl, baseGpuLayers)) {
					useMoECache = false
					slog.Debug("buildLayout: auto-disabling dynamic MoE expert cache on Kepler-only CUDA rig",
						"gpus", len(baseGpuLayers))
				}
				if useMoECache {
					for _, g := range baseGpuLayers {
						expTot := devExpertTotal[g.DeviceID]
						rem := remaining[g.DeviceID]
						// Only activate dynamic cache on a GPU whose owned MoE experts actually overflow.
						if expTot == 0 || rem >= expTot || rem <= moeCacheSafetyMargin+moeCacheMinBytes {
							continue
						}
						budget := rem - moeCacheSafetyMargin
						spilled := expTot
						if moeCacheMaxMiB == 0 {
							// Hybrid static+dynamic retention: when free VRAM exceeds 50% of this GPU's
							// MoE experts (e.g., 2-die rigs with modest overflow), keep top whole layers
							// static on GPU for full-speed GPU prefill, zero eval_callback syncs, and less
							// cold-start H2D, while preserving a >=50% dynamic slab for spilled layers.
							for k := len(g.Layers) - 1; k >= 0; k-- {
								l := g.Layers[k]
								if l >= len(memory.ExpertWeights) || memory.ExpertWeights[l] == 0 {
									continue
								}
								w := memory.ExpertWeights[l]
								if budget <= w+moeCacheMinBytes || spilled <= w {
									break
								}
								if 2*(budget-w) >= spilled-w {
									staticKept[l] = true
									budget -= w
									spilled -= w
								} else {
									break
								}
							}
						} else if budget > moeCacheMaxMiB*format.MebiByte {
							budget = moeCacheMaxMiB * format.MebiByte
						}
						if budget > spilled {
							budget = spilled
						}
						// Align down to 16 MiB so minor graph jitter doesn't churn layout passes.
						budget &^= (16*format.MebiByte - 1)
						if budget < moeCacheMinBytes {
							continue
						}
						cachedGPUs[g.DeviceID] = true
						libraryExpertCache = append(libraryExpertCache, ml.GPUExpertCache{
							DeviceID: g.DeviceID,
							Bytes:    budget,
						})
					}
				}

				for i := len(fullLayers) - 1; i >= 0; i-- {
					if i >= len(memory.ExpertWeights) || memory.ExpertWeights[i] == 0 {
						continue
					}
					owner, onGPU := layerOwner[i]
					if !onGPU {
						continue
					}
					if cachedGPUs[owner] {
						if !staticKept[i] {
							libraryHostExperts = append(libraryHostExperts, i)
						}
						continue
					}
					if remaining[owner] >= memory.ExpertWeights[i] {
						remaining[owner] -= memory.ExpertWeights[i]
					} else {
						libraryHostExperts = append(libraryHostExperts, i)
					}
				}
				slices.Sort(libraryHostExperts)
				libraryGpuLayers = baseGpuLayers
			}
		}

		if libraryGpuLayers.Sum() > gpuLayers.Sum() {
			gpuLayers = libraryGpuLayers
			hostExperts = libraryHostExperts
			expertCache = libraryExpertCache
		}
		slog.Debug("buildLayout: library result",
			"library", gl[0].Library,
			"layers_placed", libraryGpuLayers.Sum(),
			"host_expert_layers", len(libraryHostExperts),
			"expert_cache", format.HumanBytes2(totalExpertCacheBytes(libraryExpertCache)),
			"gpus_used", len(libraryGpuLayers))
	}
	return gpuLayers, hostExperts, expertCache, fullLayers, baseLayers, nil
}

// verifyLayout ensures that we don't exceed limits, such as requirements about partial offloading or system memory
func (s *ollamaServer) verifyLayout(systemInfo ml.SystemInfo, memory *ml.BackendMemory, requireFull bool, gpuLayers ml.GPULayersList, hostExperts, prevHostExperts []int, fullLayers, baseLayers []uint64) error {
	// Static host weights exclude previously offloaded experts so we can substitute the new hostExperts total.
	staticHostWeights := memory.HostWeights
	for _, i := range prevHostExperts {
		if i < len(memory.ExpertWeights) {
			if staticHostWeights > memory.ExpertWeights[i] {
				staticHostWeights -= memory.ExpertWeights[i]
			} else {
				staticHostWeights = 0
			}
		}
	}
	var newHostExpertBytes uint64
	for _, i := range hostExperts {
		if i < len(memory.ExpertWeights) {
			newHostExpertBytes += memory.ExpertWeights[i]
		}
	}

	// These sizes will only increase as we go through additional iterations and get additional information.
	cpuSize := memory.InputWeights + staticHostWeights + newHostExpertBytes + memory.CPU.Graph
	var vramSize uint64
	for _, gl := range gpuLayers {
		for _, gpu := range memory.GPUs {
			if gl.DeviceID == gpu.DeviceID {
				vramSize += gpu.Graph
				break
			}
		}
	}

nextLayer:
	for i := range fullLayers {
		for _, g := range gpuLayers {
			for _, gl := range g.Layers {
				if i == gl {
					if slices.Contains(hostExperts, i) {
						vramSize += baseLayers[i]
					} else {
						vramSize += fullLayers[i]
					}
					continue nextLayer
				}
			}
		}
		cpuSize += fullLayers[i]
	}

	if requireFull {
		if gpuLayers.Sum() < len(fullLayers) && (s.options.NumGPU < 0 || gpuLayers.Sum() < s.options.NumGPU) {
			return ErrLoadRequiredFull
		}

		if cpuSize > systemInfo.FreeMemory {
			return ErrLoadRequiredFull
		}
	}

	// On linux and windows, over-allocating CPU memory will almost always result in an error
	// Darwin has fully dynamic swap so has no direct concept of free swap space
	if runtime.GOOS != "darwin" {
		available := systemInfo.FreeMemory + systemInfo.FreeSwap
		if cpuSize > available {
			slog.Warn("model request too large for system", "requested", format.HumanBytes2(cpuSize), "available", format.HumanBytes2(available), "total", format.HumanBytes2(systemInfo.TotalMemory), "free", format.HumanBytes2(systemInfo.FreeMemory), "swap", format.HumanBytes2(systemInfo.FreeSwap))
			return fmt.Errorf("model requires more system memory (%s) than is available (%s)", format.HumanBytes2(cpuSize), format.HumanBytes2(available))
		}
	} else {
		if vramSize > systemInfo.TotalMemory {
			// disable partial offloading when model is greater than total system memory as this
			// can lead to locking up the system
			s.options.NumGPU = 0
			gpuLayers = ml.GPULayersList{}
		}
	}

	if gpuLayers.Sum() == 0 {
		slog.Debug("insufficient VRAM to load any model layers")
	}

	return nil
}

// assignLayers packs the maximum number of layers onto the smallest set of GPUs and comes up with a layer assignment.
// When packFastFirst is true and the active GPU set spans multiple compute tiers, faster tiers are filled first
// from the top layers (including the output head) before spilling remaining layers to slower tiers (#778).
func assignLayers(layers []uint64, gpus []ml.DeviceInfo, requireFull bool, requestedLayers int, lastUsedGPU int, moe bool, packFastFirst bool) (gpuLayers ml.GPULayersList) {
	// If we can't fit everything then prefer offloading layers other than the output layer
	var withOutput ml.GPULayersList
	fit := func(ls []uint64, active []ml.DeviceInfo, req int, force bool) ml.GPULayersList {
		if packFastFirst && isHeterogeneousGPUs(active) {
			return findBestFitHeterogeneous(ls, active, req, force)
		}
		return findBestFit(ls, active, req, force)
	}
	for try := range 2 {
		// requestedLayers may be -1 if nothing was requested
		requestedLayers = min(len(layers), requestedLayers)

		if !envconfig.SchedSpread() {
			for i := lastUsedGPU; i < len(gpus); i++ {
				// Try to pack things into as few GPUs as possible
				forceRequest := i == len(gpus)-1 && !requireFull
				gpuLayers = fit(layers, gpus[:i+1], requestedLayers, forceRequest)
				slog.Debug("assignLayers: fit attempt",
					"n_gpus_tried", i+1,
					"layers_placed", gpuLayers.Sum(),
					"layers_total", len(layers),
					"requested_layers", requestedLayers,
					"force_request", forceRequest)
				if gpuLayers.Sum() == len(layers) || gpuLayers.Sum() == requestedLayers {
					break
				}
			}
		} else {
			gpuLayers = fit(layers, gpus, requestedLayers, !requireFull)
		}

		// We only stop if we've gotten all of the layers - even if we got requestedLayers, we still
		// might want to try dropping the output layer.
		if gpuLayers.Sum() == len(layers) {
			return gpuLayers
		}

		// ollama37: on the CPU the output layer is read whole for every token, while an MoE layer
		// reads only its active experts, so an MoE model keeps the output layer on the GPU even
		// when that pushes repeating layers to the CPU.
		if moe && requestedLayers < 0 && gpuLayers.Sum() > 0 {
			return gpuLayers
		}

		if try == 0 {
			withOutput = gpuLayers
		}
		layers = layers[:len(layers)-1]
	}

	// ollama37: any model keeps the output layer on the GPU when dropping it moves no other layer there.
	if withOutput.Sum() > gpuLayers.Sum() {
		return withOutput
	}
	return gpuLayers
}

// findBestFit binary searches to find the smallest capacity factor that can fit
// the max number of layers. The capacity factor is multiplied by the free space on
// each GPU and a small one will force even balancing.
func findBestFit(layers []uint64, gpus []ml.DeviceInfo, requestedLayers int, forceRequest bool) (gpuLayers ml.GPULayersList) {
	var high float32 = 1
	var low float32 = 0

	// If we need to fulfill the requested number of layers, pretend we have almost infinite VRAM
	if requestedLayers >= 0 && forceRequest {
		high = 1000
	}

	bestAssignments := greedyFit(layers, gpus, high, requestedLayers)
	maxNumGPU := bestAssignments.Sum()
	if maxNumGPU == 0 {
		return bestAssignments
	}

	for high-low > 1e-6 {
		mid := (low + high) / 2
		assignments := greedyFit(layers, gpus, mid, requestedLayers)
		if assignments.Sum() == maxNumGPU {
			high = mid
			bestAssignments = assignments
		} else {
			low = mid
		}
	}
	return bestAssignments
}

func isHeterogeneousGPUs(gpus []ml.DeviceInfo) bool {
	if len(gpus) < 2 {
		return false
	}
	maj, min := gpus[0].ComputeMajor, gpus[0].ComputeMinor
	for _, g := range gpus[1:] {
		if g.ComputeMajor != maj || g.ComputeMinor != min {
			return true
		}
	}
	return false
}

// assignHeterogeneousMoEBaseLayers packs bottom static whole layers (fullLayers)
// onto secondary GPUs and assigns all remaining top layers (including the output head
// and any host-spilled MoE experts) to the primary fastest GPU gpus[0] (#821).
// Secondary GPUs therefore hold only resident whole layers with zero PCIe H2D
// host-expert streaming, while #806/#817 streaming and ExpertCache stay exclusively
// on the primary high-bandwidth GPU. Returns nil if the remaining baseLayers do not
// fit on gpus[0], letting the caller fall back to balanced base-layer spreading.
func assignHeterogeneousMoEBaseLayers(fullLayers, baseLayers []uint64, gpus []ml.DeviceInfo) ml.GPULayersList {
	if len(gpus) < 2 || len(fullLayers) == 0 || len(fullLayers) != len(baseLayers) {
		return nil
	}
	var result ml.GPULayersList
	cur := 0
	// Pack secondary GPUs slowest-to-fastest with contiguous bottom whole layers,
	// always keeping the output layer (len-1) on the primary fastest GPU gpus[0].
	for i := len(gpus) - 1; i >= 1 && cur < len(fullLayers)-1; i-- {
		free := gpus[i].FreeMemory
		var used uint64
		var layers []int
		for cur < len(fullLayers)-1 && used+fullLayers[cur] <= free {
			used += fullLayers[cur]
			layers = append(layers, cur)
			cur++
		}
		if len(layers) > 0 {
			result = append(result, ml.GPULayers{
				DeviceID: gpus[i].DeviceID,
				Layers:   layers,
			})
		}
	}
	var primaryBase uint64
	for l := cur; l < len(baseLayers); l++ {
		primaryBase += baseLayers[l]
	}
	if primaryBase > gpus[0].FreeMemory {
		return nil
	}
	primaryLayers := make([]int, 0, len(fullLayers)-cur)
	for l := cur; l < len(fullLayers); l++ {
		primaryLayers = append(primaryLayers, l)
	}
	result = append(result, ml.GPULayers{
		DeviceID: gpus[0].DeviceID,
		Layers:   primaryLayers,
	})
	return result
}

// findBestFitHeterogeneous assigns layers across GPUs ordered by descending compute tier (#778).
// Faster tiers are packed to full available capacity from the top layers (keeping the output head
// on the fastest GPU) before spilling remaining bottom layers onto slower tiers, where GPUs within
// the final tier still balance evenly via findBestFit.
func findBestFitHeterogeneous(layers []uint64, gpus []ml.DeviceInfo, requestedLayers int, forceRequest bool) ml.GPULayersList {
	var tiers [][]ml.DeviceInfo
	for _, g := range gpus {
		if len(tiers) == 0 {
			tiers = append(tiers, []ml.DeviceInfo{g})
			continue
		}
		last := tiers[len(tiers)-1][0]
		if g.ComputeMajor == last.ComputeMajor && g.ComputeMinor == last.ComputeMinor {
			tiers[len(tiers)-1] = append(tiers[len(tiers)-1], g)
		} else {
			tiers = append(tiers, []ml.DeviceInfo{g})
		}
	}

	var result ml.GPULayersList
	remEnd := len(layers)
	remReq := requestedLayers
	for ti, tier := range tiers {
		if remEnd == 0 || (requestedLayers >= 0 && remReq == 0) {
			break
		}
		subLayers := layers[:remEnd]
		var assigned ml.GPULayersList
		if ti < len(tiers)-1 {
			assigned = greedyFit(subLayers, tier, 1.0, remReq)
			if assigned.Sum() == len(subLayers) && len(tier) > 1 {
				assigned = findBestFit(subLayers, tier, remReq, false)
			}
		} else {
			assigned = findBestFit(subLayers, tier, remReq, forceRequest)
		}
		placed := assigned.Sum()
		if placed == 0 {
			continue
		}
		// Drop any empty device entries before prepending so layer order stays contiguous bottom->top.
		var nonEmpty ml.GPULayersList
		for _, g := range assigned {
			if len(g.Layers) > 0 {
				nonEmpty = append(nonEmpty, g)
			}
		}
		result = append(nonEmpty, result...)
		remEnd -= placed
		if remReq >= 0 {
			remReq -= placed
		}
	}
	return result
}

// greedyFit assigns layers incrementally to GPUs, spilling over as each runs out of free space
func greedyFit(layers []uint64, gpus []ml.DeviceInfo, capacity float32, requestedLayers int) (gpuLayers ml.GPULayersList) {
	device := len(gpus) - 1
	gpuLayers = ml.GPULayersList{{DeviceID: gpus[device].DeviceID}}
	freeSpace := uint64(float32(gpus[device].FreeMemory) * capacity)
	for i := len(layers) - 1; i >= 0; i-- {
		if requestedLayers >= 0 && len(layers)-1-i >= requestedLayers {
			break
		}

		for {
			if layers[i] <= freeSpace {
				gpuLayers[0].Layers = append([]int{i}, gpuLayers[0].Layers...)
				freeSpace -= layers[i]
				break
			}

			device--
			if device < 0 {
				return gpuLayers
			}
			gpuLayers = append(ml.GPULayersList{{DeviceID: gpus[device].DeviceID}}, gpuLayers...)
			freeSpace = uint64(float32(gpus[device].FreeMemory) * capacity)
		}
	}
	return gpuLayers
}

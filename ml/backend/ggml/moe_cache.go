package ggml

// #include <stdlib.h>
// #include "ggml.h"
// #include "ggml-backend.h"
// #include "moe_cache.h"
//
// static uint64_t moe_test_copy_set_calls = 0;
// static uint64_t moe_test_copy_record_calls = 0;
// static const struct ggml_tensor * moe_test_last_recorded_slot_map = NULL;
// static uint64_t moe_test_prefill_arm_calls = 0;
// static uint64_t moe_test_prefill_disarm_calls = 0;
// static int moe_test_prefill_last_n_layers = 0;
// static int moe_test_prefill_last_n_ring = 0;
// static bool moe_test_promo_ready_flag = false;
// static uint64_t moe_test_promo_record_calls = 0;
// static uint64_t moe_test_promo_sync_calls = 0;
//
// static void moe_test_promo_record(ggml_backend_t backend) {
//     (void)backend;
//     moe_test_promo_record_calls++;
// }
//
// static bool moe_test_promo_ready(ggml_backend_t backend) {
//     (void)backend;
//     return moe_test_promo_ready_flag;
// }
//
// static void moe_test_promo_sync(ggml_backend_t backend) {
//     (void)backend;
//     moe_test_promo_sync_calls++;
// }
//
// static int moe_test_enable_fiddler(moe_cache_t * cache, int promo_budget) {
//     moe_test_promo_ready_flag = false;
//     moe_test_promo_record_calls = 0;
//     moe_test_promo_sync_calls = 0;
//     int dev = moe_cache_add_fiddler_dev_for_test(cache, promo_budget, moe_test_promo_record, moe_test_promo_ready, moe_test_promo_sync);
//     if (dev >= 0) {
//         moe_cache_enable_layer_fiddler(cache, 0, dev);
//     }
//     return dev;
// }
//
// static void moe_test_set_promo_ready(bool ready) { moe_test_promo_ready_flag = ready; }
// static uint64_t moe_test_get_promo_record_calls(void) { return moe_test_promo_record_calls; }
// static uint64_t moe_test_get_promo_sync_calls(void) { return moe_test_promo_sync_calls; }
//
// static void moe_test_copy_set_async(ggml_backend_t backend, struct ggml_tensor * tensor, const void * data, size_t offset, size_t size) {
//     moe_test_copy_set_calls++;
//     ggml_backend_tensor_set_async(backend, tensor, data, offset, size);
// }
//
// static void moe_test_copy_record(ggml_backend_t backend, const struct ggml_tensor * slot_map) {
//     (void)backend;
//     moe_test_copy_record_calls++;
//     moe_test_last_recorded_slot_map = slot_map;
// }
//
// static void moe_test_set_prefill_plan(ggml_backend_t backend, const void * layers, int n_layers, int n_ring) {
//     (void)backend;
//     if (layers != NULL && n_layers > 0) {
//         moe_test_prefill_arm_calls++;
//         moe_test_prefill_last_n_layers = n_layers;
//         moe_test_prefill_last_n_ring = n_ring;
//     } else {
//         moe_test_prefill_disarm_calls++;
//     }
// }
//
// static void moe_test_install_copy_hooks(moe_cache_t * cache, int slot_idx) {
//     moe_test_copy_set_calls = 0;
//     moe_test_copy_record_calls = 0;
//     moe_test_last_recorded_slot_map = NULL;
//     moe_cache_set_copy_hooks(cache, slot_idx, moe_test_copy_set_async, moe_test_copy_record);
// }
//
// static int moe_test_add_prefill_dev(moe_cache_t * cache, int n_ring, int n_layers) {
//     moe_test_prefill_arm_calls = 0;
//     moe_test_prefill_disarm_calls = 0;
//     moe_test_prefill_last_n_layers = 0;
//     moe_test_prefill_last_n_ring = 0;
//     return moe_cache_add_prefill_dev(cache, NULL, n_ring, n_layers, moe_test_set_prefill_plan);
// }
//
// static uint64_t moe_test_get_copy_set_calls(void) { return moe_test_copy_set_calls; }
// static uint64_t moe_test_get_copy_record_calls(void) { return moe_test_copy_record_calls; }
// static const struct ggml_tensor * moe_test_get_last_recorded_slot_map(void) { return moe_test_last_recorded_slot_map; }
// static uint64_t moe_test_get_prefill_arm_calls(void) { return moe_test_prefill_arm_calls; }
// static uint64_t moe_test_get_prefill_disarm_calls(void) { return moe_test_prefill_disarm_calls; }
// static int moe_test_get_prefill_last_n_layers(void) { return moe_test_prefill_last_n_layers; }
// static int moe_test_get_prefill_last_n_ring(void) { return moe_test_prefill_last_n_ring; }
import "C"

import (
	"fmt"
	"log/slog"
	"slices"
	"sort"
	"strconv"
	"strings"
	"unicode"
	"unsafe"

	"github.com/ollama/ollama/format"
	"github.com/ollama/ollama/ml"
)

type moeCacheActiveBinding struct {
	slotIdx int
	ids     *C.struct_ggml_tensor
}

type moeCacheTensorBinding struct {
	slotIdx      int
	bank         *C.struct_ggml_tensor
	gpuSlotMap   *C.struct_ggml_tensor
	prefillStage *C.struct_ggml_tensor // #802: full-expert GPU staging alias inside the idle decode slab
}

// prefillRingSlots returns how many full-layer staging slots (0, 1, or 2) fit
// inside the already-allocated bank region of a GPU's ExpertCache slab (#802).
func prefillRingSlots(bankRegionBytes, maxLayerFullBytes uint64) int {
	if maxLayerFullBytes == 0 || bankRegionBytes < maxLayerFullBytes {
		return 0
	}
	if bankRegionBytes >= 2*maxLayerFullBytes {
		return 2
	}
	return 1
}

type moeCacheState struct {
	c            *C.moe_cache_t
	byTensor     map[*C.struct_ggml_tensor]moeCacheTensorBinding
	ctxs         []*C.struct_ggml_context
	buffers      []C.ggml_backend_buffer_t
	decodeTokens uint64
}

// maybeLogStats periodically logs cache hit rate at debug level (runner exit often skips Close()).
func (m *moeCacheState) maybeLogStats() {
	if m == nil || m.c == nil {
		return
	}
	m.decodeTokens++
	if m.decodeTokens == 16 || m.decodeTokens%64 == 0 {
		hits, misses, h2dBytes, evalCalls, copyTransfers := m.stats()
		cpuMisses, promos, rebalances := m.fiddlerStats()
		total := hits + misses
		if total > 0 {
			slog.Debug("moe cache progress",
				"tokens", m.decodeTokens,
				"hits", hits,
				"misses", misses,
				"hit_rate", fmt.Sprintf("%.1f%%", float64(hits)*100.0/float64(total)),
				"h2d", format.HumanBytes2(h2dBytes),
				"eval_calls", evalCalls,
				"copy_stream_transfers", copyTransfers,
				"fiddler_cpu_misses", cpuMisses,
				"fiddler_promos", promos,
				"fiddler_rebalances", rebalances)
		}
	}
}

func (m *moeCacheState) close() {
	if m == nil {
		return
	}
	if m.c != nil {
		var hits, misses, h2dBytes, evalCalls, copyTransfers C.uint64_t
		var cpuMisses, promos, rebalances C.uint64_t
		C.moe_cache_stats(m.c, &hits, &misses, &h2dBytes, &evalCalls, &copyTransfers)
		C.moe_cache_fiddler_stats(m.c, &cpuMisses, &promos, &rebalances)
		total := uint64(hits) + uint64(misses)
		if total > 0 {
			hitPct := float64(hits) * 100.0 / float64(total)
			slog.Info("moe cache stats",
				"hits", uint64(hits),
				"misses", uint64(misses),
				"hit_rate", fmt.Sprintf("%.1f%%", hitPct),
				"h2d", format.HumanBytes2(uint64(h2dBytes)),
				"eval_calls", uint64(evalCalls),
				"copy_stream_transfers", uint64(copyTransfers),
				"fiddler_cpu_misses", uint64(cpuMisses),
				"fiddler_promos", uint64(promos),
				"fiddler_rebalances", uint64(rebalances))
		}
		C.moe_cache_free(m.c)
		m.c = nil
	}
	for _, buf := range m.buffers {
		if buf != nil {
			C.ggml_backend_buffer_free(buf)
		}
	}
	m.buffers = nil
	for _, ctx := range m.ctxs {
		if ctx != nil {
			C.ggml_free(ctx)
		}
	}
	m.ctxs = nil
}

func parseMoELayerIndex(name string) int {
	if !strings.Contains(name, ".ffn_") || !strings.Contains(name, "_exps.") {
		return -1
	}
	if fields := strings.FieldsFunc(name, func(r rune) bool { return !unicode.IsNumber(r) }); len(fields) > 0 {
		if idx, err := strconv.Atoi(fields[0]); err == nil {
			return idx
		}
	}
	return -1
}

func isFiddlerEligibleLayer(names []string, ts []*C.struct_ggml_tensor, hasBias bool) bool {
	if hasBias || len(ts) < 2 || len(ts) > 3 {
		return false
	}
	var gate, up, gateUp, down *C.struct_ggml_tensor
	for i, name := range names {
		t := ts[i]
		if t == nil || !bool(C.ggml_is_quantized(t._type)) {
			return false
		}
		switch {
		case strings.Contains(name, ".ffn_gate_up_exps."):
			gateUp = t
		case strings.Contains(name, ".ffn_gate_exps."):
			gate = t
		case strings.Contains(name, ".ffn_up_exps."):
			up = t
		case strings.Contains(name, ".ffn_down_exps."):
			down = t
		default:
			return false
		}
	}
	if down == nil {
		return false
	}
	if len(ts) == 3 && gate != nil && up != nil {
		return gate.ne[0] == up.ne[0] && gate.ne[1] == up.ne[1] &&
			down.ne[0] == gate.ne[1] && down.ne[1] == gate.ne[0]
	}
	if len(ts) == 2 && gateUp != nil {
		return gateUp.ne[1] == 2*down.ne[0] && down.ne[1] == gateUp.ne[0]
	}
	return false
}

// initMoECache sizes and (when allocMemory is true) allocates per-GPU dynamic LRU
// expert cache slabs for host-offloaded 3D routed expert weight tensors (#780).
func initMoECache(
	params ml.BackendParams,
	tensors map[string]*C.struct_ggml_tensor,
	layers []layerDevice,
	gpuDevs []C.ggml_backend_dev_t,
	requiredMemory *ml.BackendMemory,
	devBackends map[C.ggml_backend_dev_t]C.ggml_backend_t,
	pinnedHost bool,
	cpuBackend C.ggml_backend_t,
) (*moeCacheState, error) {
	if len(params.ExpertCache) == 0 || len(params.HostExpertLayers) == 0 {
		return nil, nil
	}

	budgetByDev := make(map[C.ggml_backend_dev_t]uint64, len(params.ExpertCache))
	memByDev := make(map[C.ggml_backend_dev_t]*ml.DeviceMemory, len(gpuDevs))
	for i, d := range gpuDevs {
		if i < len(requiredMemory.GPUs) {
			memByDev[d] = &requiredMemory.GPUs[i]
			for _, ec := range params.ExpertCache {
				if ec.DeviceID == requiredMemory.GPUs[i].DeviceID && ec.Bytes > 0 {
					budgetByDev[d] = ec.Bytes
					break
				}
			}
		}
	}
	if len(budgetByDev) == 0 {
		return nil, nil
	}

	type hostLayerSpec struct {
		layerIdx  int
		dev       C.ggml_backend_dev_t
		nExperts  int
		expBytes  uint64
		tensors   []*C.struct_ggml_tensor
		names     []string
	}

	// Collect all host-offloaded 3D routed expert weight tensors grouped by layer index.
	layerSpecs := make(map[int]*hostLayerSpec)
	layerHasBias := make(map[int]bool)
	names := make([]string, 0, len(tensors))
	for name := range tensors {
		names = append(names, name)
		if strings.Contains(name, ".ffn_") && strings.Contains(name, "_exps.bias") {
			if lidx := parseMoELayerIndex(name); lidx >= 0 {
				layerHasBias[lidx] = true
			}
		}
	}
	sort.Strings(names)

	for _, name := range names {
		t := tensors[name]
		if t == nil || t.ne[2] <= 1 || t.ne[3] != 1 {
			continue
		}
		lidx := parseMoELayerIndex(name)
		if lidx < 0 || lidx >= len(layers) || !slices.Contains(params.HostExpertLayers, lidx) {
			continue
		}
		dev := layers[lidx].d
		if budgetByDev[dev] == 0 {
			continue
		}
		spec, ok := layerSpecs[lidx]
		if !ok {
			spec = &hostLayerSpec{
				layerIdx: lidx,
				dev:      dev,
				nExperts: int(t.ne[2]),
			}
			layerSpecs[lidx] = spec
		}
		if int(t.ne[2]) != spec.nExperts || len(spec.tensors) >= C.MOE_CACHE_MAX_TENSORS {
			continue
		}
		spec.tensors = append(spec.tensors, t)
		spec.names = append(spec.names, name)
		spec.expBytes += uint64(t.nb[2])
	}

	if len(layerSpecs) == 0 {
		return nil, nil
	}

	// Group cached layers by GPU device to distribute each GPU's slab budget.
	byDev := make(map[C.ggml_backend_dev_t][]*hostLayerSpec)
	for _, spec := range layerSpecs {
		if spec.expBytes == 0 {
			continue
		}
		byDev[spec.dev] = append(byDev[spec.dev], spec)
	}

	const minSlotsPerLayer = 16
	type activeLayerPlan struct {
		spec   *hostLayerSpec
		nSlots int
	}
	var plans []activeLayerPlan
	plansByDev := make(map[C.ggml_backend_dev_t][]activeLayerPlan)

	for dev, specs := range byDev {
		sort.Slice(specs, func(i, j int) bool { return specs[i].layerIdx < specs[j].layerIdx })
		budget := budgetByDev[dev]
		var totalPerSlot uint64
		var mapOverhead uint64
		for _, sp := range specs {
			totalPerSlot += sp.expBytes
			mapOverhead += uint64(sp.nExperts)*4 + 1024
		}
		if totalPerSlot == 0 || budget <= mapOverhead {
			continue
		}
		usable := budget - mapOverhead
		slotsPerLayer := int(usable / totalPerSlot)
		if slotsPerLayer < minSlotsPerLayer {
			slog.Debug("moe cache: GPU budget too small for minimum slots, skipping GPU",
				"budget", format.HumanBytes2(budget),
				"slots", slotsPerLayer,
				"min_slots", minSlotsPerLayer)
			continue
		}

		for _, sp := range specs {
			nSlots := min(slotsPerLayer, sp.nExperts)
			if nSlots < minSlotsPerLayer && sp.nExperts >= minSlotsPerLayer {
				continue
			}
			p := activeLayerPlan{spec: sp, nSlots: nSlots}
			plans = append(plans, p)
			plansByDev[dev] = append(plansByDev[dev], p)
		}
	}

	if len(plans) == 0 {
		return nil, nil
	}

	sort.Slice(plans, func(i, j int) bool { return plans[i].spec.layerIdx < plans[j].spec.layerIdx })

	state := &moeCacheState{
		byTensor: make(map[*C.struct_ggml_tensor]moeCacheTensorBinding, len(plans)*3),
	}
	if params.AllocMemory {
		state.c = C.moe_cache_new(C.int(len(plans)))
		if state.c == nil {
			return nil, fmt.Errorf("moe cache: failed to allocate C state")
		}
		if cpuBackend != nil {
			C.moe_cache_set_cpu_backend(state.c, cpuBackend)
		}
	}

	// Build a lookup from layerIdx -> slotIdx in C array.
	slotIdxByLayer := make(map[int]int, len(plans))
	for i, p := range plans {
		slotIdxByLayer[p.spec.layerIdx] = i
	}

	// Allocate (or dry-run size) one GPU buffer per cached GPU device.
	for dev, devPlans := range plansByDev {
		bt := C.ggml_backend_dev_buffer_type(dev)
		nTensors := 0
		for _, p := range devPlans {
			nTensors += 1 + len(p.spec.tensors)
		}
		ctx := C.ggml_init(C.struct_ggml_init_params{
			mem_size: C.ggml_tensor_overhead() * C.size_t(nTensors+4),
			no_alloc: true,
		})
		if ctx == nil {
			state.close()
			return nil, fmt.Errorf("moe cache: ggml_init failed")
		}
		state.ctxs = append(state.ctxs, ctx)

		align := C.ggml_backend_buft_get_alignment(bt)
		var devAllocBytes uint64
		var bankRegionBytes uint64
		backend := devBackends[dev]

		// Allocate all bank tensors first so [bufBase, bufBase+bankRegionBytes) is
		// pure weight memory (disjoint from gpuSlotMap) and can be aliased as a
		// zero-extra-VRAM prefill staging ring (#802).
		banksByPlan := make([][]*C.struct_ggml_tensor, len(devPlans))
		for pi, p := range devPlans {
			sp := p.spec
			banks := make([]*C.struct_ggml_tensor, len(sp.tensors))
			for ti, hostT := range sp.tensors {
				bank := C.ggml_new_tensor_3d(ctx, hostT._type, hostT.ne[0], hostT.ne[1], C.int64_t(p.nSlots))
				bankName := C.CString(fmt.Sprintf("moe_cache.%s", sp.names[ti]))
				C.ggml_set_name(bank, bankName)
				C.free(unsafe.Pointer(bankName))
				sz := uint64(pad(C.ggml_backend_buft_get_alloc_size(bt, bank), align))
				devAllocBytes += sz
				bankRegionBytes += sz
				banks[ti] = bank
			}
			banksByPlan[pi] = banks
		}

		slotMapsByPlan := make([]*C.struct_ggml_tensor, len(devPlans))
		for pi, p := range devPlans {
			sp := p.spec
			slotIdx := slotIdxByLayer[sp.layerIdx]

			gpuSlotMap := C.ggml_new_tensor_2d(ctx, C.GGML_TYPE_I32, 1, C.int64_t(sp.nExperts))
			mapName := C.CString(fmt.Sprintf("moe_cache.blk.%d.slot_map", sp.layerIdx))
			C.ggml_set_name(gpuSlotMap, mapName)
			C.free(unsafe.Pointer(mapName))
			devAllocBytes += uint64(pad(C.ggml_backend_buft_get_alloc_size(bt, gpuSlotMap), align))
			slotMapsByPlan[pi] = gpuSlotMap

			if params.AllocMemory {
				if !bool(C.moe_cache_init_layer(state.c, C.int(slotIdx), C.int(sp.layerIdx), C.int(sp.nExperts), C.int(p.nSlots), backend, gpuSlotMap)) {
					state.close()
					return nil, fmt.Errorf("moe cache: failed to init layer %d", sp.layerIdx)
				}
				for ti, hostT := range sp.tensors {
					bank := banksByPlan[pi][ti]
					if !bool(C.moe_cache_add_tensor(state.c, C.int(slotIdx), hostT, bank)) {
						state.close()
						return nil, fmt.Errorf("moe cache: failed to bind tensor %s", sp.names[ti])
					}
					state.byTensor[hostT] = moeCacheTensorBinding{
						slotIdx:    slotIdx,
						bank:       bank,
						gpuSlotMap: gpuSlotMap,
					}
				}
			}
		}

		if dm := memByDev[dev]; dm != nil {
			dm.ExpertCache = devAllocBytes
		}

		if params.AllocMemory {
			buf := C.ggml_backend_alloc_ctx_tensors_from_buft(ctx, bt)
			if buf == nil {
				state.close()
				return nil, ml.ErrNoMem{BackendMemory: *requiredMemory}
			}
			C.ggml_backend_buffer_set_usage(buf, C.GGML_BACKEND_BUFFER_USAGE_WEIGHTS)
			state.buffers = append(state.buffers, buf)

			// #802: alias the prefill-idle bank region as a 1- or 2-layer GPU staging ring
			// on Pascal+ (compute_major >= 6) GPUs with pinned host weights.
			var props C.struct_ggml_backend_dev_props
			C.ggml_backend_dev_get_props(dev, &props)
			var maxLayerFullBytes uint64
			for _, p := range devPlans {
				var layerBytes uint64
				for _, hostT := range p.spec.tensors {
					layerBytes += uint64(pad(C.ggml_backend_buft_get_alloc_size(bt, hostT), align))
				}
				if layerBytes > maxLayerFullBytes {
					maxLayerFullBytes = layerBytes
				}
			}
			maxLayerFullBytes = uint64(pad(C.size_t(maxLayerFullBytes), align))
			nRing := 0
			if pinnedHost && props.compute_major >= 6 && backend != nil && bool(C.moe_cache_backend_supports_prefill(backend)) {
				nRing = prefillRingSlots(bankRegionBytes, maxLayerFullBytes)
			}
			if nRing >= 1 {
				nStageTensors := 0
				for _, p := range devPlans {
					nStageTensors += len(p.spec.tensors)
				}
				stageCtx := C.ggml_init(C.struct_ggml_init_params{
					mem_size: C.ggml_tensor_overhead() * C.size_t(nStageTensors+4),
					no_alloc: true,
				})
				if stageCtx != nil {
					devIdx := C.moe_cache_add_prefill_dev(state.c, backend, C.int(nRing), C.int(len(devPlans)), nil)
					if devIdx >= 0 {
						state.ctxs = append(state.ctxs, stageCtx)
						bufBase := C.ggml_backend_buffer_get_base(buf)
						for ord, p := range devPlans {
							ringSlot := ord % nRing
							C.moe_cache_set_prefill_layer(state.c, devIdx, C.int(ord), C.int(ringSlot), C.int(slotIdxByLayer[p.spec.layerIdx]))
							off := uint64(ringSlot) * maxLayerFullBytes
							for ti, hostT := range p.spec.tensors {
								stageT := C.ggml_new_tensor_3d(stageCtx, hostT._type, hostT.ne[0], hostT.ne[1], hostT.ne[2])
								stageName := C.CString(fmt.Sprintf("moe_prefill.%s", p.spec.names[ti]))
								C.ggml_set_name(stageT, stageName)
								C.free(unsafe.Pointer(stageName))
								stageT.buffer = buf
								stageT.data = unsafe.Add(bufBase, off)
								sz := uint64(C.ggml_nbytes(hostT))
								C.moe_cache_add_prefill_copy(state.c, devIdx, C.int(ord), stageT, hostT.data, C.size_t(sz))
								bind := state.byTensor[hostT]
								bind.prefillStage = stageT
								state.byTensor[hostT] = bind
								off += uint64(pad(C.ggml_backend_buft_get_alloc_size(bt, stageT), align))
							}
						}
					} else {
						C.ggml_free(stageCtx)
						nRing = 0
					}
				} else {
					nRing = 0
				}
			}

			// #802 item 2: enable Fiddler CPU-on-miss + prompt-warmed decaying-LFU on Pascal+
			// GPUs with pinned host weights and a CPU backend.
			fiddlerLayers := 0
			promoBudget := 0
			if pinnedHost && props.compute_major >= 6 && cpuBackend != nil && backend != nil && bool(C.moe_cache_backend_supports_fiddler(backend)) {
				var eligiblePerSlot uint64
				for _, p := range devPlans {
					if isFiddlerEligibleLayer(p.spec.names, p.spec.tensors, layerHasBias[p.spec.layerIdx]) {
						eligiblePerSlot += p.spec.expBytes
					}
				}
				if eligiblePerSlot > 0 {
					const targetPromoBatchBytes = 256 << 20 // ~256 MiB (~22 ms on PCIe Gen3 x16)
					promoBudget = int(targetPromoBatchBytes / eligiblePerSlot)
					if promoBudget < 1 {
						promoBudget = 1
					} else if promoBudget > 4 {
						promoBudget = 4
					}
					fiddlerDev := C.moe_cache_add_fiddler_dev(state.c, backend, C.int(promoBudget))
					if fiddlerDev >= 0 {
						for _, p := range devPlans {
							if isFiddlerEligibleLayer(p.spec.names, p.spec.tensors, layerHasBias[p.spec.layerIdx]) {
								if bool(C.moe_cache_enable_layer_fiddler(state.c, C.int(slotIdxByLayer[p.spec.layerIdx]), fiddlerDev)) {
									fiddlerLayers++
								}
							}
						}
					}
				}
			}

			slog.Info("moe cache enabled",
				"gpu", C.GoString(C.ggml_backend_dev_name(dev)),
				"layers", len(devPlans),
				"slots_per_layer", devPlans[0].nSlots,
				"n_experts", devPlans[0].spec.nExperts,
				"slab", format.HumanBytes2(uint64(C.ggml_backend_buffer_get_size(buf))),
				"pinned_host", pinnedHost,
				"prefill_ring", nRing,
				"prefill_layer", format.HumanBytes2(maxLayerFullBytes),
				"fiddler_layers", fiddlerLayers,
				"promo_budget", promoBudget)
		}
	}

	if !params.AllocMemory {
		// Dry-run only populated requiredMemory.GPUs[i].ExpertCache; free temporary contexts.
		state.close()
		return nil, nil
	}

	return state, nil
}

func (m *moeCacheState) stats() (hits, misses, h2dBytes, evalCalls, copyStreamTransfers uint64) {
	if m == nil || m.c == nil {
		return 0, 0, 0, 0, 0
	}
	var h, mi, b, ec, ct C.uint64_t
	C.moe_cache_stats(m.c, &h, &mi, &b, &ec, &ct)
	return uint64(h), uint64(mi), uint64(b), uint64(ec), uint64(ct)
}

func (m *moeCacheState) fiddlerStats() (cpuMisses, promos, rebalances uint64) {
	if m == nil || m.c == nil {
		return 0, 0, 0
	}
	var cm, pr, rb C.uint64_t
	C.moe_cache_fiddler_stats(m.c, &cm, &pr, &rb)
	return uint64(cm), uint64(pr), uint64(rb)
}

// newMoECacheForTest creates an in-memory CPU-backed moeCacheState for unit testing.
func newMoECacheForTest(b *Backend, hostWeights []*Tensor, nSlots int) (*moeCacheState, error) {
	if len(hostWeights) == 0 {
		return nil, fmt.Errorf("need at least one host weight tensor")
	}
	nExperts := int(hostWeights[0].t.ne[2])
	state := &moeCacheState{
		c:        C.moe_cache_new(1),
		byTensor: make(map[*C.struct_ggml_tensor]moeCacheTensorBinding, len(hostWeights)),
	}
	if state.c == nil {
		return nil, fmt.Errorf("moe_cache_new failed")
	}
	if b == nil {
		if !bool(C.moe_cache_init_layer(state.c, 0, 0, C.int(nExperts), C.int(nSlots), nil, nil)) {
			state.close()
			return nil, fmt.Errorf("moe_cache_init_layer failed")
		}
		return state, nil
	}

	backend := b.schedBackends[0]
	bt := b.schedBufts[0]
	ctx := C.ggml_init(C.struct_ggml_init_params{
		mem_size: C.ggml_tensor_overhead() * C.size_t(len(hostWeights)+4),
		no_alloc: true,
	})
	if ctx == nil {
		state.close()
		return nil, fmt.Errorf("ggml_init failed")
	}
	state.ctxs = append(state.ctxs, ctx)

	gpuSlotMap := C.ggml_new_tensor_2d(ctx, C.GGML_TYPE_I32, 1, C.int64_t(nExperts))
	if !bool(C.moe_cache_init_layer(state.c, 0, 0, C.int(nExperts), C.int(nSlots), backend, gpuSlotMap)) {
		state.close()
		return nil, fmt.Errorf("moe_cache_init_layer failed")
	}

	for _, hw := range hostWeights {
		bank := C.ggml_new_tensor_3d(ctx, hw.t._type, hw.t.ne[0], hw.t.ne[1], C.int64_t(nSlots))
		if !bool(C.moe_cache_add_tensor(state.c, 0, hw.t, bank)) {
			state.close()
			return nil, fmt.Errorf("moe_cache_add_tensor failed")
		}
		state.byTensor[hw.t] = moeCacheTensorBinding{
			slotIdx:    0,
			bank:       bank,
			gpuSlotMap: gpuSlotMap,
		}
	}

	buf := C.ggml_backend_alloc_ctx_tensors_from_buft(ctx, bt)
	if buf == nil {
		state.close()
		return nil, fmt.Errorf("ggml_backend_alloc_ctx_tensors_from_buft failed")
	}
	state.buffers = append(state.buffers, buf)
	return state, nil
}

func newMoECachePureForTest(nExperts, nSlots int) *moeCacheState {
	state := &moeCacheState{
		c:        C.moe_cache_new(1),
		byTensor: make(map[*C.struct_ggml_tensor]moeCacheTensorBinding),
	}
	if state.c == nil || !bool(C.moe_cache_init_layer(state.c, 0, 0, C.int(nExperts), C.int(nSlots), nil, nil)) {
		state.close()
		return nil
	}
	return state
}

func (m *moeCacheState) stepPureForTest(ids []int32) bool {
	if m == nil || m.c == nil || len(ids) == 0 {
		return false
	}
	return bool(C.moe_cache_step_layer_ids(m.c, 0, (*C.int32_t)(unsafe.Pointer(&ids[0])), C.int(len(ids)), false))
}

func (m *moeCacheState) hostSlotMapForTest() []int32 {
	if m == nil || m.c == nil {
		return nil
	}
	l := m.c.layers
	n := int(l.n_experts)
	out := make([]int32, n)
	src := unsafe.Slice((*int32)(unsafe.Pointer(l.host_slot_map)), n)
	copy(out, src)
	return out
}

func (m *moeCacheState) installCopyHooksForTest() {
	if m == nil || m.c == nil {
		return
	}
	C.moe_test_install_copy_hooks(m.c, 0)
}

func (m *moeCacheState) copyHookStatsForTest() (setCalls, recordCalls uint64, matchedSlotMap bool) {
	if m == nil || m.c == nil {
		return 0, 0, false
	}
	return uint64(C.moe_test_get_copy_set_calls()), uint64(C.moe_test_get_copy_record_calls()),
		C.moe_test_get_last_recorded_slot_map() == m.c.layers.gpu_slot_map
}

func (m *moeCacheState) invalidateAllForTest() {
	if m == nil || m.c == nil {
		return
	}
	C.moe_cache_invalidate_all(m.c)
}

func (m *moeCacheState) installPrefillHookForTest(nRing, nLayers int) int {
	if m == nil || m.c == nil {
		return -1
	}
	return int(C.moe_test_add_prefill_dev(m.c, C.int(nRing), C.int(nLayers)))
}

func (m *moeCacheState) prefillHookStatsForTest() (armCalls, disarmCalls uint64, lastLayers, lastRing int) {
	return uint64(C.moe_test_get_prefill_arm_calls()), uint64(C.moe_test_get_prefill_disarm_calls()),
		int(C.moe_test_get_prefill_last_n_layers()), int(C.moe_test_get_prefill_last_n_ring())
}

func (m *moeCacheState) enableFiddlerForTest(b *Backend, promoBudget int) int {
	if m == nil || m.c == nil {
		return -1
	}
	if b != nil && len(b.schedBackends) > 0 {
		C.moe_cache_set_cpu_backend(m.c, b.schedBackends[len(b.schedBackends)-1])
	}
	return int(C.moe_test_enable_fiddler(m.c, C.int(promoBudget)))
}

func (m *moeCacheState) setPromoReadyForTest(ready bool) {
	C.moe_test_set_promo_ready(C.bool(ready))
}

func (m *moeCacheState) promoHookStatsForTest() (recordCalls, syncCalls uint64) {
	return uint64(C.moe_test_get_promo_record_calls()), uint64(C.moe_test_get_promo_sync_calls())
}

func (m *moeCacheState) tallyPrefillIDsForTest(ids []int32) {
	if m == nil || m.c == nil || len(ids) == 0 {
		return
	}
	C.moe_cache_tally_prefill_ids(m.c, 0, (*C.int32_t)(unsafe.Pointer(&ids[0])), C.size_t(len(ids)))
}

func (m *moeCacheState) beginDecodeForTest() {
	if m != nil && m.c != nil {
		C.moe_cache_begin_decode(m.c)
	}
}

func (m *moeCacheState) endDecodeForTest() {
	if m != nil && m.c != nil {
		C.moe_cache_end_decode(m.c)
	}
}

func (m *moeCacheState) slotStatesForTest() []uint8 {
	if m == nil || m.c == nil {
		return nil
	}
	l := m.c.layers
	n := int(l.n_slots)
	out := make([]uint8, n)
	src := unsafe.Slice((*uint8)(unsafe.Pointer(l.slot_state)), n)
	copy(out, src)
	return out
}

func (m *moeCacheState) expFreqForTest() []float32 {
	if m == nil || m.c == nil {
		return nil
	}
	l := m.c.layers
	n := int(l.n_experts)
	out := make([]float32, n)
	src := unsafe.Slice((*float32)(unsafe.Pointer(l.exp_freq)), n)
	copy(out, src)
	return out
}

const (
	slotStateEmptyForTest    uint8 = C.MOE_SLOT_EMPTY
	slotStateLoadingForTest  uint8 = C.MOE_SLOT_LOADING
	slotStateResidentForTest uint8 = C.MOE_SLOT_RESIDENT
	slotStateDrainingForTest uint8 = C.MOE_SLOT_DRAINING

	gluOpSwigluForTest = int(C.GGML_GLU_OP_SWIGLU)
	gluOpGegluForTest  = int(C.GGML_GLU_OP_GEGLU)
)

func (m *moeCacheState) runFiddlerCPUForTest(
	hostGate, hostUp, hostDown *Tensor,
	swapped bool,
	gluOp int,
	x []float32,
	topK int,
) ([]float32, []int) {
	if m == nil || m.c == nil || hostGate == nil || hostDown == nil {
		return nil, nil
	}
	bankGate := m.byTensor[hostGate.t].bank
	var bankUp *C.struct_ggml_tensor
	if hostUp != nil {
		bankUp = m.byTensor[hostUp.t].bank
	}
	bankDown := m.byTensor[hostDown.t].bank
	nEmbd := len(x)
	out := make([]float32, topK*nEmbd)
	outSlotsC := make([]C.int, topK)
	n := int(C.moe_cache_fiddler_run_cpu(
		unsafe.Pointer(m.c),
		bankGate, bankUp, bankDown,
		C.bool(swapped), C.int(gluOp),
		(*C.float)(unsafe.Pointer(&x[0])), C.int(nEmbd),
		(*C.float)(unsafe.Pointer(&out[0])),
		(*C.int)(unsafe.Pointer(&outSlotsC[0])),
	))
	outSlots := make([]int, n)
	for i := range n {
		outSlots[i] = int(outSlotsC[i])
	}
	return out[:n*nEmbd], outSlots
}

func (m *moeCacheState) armPrefillForTest(enable bool) {
	if m != nil && m.c != nil {
		C.moe_cache_arm_prefill(m.c, C.bool(enable))
	}
}

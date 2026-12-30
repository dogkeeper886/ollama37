package ggml

// #include <stdlib.h>
// #include "ggml.h"
// #include "ggml-backend.h"
// #include "moe_cache.h"
//
// static uint64_t moe_test_copy_set_calls = 0;
// static uint64_t moe_test_copy_record_calls = 0;
// static const struct ggml_tensor * moe_test_last_recorded_slot_map = NULL;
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
// static void moe_test_install_copy_hooks(moe_cache_t * cache, int slot_idx) {
//     moe_test_copy_set_calls = 0;
//     moe_test_copy_record_calls = 0;
//     moe_test_last_recorded_slot_map = NULL;
//     moe_cache_set_copy_hooks(cache, slot_idx, moe_test_copy_set_async, moe_test_copy_record);
// }
//
// static uint64_t moe_test_get_copy_set_calls(void) { return moe_test_copy_set_calls; }
// static uint64_t moe_test_get_copy_record_calls(void) { return moe_test_copy_record_calls; }
// static const struct ggml_tensor * moe_test_get_last_recorded_slot_map(void) { return moe_test_last_recorded_slot_map; }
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
	slotIdx    int
	bank       *C.struct_ggml_tensor
	gpuSlotMap *C.struct_ggml_tensor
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
		total := hits + misses
		if total > 0 {
			slog.Debug("moe cache progress",
				"tokens", m.decodeTokens,
				"hits", hits,
				"misses", misses,
				"hit_rate", fmt.Sprintf("%.1f%%", float64(hits)*100.0/float64(total)),
				"h2d", format.HumanBytes2(h2dBytes),
				"eval_calls", evalCalls,
				"copy_stream_transfers", copyTransfers)
		}
	}
}

func (m *moeCacheState) close() {
	if m == nil {
		return
	}
	if m.c != nil {
		var hits, misses, h2dBytes, evalCalls, copyTransfers C.uint64_t
		C.moe_cache_stats(m.c, &hits, &misses, &h2dBytes, &evalCalls, &copyTransfers)
		total := uint64(hits) + uint64(misses)
		if total > 0 {
			hitPct := float64(hits) * 100.0 / float64(total)
			slog.Info("moe cache stats",
				"hits", uint64(hits),
				"misses", uint64(misses),
				"hit_rate", fmt.Sprintf("%.1f%%", hitPct),
				"h2d", format.HumanBytes2(uint64(h2dBytes)),
				"eval_calls", uint64(evalCalls),
				"copy_stream_transfers", uint64(copyTransfers))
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
	names := make([]string, 0, len(tensors))
	for name := range tensors {
		names = append(names, name)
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
		backend := devBackends[dev]

		for _, p := range devPlans {
			sp := p.spec
			slotIdx := slotIdxByLayer[sp.layerIdx]

			gpuSlotMap := C.ggml_new_tensor_2d(ctx, C.GGML_TYPE_I32, 1, C.int64_t(sp.nExperts))
			mapName := C.CString(fmt.Sprintf("moe_cache.blk.%d.slot_map", sp.layerIdx))
			C.ggml_set_name(gpuSlotMap, mapName)
			C.free(unsafe.Pointer(mapName))
			devAllocBytes += uint64(pad(C.ggml_backend_buft_get_alloc_size(bt, gpuSlotMap), align))

			if params.AllocMemory {
				if !bool(C.moe_cache_init_layer(state.c, C.int(slotIdx), C.int(sp.layerIdx), C.int(sp.nExperts), C.int(p.nSlots), backend, gpuSlotMap)) {
					state.close()
					return nil, fmt.Errorf("moe cache: failed to init layer %d", sp.layerIdx)
				}
			}

			for ti, hostT := range sp.tensors {
				bank := C.ggml_new_tensor_3d(ctx, hostT._type, hostT.ne[0], hostT.ne[1], C.int64_t(p.nSlots))
				bankName := C.CString(fmt.Sprintf("moe_cache.%s", sp.names[ti]))
				C.ggml_set_name(bank, bankName)
				C.free(unsafe.Pointer(bankName))
				devAllocBytes += uint64(pad(C.ggml_backend_buft_get_alloc_size(bt, bank), align))

				if params.AllocMemory {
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

			slog.Info("moe cache enabled",
				"gpu", C.GoString(C.ggml_backend_dev_name(dev)),
				"layers", len(devPlans),
				"slots_per_layer", devPlans[0].nSlots,
				"n_experts", devPlans[0].spec.nExperts,
				"slab", format.HumanBytes2(uint64(C.ggml_backend_buffer_get_size(buf))),
				"pinned_host", pinnedHost)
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

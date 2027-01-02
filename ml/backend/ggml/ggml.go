package ggml

// #cgo linux LDFLAGS: -lrt -lpthread -ldl -lstdc++ -lm
// #cgo windows LDFLAGS: -lpthread
// #cgo CPPFLAGS: -I${SRCDIR}/ggml/include
// #include <stdlib.h>
// #include <stdint.h>
// #include "ggml.h"
// #include "ggml-cpu.h"
// #include "ggml-backend.h"
// #include "moe_cache.h"
//
// typedef struct ggml_threadpool * (*ollama_threadpool_new_fn)(struct ggml_threadpool_params *);
// typedef void (*ollama_threadpool_free_fn)(struct ggml_threadpool *);
// typedef void (*ollama_cpu_set_threadpool_fn)(ggml_backend_t, ggml_threadpool_t);
//
// static struct ggml_threadpool * ollama_cpu_threadpool_new(ggml_backend_t backend, int n_threads) {
//     if (!backend || n_threads <= 1) {
//         return NULL;
//     }
//     ggml_backend_dev_t dev = ggml_backend_get_device(backend);
//     if (!dev) {
//         return NULL;
//     }
//     ggml_backend_reg_t reg = ggml_backend_dev_backend_reg(dev);
//     if (!reg) {
//         return NULL;
//     }
//     ollama_threadpool_new_fn new_fn = (ollama_threadpool_new_fn) ggml_backend_reg_get_proc_address(reg, "ggml_threadpool_new");
//     ollama_cpu_set_threadpool_fn set_fn = (ollama_cpu_set_threadpool_fn) ggml_backend_reg_get_proc_address(reg, "ggml_backend_cpu_set_threadpool");
//     if (!new_fn || !set_fn) {
//         return NULL;
//     }
//     struct ggml_threadpool_params tpp = ggml_threadpool_params_default(n_threads);
//     struct ggml_threadpool * tp = new_fn(&tpp);
//     if (!tp) {
//         return NULL;
//     }
//     set_fn(backend, tp);
//     return tp;
// }
//
// static void ollama_cpu_threadpool_free(ggml_backend_t backend, struct ggml_threadpool * tp) {
//     if (!tp) {
//         return;
//     }
//     if (backend) {
//         ggml_backend_dev_t dev = ggml_backend_get_device(backend);
//         ggml_backend_reg_t reg = dev ? ggml_backend_dev_backend_reg(dev) : NULL;
//         if (reg) {
//             ollama_cpu_set_threadpool_fn set_fn = (ollama_cpu_set_threadpool_fn) ggml_backend_reg_get_proc_address(reg, "ggml_backend_cpu_set_threadpool");
//             if (set_fn) {
//                 set_fn(backend, NULL);
//             }
//             ollama_threadpool_free_fn free_fn = (ollama_threadpool_free_fn) ggml_backend_reg_get_proc_address(reg, "ggml_threadpool_free");
//             if (free_fn) {
//                 free_fn(tp);
//                 return;
//             }
//         }
//     }
// }
import "C"

import (
	"cmp"
	"context"
	"encoding/binary"
	"errors"
	"fmt"
	"io"
	"log/slog"
	"maps"
	"os"
	"runtime"
	"slices"
	"strconv"
	"strings"
	"sync"
	"sync/atomic"
	"unicode"
	"unsafe"

	"github.com/ollama/ollama/envconfig"
	"github.com/ollama/ollama/format"
	"github.com/ollama/ollama/fs"
	fsggml "github.com/ollama/ollama/fs/ggml"
	"github.com/ollama/ollama/logutil"
	"github.com/ollama/ollama/ml"
	ggml "github.com/ollama/ollama/ml/backend/ggml/ggml/src"
	"github.com/ollama/ollama/ml/nn/rope"
	"golang.org/x/sync/errgroup"
)

var (
	cpus, accels, gpus []C.ggml_backend_dev_t
	backends           map[C.ggml_backend_dev_t]C.ggml_backend_t

	// Persistent CPU threadpool shared across active backends on the singleton CPU ggml_backend_t (#793).
	cpuThreadpoolMu      sync.Mutex
	cpuThreadpoolBackend C.ggml_backend_t
	cpuThreadpool        *C.struct_ggml_threadpool
	cpuThreadpoolThreads int
	cpuThreadpoolRefs    int
)

func acquireCPUThreadpool(b C.ggml_backend_t, nThreads int) (C.ggml_backend_t, *C.struct_ggml_threadpool) {
	if b == nil || nThreads <= 1 {
		return nil, nil
	}
	cpuThreadpoolMu.Lock()
	defer cpuThreadpoolMu.Unlock()

	if cpuThreadpool != nil && cpuThreadpoolBackend == b && cpuThreadpoolThreads == nThreads {
		cpuThreadpoolRefs++
		return b, cpuThreadpool
	}
	if cpuThreadpool != nil && cpuThreadpoolRefs == 0 {
		C.ollama_cpu_threadpool_free(cpuThreadpoolBackend, cpuThreadpool)
		cpuThreadpool = nil
		cpuThreadpoolBackend = nil
		cpuThreadpoolThreads = 0
	}
	if cpuThreadpool != nil {
		// Another active backend holds a pool on this singleton CPU backend; keep using it until closed.
		cpuThreadpoolRefs++
		return cpuThreadpoolBackend, cpuThreadpool
	}
	tp := C.ollama_cpu_threadpool_new(b, C.int(nThreads))
	if tp == nil {
		return nil, nil
	}
	cpuThreadpoolBackend = b
	cpuThreadpool = tp
	cpuThreadpoolThreads = nThreads
	cpuThreadpoolRefs = 1
	slog.Debug("attached persistent ggml CPU threadpool", "n_threads", nThreads)
	return b, tp
}

func releaseCPUThreadpool(b C.ggml_backend_t, tp *C.struct_ggml_threadpool) {
	if tp == nil {
		return
	}
	cpuThreadpoolMu.Lock()
	defer cpuThreadpoolMu.Unlock()

	if tp != cpuThreadpool {
		C.ollama_cpu_threadpool_free(b, tp)
		return
	}
	if cpuThreadpoolRefs > 0 {
		cpuThreadpoolRefs--
	}
	if cpuThreadpoolRefs == 0 {
		C.ollama_cpu_threadpool_free(cpuThreadpoolBackend, cpuThreadpool)
		cpuThreadpool = nil
		cpuThreadpoolBackend = nil
		cpuThreadpoolThreads = 0
	}
}

// selectSchedBuft pins the CPU scheduler compute buffer in CUDA_Host (matching
// llama-context.cpp) during real allocations so GPU<->CPU split-boundary
// transfers avoid pageable staging copies (#795). Dry-run fit passes keep the
// default CPU buffer type so hostBuft->no_alloc is not toggled unnecessarily.
func selectSchedBuft(b C.ggml_backend_t, defaultBt, hostBuft C.ggml_backend_buffer_type_t, allocMemory bool) C.ggml_backend_buffer_type_t {
	if allocMemory && hostBuft != nil && bool(C.ggml_backend_is_cpu(b)) && bool(C.ggml_backend_supports_buft(b, hostBuft)) {
		return hostBuft
	}
	return defaultBt
}

func backendDefaultBuft(b C.ggml_backend_t) C.ggml_backend_buffer_type_t {
	return C.ggml_backend_get_default_buffer_type(b)
}

func deviceHostBuft(d C.ggml_backend_dev_t) C.ggml_backend_buffer_type_t {
	return C.ggml_backend_dev_host_buffer_type(d)
}

var initDevices = sync.OnceFunc(func() {
	ggml.OnceLoad()

	backends = make(map[C.ggml_backend_dev_t]C.ggml_backend_t)
	for i := range C.ggml_backend_dev_count() {
		d := C.ggml_backend_dev_get(i)

		switch C.ggml_backend_dev_type(d) {
		case C.GGML_BACKEND_DEVICE_TYPE_CPU:
			if len(cpus) == 0 {
				// only the first cpu device should be used
				cpus = append(cpus, d)
			}
		case C.GGML_BACKEND_DEVICE_TYPE_ACCEL:
			accels = append(accels, d)
		case C.GGML_BACKEND_DEVICE_TYPE_GPU,
			C.GGML_BACKEND_DEVICE_TYPE_IGPU:
			gpus = append(gpus, d)
		}

		backends[d] = C.ggml_backend_dev_init(d, nil)
	}
})

type layerDevice struct {
	d  C.ggml_backend_dev_t
	bt C.ggml_backend_buffer_type_t
}

type Backend struct {
	// modelPath is the location of the model data
	modelPath string

	// tensorItems is every tensor to load: the model's, then any projector's
	tensorItems []*fsggml.Tensor

	// tensorSources locates tensors that are not in the model file
	tensorSources map[string]tensorSource

	meta *fsggml.GGML

	// allocMemory means that memory should be allocated for tensors and not
	// just a dry run
	allocMemory bool

	// tensorLoadTargets maps from the name of the tensor in the file
	// to the name that is used by the model definition
	tensorLoadTargets map[string][]string

	schedMu       sync.Mutex // Only one Compute can run at a time
	sched         C.ggml_backend_sched_t
	schedBackends []C.ggml_backend_t
	schedBufts    []C.ggml_backend_buffer_type_t

	cpuBackend    C.ggml_backend_t
	cpuThreadpool *C.struct_ggml_threadpool

	tensors map[string]*C.struct_ggml_tensor

	// input is the backend buffer type used for inputs
	input C.ggml_backend_buffer_type_t

	// hostBuft is a pinned host buffer type (e.g. CUDA_Host) for async D2H transfers
	hostBuft C.ggml_backend_buffer_type_t

	// output is the backend device used for outputs
	output C.ggml_backend_dev_t

	// layers is the backend used for repeating layers
	layers map[int]layerDevice

	// hostExpertLayers lists repeating layer indices whose routed MoE experts live in host RAM (#753)
	hostExpertLayers []int

	// requiredMemory is the cumulative memory allocations needed by the backend
	requiredMemory *ml.BackendMemory

	// gpuDevices holds the GPU device handles parallel to requiredMemory.GPUs,
	// so per-device allocation labels (#98) can be read at report time.
	gpuDevices []C.ggml_backend_dev_t

	// btDeviceMemory maps from a buffer type to the memory allocations associated with that device
	btDeviceMemory map[C.ggml_backend_buffer_type_t]*ml.DeviceMemory

	// hadamard holds optional prism.hadamard activation/embedding transform state.
	hadamard *hadamardState

	// moeCache holds optional per-GPU dynamic LRU cache state for host-spilled MoE experts (#780).
	moeCache *moeCacheState

	flashAttention bool

	// attnScoreBytes caps the attention scores one query chunk holds without flash
	// attention; 0 runs every query row at once (#609).
	attnScoreBytes int64

	// groupHeads multiplies the query heads that share a key/value head in one matmul:
	// Kepler converts the f16 cache to FP32 for every matmul (#615)
	groupHeads bool

	// gatedDeltaStep enables the fused Gated DeltaNet decode op (#571): every GPU is CUDA below cc 5.0 (Kepler)
	gatedDeltaStep bool

	// maxGraphNodes is the maximum allowed number of graph nodes in this scheduler
	maxGraphNodes int

	// weightBuffers are the GGML contexts and buffers for allocating weights
	weightBuffers map[*C.struct_ggml_context]C.ggml_backend_buffer_t
}

var once sync.Once

func New(modelPath string, params ml.BackendParams) (ml.Backend, error) {
	r, err := os.Open(modelPath)
	if err != nil {
		return nil, err
	}
	defer r.Close()

	meta, err := fsggml.Decode(r, -1)
	if err != nil {
		return nil, err
	}

	items := meta.Tensors().Items()
	sources := make(map[string]tensorSource)
	if params.ProjectorPath != "" {
		projTensors, src, err := loadProjector(params.ProjectorPath, meta.KV())
		if err != nil {
			return nil, fmt.Errorf("loading projector: %w", err)
		}
		for _, t := range projTensors {
			sources[t.Name] = src
		}
		items = append(slices.Clip(items), projTensors...)
	}
	if params.DraftPath != "" {
		draftTensors, src, err := loadDraft(params.DraftPath, meta.KV())
		if err != nil {
			return nil, fmt.Errorf("loading draft model: %w", err)
		}
		for _, t := range draftTensors {
			sources[t.Name] = src
		}
		items = append(slices.Clip(items), draftTensors...)
	}

	once.Do(func() {
		slog.Info(
			"",
			"architecture", meta.KV().Architecture(),
			"file_type", meta.KV().FileType(),
			"name", meta.KV().String("general.name"),
			"description", meta.KV().String("general.description"),
			"num_tensors", len(meta.Tensors().Items()),
			"num_key_values", len(meta.KV()),
		)
	})

	initDevices()

	var requiredMemory ml.BackendMemory
	btDeviceMemory := make(map[C.ggml_backend_buffer_type_t]*ml.DeviceMemory)

	type deviceBufferType struct {
		d   C.ggml_backend_dev_t
		bts []C.ggml_backend_buffer_type_t
	}

	blocks := int(meta.KV().BlockCount())

	// llama.cpp-format GGUFs (qwen35, qwen35moe) count their MTP (nextn) draft blocks in
	// block_count and append them after the decoder stack. No model here runs them — they
	// are the speculative-decoding head (#461), and qwen35 builds block_count minus
	// nextn_predict_layers blocks — so allocating them only costs VRAM: 251-525 MiB per
	// model on the K80 (#489). Drop them from the tensor list, so they are neither
	// allocated nor read. block_count keeps its slots: layer indices, the output layer's
	// included, stay where the scheduler put them, and the unused slot weighs nothing.
	if nextn := int(meta.KV().Uint("nextn_predict_layers")); nextn > 0 && nextn < blocks {
		firstUnused := blocks - nextn
		kept := make([]*fsggml.Tensor, 0, len(items))
		var skipped int
		var skippedBytes uint64
		for _, t := range items {
			if i, ok := blockIndex(t.Name); ok && i >= firstUnused {
				skipped++
				skippedBytes += t.Size()
				continue
			}
			kept = append(kept, t)
		}
		items = kept
		slog.Info("skipping unused nextn blocks", "blocks", nextn, "first", firstUnused,
			"tensors", skipped, "size", format.HumanBytes2(skippedBytes))
	}

	// create list of buffer types for the cpu
	cpuDeviceBufferType := deviceBufferType{d: C.ggml_backend_dev_by_type(C.GGML_BACKEND_DEVICE_TYPE_CPU)}
	for _, d := range append(accels, append(gpus, cpus...)...) {
		switch C.ggml_backend_dev_type(d) {
		case C.GGML_BACKEND_DEVICE_TYPE_CPU,
			C.GGML_BACKEND_DEVICE_TYPE_ACCEL:
			bt := C.ggml_backend_dev_buffer_type(d)
			cpuDeviceBufferType.bts = append(cpuDeviceBufferType.bts, bt)

			btDeviceMemory[C.ggml_backend_dev_buffer_type(d)] = &requiredMemory.CPU
		}
	}

	requiredMemory.CPU.Name = C.GoString(C.ggml_backend_dev_name(cpuDeviceBufferType.d))
	var props C.struct_ggml_backend_dev_props
	C.ggml_backend_dev_get_props(cpuDeviceBufferType.d, &props)
	requiredMemory.CPU.ID = C.GoString(props.id)
	requiredMemory.CPU.Library = C.GoString(props.library)
	requiredMemory.CPU.Weights = make([]uint64, blocks+1)
	requiredMemory.CPU.Cache = make([]uint64, blocks+1)
	requiredMemory.ExpertWeights = make([]uint64, blocks+1)

	// create list of buffer types for each gpu
	var gpuDeviceBufferTypes []deviceBufferType
	requiredMemory.GPUs = make([]ml.DeviceMemory, len(gpus))
	allCUDA := len(gpus) > 0
	hasKepler := false
	for i, d := range gpus {
		bt := C.ggml_backend_dev_buffer_type(d)
		gpuDeviceBufferTypes = append(gpuDeviceBufferTypes, deviceBufferType{
			d:   d,
			bts: append([]C.ggml_backend_buffer_type_t{bt}, cpuDeviceBufferType.bts...),
		})

		btDeviceMemory[bt] = &requiredMemory.GPUs[i]
		requiredMemory.GPUs[i].Name = C.GoString(C.ggml_backend_dev_name(d))
		var props C.struct_ggml_backend_dev_props
		C.ggml_backend_dev_get_props(d, &props)
		requiredMemory.GPUs[i].ID = C.GoString(props.id)
		requiredMemory.GPUs[i].Library = C.GoString(props.library)
		if requiredMemory.GPUs[i].Library != "CUDA" {
			allCUDA = false
		} else if props.compute_major < 5 {
			hasKepler = true
		}
		requiredMemory.GPUs[i].Weights = make([]uint64, blocks+1)
		requiredMemory.GPUs[i].Cache = make([]uint64, blocks+1)
	}

	// inputs always use cpu
	input := cpuDeviceBufferType

	var hostBuft C.ggml_backend_buffer_type_t
	for _, d := range gpus {
		if bt := C.ggml_backend_dev_host_buffer_type(d); bt != nil {
			hostBuft = bt
			btDeviceMemory[hostBuft] = &requiredMemory.CPU
			break
		}
	}
	hostExpertBts := input.bts
	if params.AllocMemory && len(params.ExpertCache) > 0 && hostBuft != nil {
		// Pin host-offloaded MoE expert weights in CUDA_Host so async PCIe H2D DMA runs at full
		// link speed; buffer allocation below falls back to CPU RAM if pinning fails (#780).
		hostExpertBts = []C.ggml_backend_buffer_type_t{hostBuft}
	}

	assignLayer := func(layer int) deviceBufferType {
		for _, p := range params.GPULayers {
			for _, l := range p.Layers {
				if l == layer {
					for i := range requiredMemory.GPUs {
						if requiredMemory.GPUs[i].DeviceID == p.DeviceID {
							return gpuDeviceBufferTypes[i]
						}
					}

					return cpuDeviceBufferType
				}
			}
		}

		return cpuDeviceBufferType
	}

	// repeating layers are assigned based on their index in reverse order, e.g. i / (block_count + 1)
	layers := make([]deviceBufferType, blocks)
	for i := range layers {
		layers[i] = assignLayer(i)
	}

	// outputs are assigned iff allowed by splits and configured number of gpu layers
	output := assignLayer(blocks)

	maxTensors := len(items)
	maxTensors += 1
	// each layer has at most 2 extra tensors for rope operations
	maxTensors += blocks * 2

	type tensor struct {
		source *fsggml.Tensor
		target string
	}

	// some tensors are mapped to different names so keep a list
	targets := make(map[string][]string)

	// createTensor's layer for weights that stay in system memory without counting as input weights
	const hostLayer = -2

	// contexts are shared by tensors of the same buffer type
	ctxs := make(map[C.ggml_backend_buffer_type_t]*C.struct_ggml_context)
	createTensor := func(t tensor, bts []C.ggml_backend_buffer_type_t, layer int) uint64 {
		for _, bt := range bts {
			if _, ok := ctxs[bt]; !ok {
				ctxs[bt] = C.ggml_init(C.struct_ggml_init_params{
					mem_size: C.ggml_tensor_overhead() * C.size_t(maxTensors),
					no_alloc: true,
				})
			}

			targets[t.source.Name] = append(targets[t.source.Name], t.target)

			name := t.source.Name
			if t.target != "" {
				name = t.target
			}

			cname := C.CString(name)
			defer C.free(unsafe.Pointer(cname))
			if tt := C.ggml_get_tensor(ctxs[bt], cname); tt != nil {
				return 0
			}

			kind := t.source.Kind
			if t.source.Kind == 4 {
				// transform raw mxfp4 stream to ggml mxfp4 format
				kind = 39
			} else if t.source.Kind == uint32(fsggml.TensorTypeBF16) && strings.HasSuffix(t.source.Name, "_exps.bias") {
				// transform "_exps.bias" from bf16 to fp32; add_ids only supports fp32 tensors
				kind = uint32(fsggml.TensorTypeF32)
			}

			tt := C.ggml_new_tensor(ctxs[bt], kind, C.int(len(t.source.Shape)), (*C.int64_t)(unsafe.Pointer(&t.source.Shape[0])))
			C.ggml_set_name(tt, cname)

			logutil.Trace("created tensor", "name", name, "shape", t.source.Shape, "dtype", t.source.Kind, "buffer_type", C.GoString(C.ggml_backend_buft_name(bt)))

			size := pad(C.ggml_backend_buft_get_alloc_size(bt, tt), C.ggml_backend_buft_get_alignment(bt))
			if layer == -1 {
				requiredMemory.InputWeights += uint64(size)
			} else if layer == hostLayer {
				requiredMemory.HostWeights += uint64(size)
			} else {
				btDeviceMemory[bt].Weights[layer] += uint64(size)
			}

			//nolint:staticcheck // TODO: check if buffer type supports this tensor
			return uint64(size)
		}

		return 0
	}

	contains := func(s string, parts ...string) bool {
		split := strings.Split(s, ".")
		for _, part := range parts {
			if slices.Contains(split, part) {
				return true
			}
		}

		return false
	}

	isRoutedExpertTensor := func(name string) bool {
		return strings.Contains(name, ".ffn_") && strings.Contains(name, "_exps.")
	}

	for _, t := range items {
		switch {
		case strings.HasPrefix(t.Name, "draft."):
			// An MTP drafter (#461) reads the cache of the target's last layers: keep it with the output layer,
			// which sits on their device.
			createTensor(tensor{source: t}, output.bts, blocks)
		case contains(t.Name, "position_embd", "token_embd", "token_norm_embd", "token_types"):
			createTensor(tensor{source: t}, input.bts, -1)
			if _, ok := meta.Tensors().GroupLayers()["output"]; !ok && t.Name == "token_embd.weight" {
				createTensor(tensor{source: t, target: "output.weight"}, output.bts, blocks)
			}
		case t.Name == "per_layer_token_embd.weight" && slices.Contains([]string{"qwen4exp", "gemma4", "gemma3n"}, meta.KV().Architecture()):
			// Per-layer embedding tables are multi-GiB and each token reads one row; keep them in host RAM (#639, #683).
			createTensor(tensor{source: t}, input.bts, hostLayer)
		case contains(t.Name, "cls", "output", "output_norm", "output_hc_down", "output_hc_norm", "output_hc_up",
			"altup_proj", "altup_unembd_proj",
			"per_layer_token_embd", "per_layer_model_proj", "per_layer_proj_norm"):
			createTensor(tensor{source: t}, output.bts, blocks)
		case strings.HasPrefix(t.Name, "v.") || strings.HasPrefix(t.Name, "mm.") || strings.HasPrefix(t.Name, "a."):
			// Keep vision/audio encoder and projector weights in host RAM so text-only requests
			// don't pay multi-hundred-MiB to 1+ GiB VRAM per model; batched vision ops still
			// offload dynamically on image requests (#684).
			createTensor(tensor{source: t}, input.bts, hostLayer)
		case contains(t.Name, "rope_freqs", "rope_factors_long", "rope_factors_short"):
			// these tensors should be repeated per layer
			for i, layer := range layers {
				createTensor(tensor{
					source: t,
					target: "blk." + strconv.Itoa(i) + "." + t.Name,
				}, layer.bts, i)
			}
		default:
			layerIndex := -1
			if fields := strings.FieldsFunc(t.Name, func(r rune) bool { return !unicode.IsNumber(r) }); len(fields) > 0 {
				if i, err := strconv.Atoi(fields[0]); err == nil {
					layerIndex = i
				}
			}

			if layerIndex >= 0 {
				if isRoutedExpertTensor(t.Name) {
					if slices.Contains(params.HostExpertLayers, layerIndex) {
						bts := input.bts
						if len(t.Shape) == 3 && t.Shape[2] > 1 {
							bts = hostExpertBts
						}
						requiredMemory.ExpertWeights[layerIndex] += createTensor(tensor{source: t}, bts, hostLayer)
					} else {
						requiredMemory.ExpertWeights[layerIndex] += createTensor(tensor{source: t}, layers[layerIndex].bts, layerIndex)
					}
				} else {
					createTensor(tensor{source: t}, layers[layerIndex].bts, layerIndex)
				}
			} else {
				// load all other tensors on the cpu
				createTensor(tensor{source: t}, input.bts, -1)
			}
		}
	}

	// map tensor names to tensors for easy lookup later
	tensors := make(map[string]*C.struct_ggml_tensor)
	for _, c := range ctxs {
		for t := C.ggml_get_first_tensor(c); t != nil; t = C.ggml_get_next_tensor(c, t) {
			tensors[C.GoString(C.ggml_get_name(t))] = t
		}
	}

	// map devices to backend buffer types so new tensors can be assigned to the correct device
	deviceBufferTypes := make(map[C.ggml_backend_dev_t]C.ggml_backend_buffer_type_t)

	// create backends and buffer types used for the compute graph scheduler
	var schedBackends []C.ggml_backend_t
	var schedBufts []C.ggml_backend_buffer_type_t
	var cpuBackend C.ggml_backend_t
	var cpuTP *C.struct_ggml_threadpool
	for _, d := range append(gpus, append(accels, cpus...)...) {
		b := backends[d]
		bt := C.ggml_backend_get_default_buffer_type(b)

		// Always include CPU as a fallback but otherwise, just use the devices where we assigned layers
		if !slices.Contains(cpuDeviceBufferType.bts, bt) {
			if c, ok := ctxs[bt]; !ok || C.ggml_get_first_tensor(c) == nil {
				continue
			}
		}

		deviceBufferTypes[d] = bt

		schedBt := selectSchedBuft(b, bt, hostBuft, params.AllocMemory)
		schedBackends = append(schedBackends, b)
		schedBufts = append(schedBufts, schedBt)

		if C.ggml_backend_is_cpu(b) {
			// set number of threads for cpu backend
			nThreads := Threads(params.NumThreads)
			C.ggml_backend_cpu_set_n_threads(b, C.int(nThreads))
			if params.AllocMemory && cpuTP == nil {
				cpuBackend, cpuTP = acquireCPUThreadpool(b, nThreads)
			}
		}
	}

	maxGraphNodes := max(1024, len(items)*32)

	sched := C.ggml_backend_sched_new_ext(
		(*C.ggml_backend_t)(unsafe.Pointer(&schedBackends[0])),
		(*C.ggml_backend_buffer_type_t)(unsafe.Pointer(&schedBufts[0])),
		C.int(len(schedBackends)),
		C.size_t(maxGraphNodes),
		C._Bool(false),
		C._Bool(true),
		C._Bool(params.AllocMemory),
	)
	if allCUDA && (hasKepler || len(gpus) > 1) {
		// multi-GPU CUDA rigs (including K80 dies and mixed rigs) prefill consecutive batches at once (#617, #752)
		C.ggml_backend_sched_set_overlap(sched, true)
	}

	// allocate buffers for each context
	pinnedHostExperts := false
	bbs := make(map[*C.struct_ggml_context]C.ggml_backend_buffer_t, len(ctxs))
	for bt, c := range ctxs {
		if C.ggml_get_first_tensor(c) == nil {
			continue
		}

		b := C.ggml_backend_alloc_ctx_tensors_from_buft(c, bt)
		if b == nil && bt == hostBuft && len(cpuDeviceBufferType.bts) > 0 {
			slog.Warn("moe cache: pinned host allocation failed, falling back to pageable CPU RAM")
			b = C.ggml_backend_alloc_ctx_tensors_from_buft(c, cpuDeviceBufferType.bts[0])
		} else if b != nil && bt == hostBuft {
			pinnedHostExperts = true
		}
		if b == nil {
			for _, b := range bbs {
				C.ggml_backend_buffer_free(b)
			}

			for _, ctx := range ctxs {
				C.ggml_free(ctx)
			}
			C.ggml_backend_sched_free(sched)
			releaseCPUThreadpool(cpuBackend, cpuTP)

			panic(ml.ErrNoMem{BackendMemory: requiredMemory})
		}

		C.ggml_backend_buffer_set_usage(b, C.GGML_BACKEND_BUFFER_USAGE_WEIGHTS)
		bbs[c] = b
	}

	for bs := range maps.Values(bbs) {
		logutil.Trace("model weights", "buffer", C.GoString(C.ggml_backend_buffer_name(bs)),
			"size", format.HumanBytes2(uint64(C.ggml_backend_buffer_get_size(bs))))
	}

	hadamard, err := initHadamard(meta, tensors, bbs, params.AllocMemory)
	if err != nil {
		for ctx, b := range bbs {
			C.ggml_backend_buffer_free(b)
			C.ggml_free(ctx)
		}
		C.ggml_backend_sched_free(sched)
		releaseCPUThreadpool(cpuBackend, cpuTP)
		return nil, err
	}

	layerDevicesSlice := make([]layerDevice, len(layers))
	for i, layer := range layers {
		layerDevicesSlice[i] = layerDevice{
			d:  layer.d,
			bt: deviceBufferTypes[layer.d],
		}
	}

	moeCache, err := initMoECache(params, tensors, layerDevicesSlice, gpus, &requiredMemory, backends, pinnedHostExperts, cpuBackend)
	if err != nil {
		for ctx, b := range bbs {
			C.ggml_backend_buffer_free(b)
			C.ggml_free(ctx)
		}
		C.ggml_backend_sched_free(sched)
		releaseCPUThreadpool(cpuBackend, cpuTP)
		var noMem ml.ErrNoMem
		if errors.As(err, &noMem) {
			panic(noMem)
		}
		return nil, err
	}

	return &Backend{
		modelPath:         modelPath,
		tensorItems:       items,
		tensorSources:     sources,
		allocMemory:       params.AllocMemory,
		flashAttention:    params.FlashAttention,
		attnScoreBytes:    int64(envconfig.AttnChunkMiB()) << 20,
		groupHeads:        allCUDA,
		gatedDeltaStep:    allCUDA,
		meta:              meta,
		tensorLoadTargets: targets,
		tensors:           tensors,
		sched:             sched,
		schedBackends:     schedBackends,
		schedBufts:        schedBufts,
		cpuBackend:        cpuBackend,
		cpuThreadpool:     cpuTP,
		gpuDevices:        gpus,
		input:             deviceBufferTypes[input.d],
		hostBuft:          hostBuft,
		output:            output.d,
		layers: func() map[int]layerDevice {
			m := make(map[int]layerDevice, len(layerDevicesSlice))
			for i, ld := range layerDevicesSlice {
				m[i] = ld
			}
			return m
		}(),
		hostExpertLayers: slices.Clone(params.HostExpertLayers),
		requiredMemory:   &requiredMemory,
		btDeviceMemory:   btDeviceMemory,
		hadamard:         hadamard,
		moeCache:         moeCache,
		maxGraphNodes:    maxGraphNodes,
		weightBuffers:    bbs,
	}, nil
}

func init() {
	ml.RegisterBackend("ggml", New)
}

func (b *Backend) Close() {
	if b == nil {
		return
	}

	if b.moeCache != nil {
		C.ggml_backend_sched_set_eval_callback(b.sched, nil, nil)
		b.moeCache.close()
		b.moeCache = nil
	}

	for ctx, b := range b.weightBuffers {
		C.ggml_backend_buffer_free(b)
		C.ggml_free(ctx)
	}

	C.ggml_backend_sched_free(b.sched)
	releaseCPUThreadpool(b.cpuBackend, b.cpuThreadpool)
	b.cpuThreadpool = nil
	b.cpuBackend = nil
}

func (b *Backend) Load(ctx context.Context, progress func(float32)) error {
	if !b.allocMemory {
		return errors.New("cannot load model without memory allocation")
	}

	// Mimic llama runner logs summarizing layers and memory
	gpuLayers := 0
	for layer := range maps.Values(b.layers) {
		switch C.ggml_backend_dev_type(layer.d) {
		case C.GGML_BACKEND_DEVICE_TYPE_GPU,
			C.GGML_BACKEND_DEVICE_TYPE_IGPU:
			gpuLayers++
		}
	}
	slog.Info(fmt.Sprintf("offloading %d repeating layers to GPU", gpuLayers))

	switch C.ggml_backend_dev_type(b.output) {
	case C.GGML_BACKEND_DEVICE_TYPE_CPU:
		slog.Info("offloading output layer to CPU")
	case C.GGML_BACKEND_DEVICE_TYPE_GPU,
		C.GGML_BACKEND_DEVICE_TYPE_IGPU:
		slog.Info("offloading output layer to GPU")
		gpuLayers++
	case C.GGML_BACKEND_DEVICE_TYPE_ACCEL:
		slog.Info("offloading output layer to ACCEL")
	}
	slog.Info(fmt.Sprintf("offloaded %d/%d layers to GPU", gpuLayers, len(b.layers)+1))
	if len(b.hostExpertLayers) > 0 {
		slog.Info("offloaded MoE routed experts to host RAM", "layers", len(b.hostExpertLayers), "host_expert_layers", b.hostExpertLayers)
	}

	var doneBytes atomic.Uint64
	var totalBytes uint64
	for _, t := range b.tensorItems {
		totalBytes += t.Size()
	}

	g, ctx := errgroup.WithContext(ctx)
	g.SetLimit(runtime.GOMAXPROCS(0))
	for _, t := range b.tensorItems {
		t := t
		src, ok := b.tensorSources[t.Name]
		if !ok {
			src = tensorSource{path: b.modelPath, dataOffset: b.meta.Tensors().Offset}
		}
		g.Go(func() error {
			tts := make([]*C.struct_ggml_tensor, max(1, len(b.tensorLoadTargets[t.Name])))
			for i := range tts {
				target := b.tensorLoadTargets[t.Name][i]
				if target == "" {
					target = t.Name
				}

				tt, ok := b.tensors[target]
				if !ok {
					return fmt.Errorf("unassigned tensor: %s", t.Name)
				}

				tts[i] = tt
			}

			// Create a new FD for each goroutine so that each FD is read sequentially, rather than
			// seeking around within an FD shared between all goroutines.
			file, err := os.Open(src.path)
			if err != nil {
				slog.Warn("file open error", "file", src.path, "error", err)
				return err
			}
			defer file.Close()
			sr := io.NewSectionReader(file, int64(src.dataOffset+t.Offset), int64(t.Size()))

			if t.Kind == 4 && tts[0]._type == 39 {
				// source is mxfp4, target is ggml mxfp4

				const BS = 17                             // MXFP4 block size
				bts := make([]byte, 8*BS*format.KibiByte) // ~128k block aligned
				var s uint64
				var tmp [16]byte
				for s < t.Size() {
					// Stop if either the parent context has been canceled or if any of the other tensors returned an error
					if err := ctx.Err(); err != nil {
						return err
					}
					n, err := io.ReadFull(sr, bts[:min(len(bts), int(t.Size()-s))])
					if err != nil {
						slog.Warn("file read error", "file", src.path, "error", err)
						return err
					}
					for j := range n / BS {
						for i := 1; i < 9; i++ {
							// transform a1b2c3 ... x7y8z9 -> 71xa82yb93zc
							a, b := bts[j*BS+i], bts[j*BS+i+8]
							tmp[2*(i-1)] = (a & 0x0F) | (b << 4)
							tmp[2*(i-1)+1] = (a >> 4) | (b & 0xF0)
						}
						copy(bts[j*BS+1:j*BS+17], tmp[:])
					}

					for _, tt := range tts {
						C.ggml_backend_tensor_set(tt, unsafe.Pointer(&bts[0]), C.size_t(s), C.size_t(n))
					}

					s += uint64(n)

					if progress != nil {
						done := doneBytes.Add(uint64(n))
						progress(float32(done) / float32(totalBytes))
					}
				}
				return nil
			} else if strings.HasSuffix(t.Name, "_exps.bias") && t.Kind == 30 && tts[0]._type == 0 {
				// source is bf16, target is ggml fp32

				// data is bf16 but we need to convert to fp32
				bts := make([]byte, 128*format.KibiByte)
				var e uint64
				for e < t.Elements() {
					// Stop if either the parent context has been canceled or if any of the other tensors returned an error
					if err := ctx.Err(); err != nil {
						return err
					}
					n, err := io.ReadFull(sr, bts[:min(len(bts), int(t.Elements()-e)*2)])
					if err != nil {
						slog.Warn("file read error", "file", src.path, "error", err)
						return err
					}
					fp32 := ConvertToF32(bts, uint32(fsggml.TensorTypeBF16), uint64(n/2))

					for _, tt := range tts {
						C.ggml_backend_tensor_set(tt, unsafe.Pointer(&fp32[0]), C.size_t(e*4), C.size_t(n*2))
					}
					e += uint64(n / 2)
					if progress != nil {
						done := doneBytes.Add(uint64(n))
						progress(float32(done) / float32(totalBytes))
					}
				}
				return nil
			}

			bts := make([]byte, 128*format.KibiByte)

			var s uint64
			for s < t.Size() {
				// Stop if either the parent context has been canceled or if any of the other tensors returned an error
				if err := ctx.Err(); err != nil {
					return err
				}

				n, err := io.ReadFull(sr, bts[:min(len(bts), int(t.Size()-s))])
				if err != nil {
					slog.Warn("file read error", "file", src.path, "error", err)
					return err
				}

				for _, tt := range tts {
					C.ggml_backend_tensor_set(tt, unsafe.Pointer(&bts[0]), C.size_t(s), C.size_t(n))
				}

				s += uint64(n)

				if progress != nil {
					done := doneBytes.Add(uint64(n))
					progress(float32(done) / float32(totalBytes))
				}
			}

			return nil
		})
	}

	// Cleanup any backend state from devices that we didn't end up using
nextDevice:
	for _, d := range append(gpus, append(accels, cpus...)...) {
		for _, backend := range b.schedBackends {
			if d == C.ggml_backend_get_device(backend) {
				continue nextDevice
			}
		}

		C.ggml_backend_dev_reset(d)
	}

	if err := g.Wait(); err != nil {
		return err
	}

	return nil
}

func (b *Backend) BackendMemory() ml.BackendMemory {
	// Enrich per-GPU allocation labels (#98) at report time — by now the CUDA
	// context and cuBLAS workspace exist, and get_props reads cached values
	// (no new CUDA context is created).
	for i := range b.requiredMemory.GPUs {
		if i < len(b.gpuDevices) {
			var props C.struct_ggml_backend_dev_props
			C.ggml_backend_dev_get_props(b.gpuDevices[i], &props)
			b.requiredMemory.GPUs[i].Context = uint64(props.context_memory)
			b.requiredMemory.GPUs[i].Cublas = uint64(props.cublas_memory)
		}
	}
	return *b.requiredMemory
}

func (b *Backend) Config() fs.Config {
	return b.meta.KV()
}

func (b *Backend) Get(name string) ml.Tensor {
	if t, ok := b.tensors[name]; ok {
		return &Tensor{b: b, t: t}
	}

	return nil
}

func (b *Backend) NewContext() ml.Context {
	return b.NewContextSize(b.maxGraphNodes)
}

func (b *Backend) NewContextSize(n int) ml.Context {
	if n > b.maxGraphNodes {
		panic(fmt.Errorf("requested number of graph nodes (%v) for new context exceeds maximum (%v)", n, b.maxGraphNodes))
	}

	var allocatedBuffers []C.ggml_backend_buffer_t
	var postComputeCopies []postComputeCopy
	var hadamardCache map[hadamardCacheKey]*C.struct_ggml_tensor
	if b.hadamard != nil {
		hadamardCache = make(map[hadamardCacheKey]*C.struct_ggml_tensor)
	}
	var moeCacheSlots map[*C.struct_ggml_tensor]*C.struct_ggml_tensor
	var moeCacheActive []moeCacheActiveBinding
	var moeCachePrefill bool
	if b.moeCache != nil {
		moeCacheSlots = make(map[*C.struct_ggml_tensor]*C.struct_ggml_tensor)
	}

	return &Context{
		b:             b,
		maxGraphNodes: n,
		ctx: C.ggml_init(C.struct_ggml_init_params{
			mem_size: C.size_t(n)*C.ggml_tensor_overhead() + C.ggml_graph_overhead_custom(C.size_t(n), false),
			no_alloc: true,
		}),
		allocatedBuffers:  &allocatedBuffers,
		postComputeCopies: &postComputeCopies,
		hadamardCache:     &hadamardCache,
		moeCacheSlots:     &moeCacheSlots,
		moeCacheActive:    &moeCacheActive,
		moeCachePrefill:   &moeCachePrefill,
		layer:             -1,
	}
}

// Synchronize waits for all pending async backend work (including post-compute D2H copies).
func (b *Backend) Synchronize() {
	b.schedMu.Lock()
	defer b.schedMu.Unlock()
	C.ggml_backend_sched_synchronize(b.sched)
}

func (b *Backend) CacheConfig() ml.CacheConfig {
	if b.flashAttention {
		return ml.CacheConfig{CachePadding: 256, MaskDType: ml.DTypeF16, MaskBatchPadding: C.GGML_KQ_MASK_PAD}
	} else {
		return ml.CacheConfig{CachePadding: 32, PermutedV: true}
	}
}

func (b *Backend) BackendDevices() []ml.DeviceInfo {
	deviceInfos := []ml.DeviceInfo{}
	for _, dev := range gpus {
		// If we have a model loaded, and it's only loaded on a subset of the devices
		// skip idle/unused devices to avoid initializing them and causing VRAM allocations
		if b.allocMemory {
			idleDev := true
			for _, backend := range b.schedBackends {
				if dev == C.ggml_backend_get_device(backend) {
					idleDev = false
					break
				}
			}
			if idleDev {
				slog.Debug("skipping unused backend device", "description", C.GoString(C.ggml_backend_dev_description(dev)))
				continue
			}
		}

		info := ml.DeviceInfo{}
		props := C.struct_ggml_backend_dev_props{}
		C.ggml_backend_dev_get_props(dev, &props)
		info.Name = C.GoString(props.name)
		info.Description = C.GoString(props.description)
		info.ID = C.GoString(props.id)
		info.Library = C.GoString(props.library)
		info.ComputeMajor = (int)(props.compute_major)
		info.ComputeMinor = (int)(props.compute_minor)
		info.DriverMajor = (int)(props.driver_major)
		info.DriverMinor = (int)(props.driver_minor)
		info.Integrated = props.integrated != 0
		if props.library != nil {
			info.Library = C.GoString(props.library)
		}
		if props.device_id != nil {
			info.PCIID = C.GoString(props.device_id)
		}
		info.LibraryPath = ggml.LibPaths()
		if props.numeric_id != nil {
			info.FilteredID = C.GoString(props.numeric_id)
		}

		C.ggml_backend_dev_memory(dev, &props.memory_free, &props.memory_total)
		info.TotalMemory = (uint64)(props.memory_total)
		info.FreeMemory = (uint64)(props.memory_free)

		deviceInfos = append(deviceInfos, info)
	}
	return deviceInfos
}

type postComputeCopy struct {
	src  *Tensor
	slot int
	dst  *Tensor
}

type Context struct {
	b *Backend

	ctx   *C.struct_ggml_context
	graph *C.struct_ggml_cgraph

	// batchSize is a hint to optimize processing
	batchSize int

	// buft is the buffer type used for new tensors
	buft C.ggml_backend_buffer_type_t

	// allocatedBuffers are buffers for tensors that we have allocated in this context
	// so that we can free them when we close the context
	allocatedBuffers *[]C.ggml_backend_buffer_t

	// postComputeCopies are async row copies issued on each source GPU stream
	// right after ggml_backend_sched_graph_compute_async (#684).
	postComputeCopies *[]postComputeCopy

	// hadamardCache deduplicates prism.hadamard input transforms across sibling projections.
	hadamardCache *map[hadamardCacheKey]*C.struct_ggml_tensor

	// moeCacheSlots deduplicates decode slot_map get_rows lookups per ids tensor (#780).
	// moeCacheActive stores per-context (slotIdx, ids) bindings until ComputeWithNotify acquires schedMu,
	// so pipelined forwardBatch(N+1) never races with computeBatch(N).
	// moeCachePrefill marks whether this graph routed prefill MulmatID through #802's slab staging ring.
	moeCacheSlots   *map[*C.struct_ggml_tensor]*C.struct_ggml_tensor
	moeCacheActive  *[]moeCacheActiveBinding
	moeCachePrefill *bool

	// maxGraphNodes is the maximum allowed number of graph nodes in this context
	maxGraphNodes int

	// layer is the graph layer that this context is allocating for - assumed to be cache
	layer int
}

func (c *Context) Input() ml.Context {
	if c.b.input != nil {
		return &Context{
			b:                 c.b,
			ctx:               c.ctx,
			buft:              c.b.input,
			allocatedBuffers:  c.allocatedBuffers,
			postComputeCopies: c.postComputeCopies,
			hadamardCache:     c.hadamardCache,
			moeCacheSlots:     c.moeCacheSlots,
			moeCacheActive:    c.moeCacheActive,
			moeCachePrefill:   c.moeCachePrefill,
			maxGraphNodes:     c.maxGraphNodes,
			layer:             -1,
		}
	}

	return c
}

// Host returns a context backed by pinned host memory when the GPU backend provides
// one (e.g. CUDA_Host), falling back to Input() otherwise (#684).
func (c *Context) Host() ml.Context {
	if c.b.hostBuft != nil {
		return &Context{
			b:                 c.b,
			ctx:               c.ctx,
			buft:              c.b.hostBuft,
			allocatedBuffers:  c.allocatedBuffers,
			postComputeCopies: c.postComputeCopies,
			hadamardCache:     c.hadamardCache,
			moeCacheSlots:     c.moeCacheSlots,
			moeCacheActive:    c.moeCacheActive,
			moeCachePrefill:   c.moeCachePrefill,
			maxGraphNodes:     c.maxGraphNodes,
			layer:             -1,
		}
	}

	return c.Input()
}

func (c *Context) Layer(i int) ml.Context {
	if layer, ok := c.b.layers[i]; ok {
		return &Context{
			b:                 c.b,
			ctx:               c.ctx,
			buft:              layer.bt,
			allocatedBuffers:  c.allocatedBuffers,
			postComputeCopies: c.postComputeCopies,
			hadamardCache:     c.hadamardCache,
			moeCacheSlots:     c.moeCacheSlots,
			moeCacheActive:    c.moeCacheActive,
			moeCachePrefill:   c.moeCachePrefill,
			maxGraphNodes:     c.maxGraphNodes,
			layer:             i,
		}
	}

	return c
}

// CopyRowAsync queues an async copy of row slot of src into host tensor dst on
// src's own backend stream right after graph_compute_async, keeping the graph
// unbroken and preserving multi-die prefill overlap (#684).
func (c *Context) CopyRowAsync(src ml.Tensor, slot int, dst ml.Tensor) {
	if c.postComputeCopies == nil {
		return
	}
	s, sok := src.(*Tensor)
	d, dok := dst.(*Tensor)
	if !sok || !dok || s == nil || d == nil {
		return
	}
	*c.postComputeCopies = append(*c.postComputeCopies, postComputeCopy{
		src:  s,
		slot: slot,
		dst:  d,
	})
}

func (c *Context) Forward(tensors ...ml.Tensor) ml.Context {
	if c.graph == nil {
		c.graph = C.ggml_new_graph_custom(c.ctx, C.size_t(c.maxGraphNodes), false)
	}

	for _, tensor := range tensors {
		C.ggml_build_forward_expand(c.graph, tensor.(*Tensor).t)
	}

	return c
}

func (c *Context) SetBatchSize(batchSize int) {
	c.batchSize = batchSize
}

func (c *Context) Compute(tensors ...ml.Tensor) {
	c.ComputeWithNotify(nil, tensors...)
}

func (c *Context) ComputeWithNotify(cb func(), tensors ...ml.Tensor) {
	c.b.schedMu.Lock()
	defer c.b.schedMu.Unlock()
	if cb != nil {
		go cb()
	}

	if c.batchSize > 0 {
		C.ggml_backend_sched_set_batch_size(c.b.sched, C.int(c.batchSize))
	}

	prefillUsed := c.b.moeCache != nil && c.moeCachePrefill != nil && *c.moeCachePrefill
	decodeMoEUsed := c.b.moeCache != nil && !prefillUsed && c.moeCacheActive != nil && len(*c.moeCacheActive) > 0
	if c.b.moeCache != nil {
		C.moe_cache_reset_active(c.b.moeCache.c)
		if prefillUsed {
			C.ggml_backend_sched_set_eval_callback(c.b.sched, nil, nil)
			C.moe_cache_arm_prefill(c.b.moeCache.c, true)
		} else if decodeMoEUsed {
			for _, ab := range *c.moeCacheActive {
				C.moe_cache_set_active_ids(c.b.moeCache.c, C.int(ab.slotIdx), ab.ids)
			}
			C.moe_cache_begin_decode(c.b.moeCache.c)
			C.ggml_backend_sched_set_eval_callback(c.b.sched, C.moe_cache_eval_cb_ptr(), unsafe.Pointer(c.b.moeCache.c))
		} else {
			C.ggml_backend_sched_set_eval_callback(c.b.sched, nil, nil)
		}
	}

	if status := C.ggml_backend_sched_graph_compute_async(c.b.sched, c.graph); status != C.GGML_STATUS_SUCCESS {
		if prefillUsed {
			C.moe_cache_arm_prefill(c.b.moeCache.c, false)
			*c.moeCachePrefill = false
		} else if decodeMoEUsed {
			C.moe_cache_end_decode(c.b.moeCache.c)
		}
		panic(fmt.Errorf("error computing ggml graph: %v", status))
	}
	if c.b.moeCache != nil {
		if prefillUsed {
			C.moe_cache_arm_prefill(c.b.moeCache.c, false)
			// Prefill staging overwrote the shared slab buffer; invalidate decode LRU so the
			// next decode step reloads experts cleanly (#802).
			C.moe_cache_invalidate_all(c.b.moeCache.c)
			*c.moeCachePrefill = false
		} else if decodeMoEUsed {
			C.moe_cache_end_decode(c.b.moeCache.c)
		}
		C.moe_cache_reset_active(c.b.moeCache.c)
		if decodeMoEUsed {
			c.b.moeCache.maybeLogStats()
		}
	}
	C.ggml_backend_sched_reset(c.b.sched)

	if c.postComputeCopies != nil {
		for _, cp := range *c.postComputeCopies {
			if cp.src == nil || cp.dst == nil || cp.src.t == nil || cp.dst.t == nil {
				continue
			}
			if cp.src.t.buffer == nil || cp.dst.t.data == nil {
				continue
			}
			nbytes := C.ggml_nbytes(cp.dst.t)
			if nbytes == 0 {
				continue
			}
			offset := C.size_t(cp.slot * cp.src.Stride(1))
			srcBuft := C.ggml_backend_buffer_get_type(cp.src.t.buffer)
			var srcBackend C.ggml_backend_t
			for i, bt := range c.b.schedBufts {
				if bt == srcBuft {
					srcBackend = c.b.schedBackends[i]
					break
				}
			}
			if srcBackend != nil && cp.dst.t.buffer != nil && C.ggml_backend_buffer_is_host(cp.dst.t.buffer) {
				C.ggml_backend_tensor_get_async(srcBackend, cp.src.t, cp.dst.t.data, offset, nbytes)
			} else {
				C.ggml_backend_tensor_get(cp.src.t, cp.dst.t.data, offset, nbytes)
			}
		}
		*c.postComputeCopies = (*c.postComputeCopies)[:0]
	}

	needSync := true
	sync := func() {
		if needSync {
			C.ggml_backend_sched_synchronize(c.b.sched)
			needSync = false
		}
	}

	for _, t := range tensors {
		if C.ggml_nbytes(t.(*Tensor).t) > 0 {
			t.(*Tensor).sync = sync
		}
	}
}

func (c *Context) Reserve() {
	if c.b.moeCache != nil {
		C.ggml_backend_sched_set_eval_callback(c.b.sched, nil, nil)
		C.moe_cache_reset_active(c.b.moeCache.c)
	}
	if c.batchSize > 0 {
		C.ggml_backend_sched_set_batch_size(c.b.sched, C.int(c.batchSize))
	}

	reserved := C.ggml_backend_sched_reserve(c.b.sched, c.graph)

	slog.Debug("compute graph", "nodes", C.ggml_graph_n_nodes(c.graph), "splits", C.ggml_backend_sched_get_n_splits(c.b.sched))

	// Reserve may get called multiple times for different graphs - we just want the last run, which will contain the max allocations
	for _, bt := range c.b.schedBufts {
		c.b.btDeviceMemory[bt].Graph = 0
	}

	for i := range c.b.schedBackends {
		bufferSize := C.ggml_backend_sched_get_attempted_buffer_size(c.b.sched, c.b.schedBackends[i])
		c.b.btDeviceMemory[c.b.schedBufts[i]].Graph += uint64(bufferSize)

		logutil.Trace("compute graph", "backend", C.GoString(C.ggml_backend_name(c.b.schedBackends[i])),
			"buffer_type", C.GoString(C.ggml_backend_buft_name(c.b.schedBufts[i])), "size", format.HumanBytes2(uint64(bufferSize)))
	}

	if !reserved {
		panic(ml.ErrNoMem{BackendMemory: *c.b.requiredMemory})
	}
}

func (c *Context) MaxGraphNodes() int {
	return c.maxGraphNodes
}

func shapeToGGML(shape []int) *C.int64_t {
	sh := make([]C.int64_t, len(shape))
	for i, s := range shape {
		sh[i] = C.int64_t(s)
	}

	return &sh[0]
}

func pad(length, pad C.size_t) C.size_t {
	return ((length + pad - 1) / pad) * pad
}

// blockIndex returns N for a decoder-block tensor named "blk.N.…". A projector's
// "v.blk.N.…" is not one: its blocks count from zero separately.
func blockIndex(name string) (int, bool) {
	rest, ok := strings.CutPrefix(name, "blk.")
	if !ok {
		return 0, false
	}
	n, _, ok := strings.Cut(rest, ".")
	if !ok {
		return 0, false
	}
	i, err := strconv.Atoi(n)
	return i, err == nil
}

func (c *Context) newTensor(dtype ml.DType, shape []int) *Tensor {
	if c.buft == nil {
		panic("set Input or Layer before creating tensors")
	}

	cdtype := ggmlDType(dtype)

	if len(shape) < 1 || shape[0] == 0 {
		var shape C.int64_t = 0
		return &Tensor{b: c.b, t: C.ggml_new_tensor(c.ctx, cdtype, 1, &shape)}
	} else if len(shape) > 4 {
		panic("unsupported number of dimensions")
	}

	for _, dim := range shape {
		if dim < 1 {
			panic("invalid shape")
		}
	}

	t := C.ggml_new_tensor(c.ctx, cdtype, C.int(len(shape)), shapeToGGML(shape))
	size := pad(C.ggml_backend_buft_get_alloc_size(c.buft, t), C.ggml_backend_buft_get_alignment(c.buft))

	b := C.ggml_backend_buft_alloc_buffer(c.buft, size)
	if c.layer >= 0 {
		c.b.btDeviceMemory[c.buft].Cache[c.layer] += uint64(size)
	}

	if b == nil {
		panic(ml.ErrNoMem{BackendMemory: *c.b.requiredMemory})
	}

	*c.allocatedBuffers = append(*c.allocatedBuffers, b)
	C.ggml_backend_tensor_alloc(b, t, C.ggml_backend_buffer_get_base(b))
	return &Tensor{b: c.b, t: t}
}

func (c *Context) Empty(dtype ml.DType, shape ...int) ml.Tensor {
	return c.newTensor(dtype, shape)
}

func (c *Context) Zeros(dtype ml.DType, shape ...int) ml.Tensor {
	t := c.newTensor(dtype, shape)
	if c.b.allocMemory {
		C.ggml_set_zero(t.t)
	}
	return t
}

func checkShape[S ~[]E, E any](s S, shape ...int) {
	n := len(s)

	if n == 0 {
		return
	}

	for _, v := range shape {
		n /= v
	}

	if n != 1 {
		panic(fmt.Errorf("invalid shape: %v", shape))
	}
}

func (c Context) FromBytes(dtype ml.DType, s []uint8, shape ...int) ml.Tensor {
	// Unchecked to handle quantized types
	t := c.newTensor(dtype, shape)
	if c.b.allocMemory {
		t.FromBytes(s)
	}

	return t
}

func (c *Context) FromFloats(s []float32, shape ...int) ml.Tensor {
	checkShape(s, shape...)

	t := c.newTensor(ml.DTypeF32, shape)

	if c.b.allocMemory {
		t.FromFloats(s)
	}

	return t
}

func (c *Context) FromInts(s []int32, shape ...int) ml.Tensor {
	checkShape(s, shape...)

	t := c.newTensor(ml.DTypeI32, shape)
	if c.b.allocMemory {
		t.FromInts(s)
	}

	return t
}

func (c Context) Arange(start, stop, step float32, dtype ml.DType) ml.Tensor {
	switch dtype {
	case ml.DTypeF32:
		// ggml_arange creates a float32 tensor
		return &Tensor{
			b: c.b,
			t: C.ggml_arange(c.ctx, C.float(start), C.float(stop), C.float(step)),
		}
	case ml.DTypeI32:
		// ggml_cast does not support float32 to int32 conversion
		arange := make([]int32, 0, int((stop-start)/step))
		for i := start; i < stop; i += step {
			arange = append(arange, int32(i))
		}

		return c.Input().FromInts(arange, len(arange))
	default:
		panic("unsupported dtype for arange")
	}
}

func (c *Context) Close() {
	if c != nil {
		for _, b := range *c.allocatedBuffers {
			C.ggml_backend_buffer_free(b)
		}
		*c.allocatedBuffers = nil

		C.ggml_free(c.ctx)
	}
}

type Tensor struct {
	b    *Backend
	t    *C.struct_ggml_tensor
	sync func()
}

func (t *Tensor) LogValue() slog.Value {
	return slog.GroupValue(
		slog.String("name", C.GoString(C.ggml_get_name(t.t))),
		slog.String("type", C.GoString(C.ggml_type_name(t.t._type))),
		slog.Any("shape", t.Shape()),
	)
}

func (t *Tensor) Dim(n int) int {
	return int(t.t.ne[n])
}

func (t *Tensor) Stride(n int) int {
	return int(t.t.nb[n])
}

func (t *Tensor) Shape() []int {
	shape := make([]int, C.ggml_n_dims(t.t))
	for i := range shape {
		shape[i] = t.Dim(i)
	}

	return shape
}

func (t *Tensor) Bytes() (data []byte) {
	if t.sync != nil {
		data = make([]byte, C.ggml_nbytes(t.t))

		t.sync()
		C.ggml_backend_tensor_get(t.t, unsafe.Pointer(&data[0]), 0, C.ggml_nbytes(t.t))
	}

	return
}

func (t *Tensor) Floats() (data []float32) {
	if t.sync != nil {
		data = make([]float32, C.ggml_nelements(t.t))

		t.sync()
		C.ggml_backend_tensor_get(t.t, unsafe.Pointer(&data[0]), 0, C.ggml_nbytes(t.t))
	}

	return
}

func tensorSet[S ~[]E, E byte | float32 | int32](t *Tensor, s S) {
	if len(s) == 0 {
		return
	}
	if int(C.ggml_nbytes(t.t)) != len(s)*binary.Size(s[0]) {
		panic("data size does not match tensor size")
	}
	C.ggml_backend_tensor_set(t.t, unsafe.Pointer(&s[0]), 0, C.ggml_nbytes(t.t))
}

func (t *Tensor) FromBytes(s []byte) {
	tensorSet(t, s)
}

func (t *Tensor) FromFloats(s []float32) {
	tensorSet(t, s)
}

func (t *Tensor) FromInts(s []int32) {
	tensorSet(t, s)
}

func (t *Tensor) DType() ml.DType {
	switch t.t._type {
	case C.GGML_TYPE_F32:
		return ml.DTypeF32
	case C.GGML_TYPE_F16:
		return ml.DTypeF16
	case C.GGML_TYPE_Q8_0:
		return ml.DTypeQ80
	case C.GGML_TYPE_Q4_0:
		return ml.DTypeQ40
	case C.GGML_TYPE_I32:
		return ml.DTypeI32
	case C.GGML_TYPE_MXFP4:
		return ml.DTypeMXFP4
	default:
		return ml.DTypeOther
	}
}

func ggmlDType(dtype ml.DType) uint32 {
	switch dtype {
	case ml.DTypeF32:
		return C.GGML_TYPE_F32
	case ml.DTypeF16:
		return C.GGML_TYPE_F16
	case ml.DTypeQ80:
		return C.GGML_TYPE_Q8_0
	case ml.DTypeQ40:
		return C.GGML_TYPE_Q4_0
	case ml.DTypeI32:
		return C.GGML_TYPE_I32
	case ml.DTypeMXFP4:
		return C.GGML_TYPE_MXFP4
	default:
		panic("unsupported dtype")
	}
}

func (t *Tensor) Cast(ctx ml.Context, dtype ml.DType) ml.Tensor {
	return &Tensor{
		b: t.b,
		t: C.ggml_cast(ctx.(*Context).ctx, t.t, ggmlDType(dtype)),
	}
}

func (t *Tensor) Neg(ctx ml.Context) ml.Tensor {
	return &Tensor{
		b: t.b,
		t: C.ggml_neg(ctx.(*Context).ctx, t.t),
	}
}

func (t *Tensor) Add(ctx ml.Context, t2 ml.Tensor) ml.Tensor {
	return &Tensor{
		b: t.b,
		t: C.ggml_add(ctx.(*Context).ctx, t.t, t2.(*Tensor).t),
	}
}

func (t *Tensor) Sub(ctx ml.Context, t2 ml.Tensor) ml.Tensor {
	return &Tensor{
		b: t.b,
		t: C.ggml_sub(ctx.(*Context).ctx, t.t, t2.(*Tensor).t),
	}
}

func (t *Tensor) Repeat(ctx ml.Context, dim, n int) ml.Tensor {
	if dim < 0 || dim >= C.GGML_MAX_DIMS {
		panic("invalid dimension")
	}

	shape := make([]C.int64_t, C.GGML_MAX_DIMS)
	for i := range C.GGML_MAX_DIMS {
		if i == dim {
			shape[i] = C.int64_t(t.Dim(i) * n)
		} else {
			shape[i] = C.int64_t(t.Dim(i))
		}
	}

	tmpl := C.ggml_new_tensor(ctx.(*Context).ctx, t.t._type, C.int(len(shape)), unsafe.SliceData(shape))
	return &Tensor{
		b: t.b,
		t: C.ggml_repeat(ctx.(*Context).ctx, t.t, tmpl),
	}
}

func (t *Tensor) Stack(ctx ml.Context, dim int, s ...ml.Tensor) ml.Tensor {
	if len(s) > 0 {
		return t.Concat(ctx, s[0].Stack(ctx, dim, s[1:]...), dim)
	}

	return t
}

func (t *Tensor) Concat(ctx ml.Context, t2 ml.Tensor, dim int) ml.Tensor {
	return &Tensor{
		b: t.b,
		t: C.ggml_concat(ctx.(*Context).ctx, t.t, t2.(*Tensor).t, C.int(dim)),
	}
}

func (t *Tensor) Contiguous(ctx ml.Context, shape ...int) ml.Tensor {
	if slices.Contains(shape, -1) {
		inferShape(t, shape)
	}

	switch len(shape) {
	case 0:
		return &Tensor{
			b: t.b,
			t: C.ggml_cont(ctx.(*Context).ctx, t.t),
		}
	case 1:
		return &Tensor{
			b: t.b,
			t: C.ggml_cont_1d(ctx.(*Context).ctx, t.t, C.int64_t(shape[0])),
		}
	case 2:
		return &Tensor{
			b: t.b,
			t: C.ggml_cont_2d(ctx.(*Context).ctx, t.t, C.int64_t(shape[0]), C.int64_t(shape[1])),
		}
	case 3:
		return &Tensor{
			b: t.b,
			t: C.ggml_cont_3d(ctx.(*Context).ctx, t.t, C.int64_t(shape[0]), C.int64_t(shape[1]), C.int64_t(shape[2])),
		}
	case 4:
		return &Tensor{
			b: t.b,
			t: C.ggml_cont_4d(ctx.(*Context).ctx, t.t, C.int64_t(shape[0]), C.int64_t(shape[1]), C.int64_t(shape[2]), C.int64_t(shape[3])),
		}
	default:
		panic("unsupported number of dimensions")
	}
}

func (t *Tensor) Mul(ctx ml.Context, t2 ml.Tensor) ml.Tensor {
	return &Tensor{
		b: t.b,
		t: C.ggml_mul(ctx.(*Context).ctx, t.t, t2.(*Tensor).t),
	}
}

func (t *Tensor) Div(ctx ml.Context, t2 ml.Tensor) ml.Tensor {
	return &Tensor{
		b: t.b,
		t: C.ggml_div(ctx.(*Context).ctx, t.t, t2.(*Tensor).t),
	}
}

// Mulmat performs matrix multiplication between two tensors.
// If t has shape [m, p, ...] and t2 has shape [m, n, ...],
// Mulmat returns a new Tensor with shape [p, n, ...].
//
// Note: this is similar to matmul(t2, t.tranpose(-1, -2)) in other libraries.
func (t *Tensor) Mulmat(ctx ml.Context, t2 ml.Tensor) ml.Tensor {
	c := ctx.(*Context)
	x := c.applyHadamardForward(t.t, t2.(*Tensor).t)
	return &Tensor{
		b: t.b,
		t: C.ggml_mul_mat(c.ctx, t.t, x),
	}
}

func (t *Tensor) MulmatFullPrec(ctx ml.Context, t2 ml.Tensor) ml.Tensor {
	c := ctx.(*Context)
	x := c.applyHadamardForward(t.t, t2.(*Tensor).t)
	mul := C.ggml_mul_mat(c.ctx, t.t, x)
	C.ggml_mul_mat_set_prec(mul, C.GGML_PREC_F32)

	return &Tensor{
		b: t.b,
		t: mul,
	}
}

func (t *Tensor) MulmatID(ctx ml.Context, t2, ids ml.Tensor) ml.Tensor {
	c := ctx.(*Context)
	x := c.applyHadamardForward(t.t, t2.(*Tensor).t)
	idsT := ids.(*Tensor).t
	if c.b.moeCache != nil && idsT != nil {
		if bind, ok := c.b.moeCache.byTensor[t.t]; ok {
			if idsT.ne[1] == 1 {
				slots, exists := (*c.moeCacheSlots)[idsT]
				if !exists {
					*c.moeCacheActive = append(*c.moeCacheActive, moeCacheActiveBinding{
						slotIdx: bind.slotIdx,
						ids:     idsT,
					})
					raw := C.ggml_get_rows(c.ctx, bind.gpuSlotMap, idsT)
					slots = C.ggml_reshape_2d(c.ctx, raw, idsT.ne[0], idsT.ne[1])
					(*c.moeCacheSlots)[idsT] = slots
				}
				return &Tensor{
					b: t.b,
					t: C.ggml_mul_mat_id(c.ctx, bind.bank, x, slots),
				}
			}
			if idsT.ne[1] > 1 && bind.prefillStage != nil {
				*c.moeCachePrefill = true
				return &Tensor{
					b: t.b,
					t: C.ggml_mul_mat_id(c.ctx, bind.prefillStage, x, idsT),
				}
			}
		}
	}
	return &Tensor{
		b: t.b,
		t: C.ggml_mul_mat_id(c.ctx, t.t, x, idsT),
	}
}

func (t *Tensor) AddID(ctx ml.Context, t2, ids ml.Tensor) ml.Tensor {
	return &Tensor{
		b: t.b,
		t: C.ggml_add_id(ctx.(*Context).ctx, t.t, t2.(*Tensor).t, ids.(*Tensor).t),
	}
}

func (t *Tensor) L2Norm(ctx ml.Context, eps float32) ml.Tensor {
	return &Tensor{
		b: t.b,
		t: C.ggml_l2_norm(ctx.(*Context).ctx, t.t, C.float(eps)),
	}
}

func (t *Tensor) LayerNorm(ctx ml.Context, w, b ml.Tensor, eps float32) ml.Tensor {
	tt := C.ggml_norm(ctx.(*Context).ctx, t.t, C.float(eps))
	if w != nil {
		tt = C.ggml_mul(ctx.(*Context).ctx, tt, w.(*Tensor).t)
		if b != nil {
			tt = C.ggml_add(ctx.(*Context).ctx, tt, b.(*Tensor).t)
		}
	}

	return &Tensor{b: t.b, t: tt}
}

func (t *Tensor) RMSNorm(ctx ml.Context, w ml.Tensor, eps float32) ml.Tensor {
	tt := C.ggml_rms_norm(ctx.(*Context).ctx, t.t, C.float(eps))
	if w != nil {
		tt = C.ggml_mul(ctx.(*Context).ctx, tt, w.(*Tensor).t)
	}

	return &Tensor{b: t.b, t: tt}
}

func (t *Tensor) Pad(ctx ml.Context, shape ...int) ml.Tensor {
	if len(shape) != 4 {
		panic("expected 4 dimensions")
	} else if shape[3] != 0 {
		panic("cuda does not support 4d tensors")
	}

	return &Tensor{
		b: t.b,
		t: C.ggml_pad(ctx.(*Context).ctx, t.t, C.int(shape[0]), C.int(shape[1]), C.int(shape[2]), C.int(shape[3])),
	}
}

// Permute permutes t according to order. Permute panics if the number of dimensions
// in order does not match the number of dimensions in t.
func (t *Tensor) Permute(ctx ml.Context, order ...int) ml.Tensor {
	if len(order) != len(t.Shape()) && len(order) != 4 {
		panic("invalid number of dimensions for permute")
	}

	// ggml_permute requires 4 dimensions so fill in the rest
	for i := len(order); i < 4; i++ {
		order = append(order, i)
	}

	return &Tensor{
		b: t.b,
		t: C.ggml_permute(ctx.(*Context).ctx, t.t, C.int(order[0]), C.int(order[1]), C.int(order[2]), C.int(order[3])),
	}
}

func (t *Tensor) Rows(ctx ml.Context, t2 ml.Tensor) ml.Tensor {
	c := ctx.(*Context)
	out := C.ggml_get_rows(c.ctx, t.t, t2.(*Tensor).t)
	out = c.applyHadamardInverse(t.t, out)
	return &Tensor{
		b: t.b,
		t: out,
	}
}

func (t *Tensor) SetRows(ctx ml.Context, src ml.Tensor, idxs ml.Tensor) ml.Tensor {
	return &Tensor{
		b: t.b,
		t: C.ggml_set_rows(ctx.(*Context).ctx, t.t, src.(*Tensor).t, idxs.(*Tensor).t),
	}
}

func (t *Tensor) Copy(ctx ml.Context, t2 ml.Tensor) ml.Tensor {
	return &Tensor{
		b: t.b,
		t: C.ggml_cpy(ctx.(*Context).ctx, t.t, t2.(*Tensor).t),
	}
}

// inferShape updates shape in place to automatically set a single -1 dimesion
// based on the input tensor and the other dimensions
func inferShape(t *Tensor, shape []int) {
	total := 1
	for _, dim := range t.Shape() {
		total *= dim
	}

	dim := -1
	for i := range shape {
		switch shape[i] {
		case -1:
			if dim != -1 {
				panic("only one dimension can be inferred")
			}
			dim = i
		case 0:
			panic("dimension cannot be zero")
		default:
			if total%shape[i] != 0 {
				panic("cannot infer dimension")
			}

			total /= shape[i]
		}
	}

	if dim != -1 {
		shape[dim] = total
	}
}

func (t *Tensor) Reshape(ctx ml.Context, shape ...int) ml.Tensor {
	if slices.Contains(shape, -1) {
		inferShape(t, shape)
	}

	switch len(shape) {
	case 1:
		return &Tensor{
			b: t.b,
			t: C.ggml_reshape_1d(ctx.(*Context).ctx, t.t, C.int64_t(shape[0])),
		}
	case 2:
		return &Tensor{
			b: t.b,
			t: C.ggml_reshape_2d(ctx.(*Context).ctx, t.t, C.int64_t(shape[0]), C.int64_t(shape[1])),
		}
	case 3:
		return &Tensor{
			b: t.b,
			t: C.ggml_reshape_3d(ctx.(*Context).ctx, t.t, C.int64_t(shape[0]), C.int64_t(shape[1]), C.int64_t(shape[2])),
		}
	case 4:
		return &Tensor{
			b: t.b,
			t: C.ggml_reshape_4d(ctx.(*Context).ctx, t.t, C.int64_t(shape[0]), C.int64_t(shape[1]), C.int64_t(shape[2]), C.int64_t(shape[3])),
		}
	default:
		panic("unsupported number of dimensions")
	}
}

func (t *Tensor) Scale(ctx ml.Context, s float64) ml.Tensor {
	return &Tensor{
		b: t.b,
		t: C.ggml_scale(ctx.(*Context).ctx, t.t, (C.float)(s)),
	}
}

func (t *Tensor) SumRows(ctx ml.Context) ml.Tensor {
	return &Tensor{
		b: t.b,
		t: C.ggml_sum_rows(ctx.(*Context).ctx, t.t),
	}
}

func (t *Tensor) Softmax(ctx ml.Context) ml.Tensor {
	return &Tensor{
		b: t.b,
		t: C.ggml_soft_max(ctx.(*Context).ctx, t.t),
	}
}

func (t *Tensor) Sin(ctx ml.Context) ml.Tensor {
	return &Tensor{
		b: t.b,
		t: C.ggml_sin(ctx.(*Context).ctx, t.t),
	}
}

func (t *Tensor) Cos(ctx ml.Context) ml.Tensor {
	return &Tensor{
		b: t.b,
		t: C.ggml_cos(ctx.(*Context).ctx, t.t),
	}
}

func (t *Tensor) Tanh(ctx ml.Context) ml.Tensor {
	return &Tensor{
		b: t.b,
		t: C.ggml_tanh_inplace(ctx.(*Context).ctx, t.t),
	}
}

func (t *Tensor) InterpolateBilinear(ctx ml.Context, ne0, ne1, ne2, ne3 int) ml.Tensor {
	return &Tensor{
		b: t.b,
		t: C.ggml_interpolate(ctx.(*Context).ctx, t.t, C.int64_t(ne0), C.int64_t(ne1), C.int64_t(ne2), C.int64_t(ne3), C.GGML_SCALE_MODE_BILINEAR),
	}
}

func (t *Tensor) GELUErf(ctx ml.Context) ml.Tensor {
	return &Tensor{
		b: t.b,
		t: C.ggml_gelu_erf_inplace(ctx.(*Context).ctx, t.t),
	}
}

func (t *Tensor) Sigmoid(ctx ml.Context) ml.Tensor {
	return &Tensor{
		b: t.b,
		t: C.ggml_sigmoid_inplace(ctx.(*Context).ctx, t.t),
	}
}

func (t *Tensor) SigmoidOut(ctx ml.Context) ml.Tensor {
	return &Tensor{
		b: t.b,
		t: C.ggml_sigmoid(ctx.(*Context).ctx, t.t),
	}
}

func (t *Tensor) Exp(ctx ml.Context) ml.Tensor {
	return &Tensor{
		b: t.b,
		t: C.ggml_exp(ctx.(*Context).ctx, t.t),
	}
}

func (t *Tensor) Softplus(ctx ml.Context) ml.Tensor {
	return &Tensor{
		b: t.b,
		t: C.ggml_softplus(ctx.(*Context).ctx, t.t),
	}
}

func (t *Tensor) CumSum(ctx ml.Context) ml.Tensor {
	return &Tensor{
		b: t.b,
		t: C.ggml_cumsum(ctx.(*Context).ctx, t.t),
	}
}

func (t *Tensor) Conv1D(ctx ml.Context, kernel ml.Tensor, stride, padding, dilation int) ml.Tensor {
	return &Tensor{
		b: t.b,
		t: C.ggml_conv_1d(ctx.(*Context).ctx, kernel.(*Tensor).t, t.t, C.int(stride), C.int(padding), C.int(dilation)),
	}
}

func (t *Tensor) SSMConv(ctx ml.Context, kernel ml.Tensor) ml.Tensor {
	return &Tensor{
		b: t.b,
		t: C.ggml_ssm_conv(ctx.(*Context).ctx, t.t, kernel.(*Tensor).t),
	}
}

func (t *Tensor) GatedDeltaStep(ctx ml.Context, k, v, g, beta, state ml.Tensor, eps, scale float32) ml.Tensor {
	if !t.b.gatedDeltaStep {
		return nil
	}
	return &Tensor{
		b: t.b,
		t: C.ggml_gated_delta_step(ctx.(*Context).ctx, t.t, k.(*Tensor).t, v.(*Tensor).t, g.(*Tensor).t,
			beta.(*Tensor).t, state.(*Tensor).t, C.float(eps), C.float(scale)),
	}
}

func (t *Tensor) Fill(ctx ml.Context, value float32) ml.Tensor {
	return &Tensor{
		b: t.b,
		t: C.ggml_fill(ctx.(*Context).ctx, t.t, C.float(value)),
	}
}

func (t *Tensor) Diag(ctx ml.Context) ml.Tensor {
	return &Tensor{
		b: t.b,
		t: C.ggml_diag(ctx.(*Context).ctx, t.t),
	}
}

func (t *Tensor) Tri(ctx ml.Context, triType int) ml.Tensor {
	return &Tensor{
		b: t.b,
		t: C.ggml_tri(ctx.(*Context).ctx, t.t, C.enum_ggml_tri_type(triType)),
	}
}

func (t *Tensor) SolveTri(ctx ml.Context, b ml.Tensor, left, lower, unitDiag bool) ml.Tensor {
	return &Tensor{
		b: t.b,
		t: C.ggml_solve_tri(ctx.(*Context).ctx, t.t, b.(*Tensor).t, C._Bool(left), C._Bool(lower), C._Bool(unitDiag)),
	}
}

func (t *Tensor) Repeat4D(ctx ml.Context, ne0, ne1, ne2, ne3 int) ml.Tensor {
	return &Tensor{
		b: t.b,
		t: C.ggml_repeat_4d(ctx.(*Context).ctx, t.t, C.int64_t(ne0), C.int64_t(ne1), C.int64_t(ne2), C.int64_t(ne3)),
	}
}

func (t *Tensor) View(ctx ml.Context, offset int, shape ...int) ml.Tensor {
	switch len(shape) {
	case 1:
		return &Tensor{
			b: t.b,
			t: C.ggml_view_1d(ctx.(*Context).ctx, t.t, C.int64_t(shape[0]), C.size_t(offset)),
		}
	case 3:
		return &Tensor{
			b: t.b,
			t: C.ggml_view_2d(ctx.(*Context).ctx, t.t,
				C.int64_t(shape[0]), C.int64_t(shape[2]),
				C.size_t(shape[1]),
				C.size_t(offset)),
		}
	case 5:
		return &Tensor{
			b: t.b,
			t: C.ggml_view_3d(ctx.(*Context).ctx, t.t,
				C.int64_t(shape[0]), C.int64_t(shape[2]), C.int64_t(shape[4]),
				C.size_t(shape[1]), C.size_t(shape[3]),
				C.size_t(offset)),
		}
	case 7:
		return &Tensor{
			b: t.b,
			t: C.ggml_view_4d(ctx.(*Context).ctx, t.t,
				C.int64_t(shape[0]), C.int64_t(shape[2]), C.int64_t(shape[4]), C.int64_t(shape[6]),
				C.size_t(shape[1]), C.size_t(shape[3]), C.size_t(shape[5]),
				C.size_t(offset)),
		}
	default:
		panic("unsupported number of dimensions")
	}
}

// Slice returns a view of the tensor sliced along dim from start to end with stride.
// Slice panics if the dimension is invalid or the slice parameters are out of range.
// If dim=0 and stride>1, the tensor is a copy rather than a view to ensure proper shape.
func (t *Tensor) Slice(ctx ml.Context, dim, start, end, stride int) ml.Tensor {
	if dim < 0 || dim >= C.GGML_MAX_DIMS {
		panic("invalid dimension")
	} else if start < 0 || end > t.Dim(dim) || start >= end || stride < 1 {
		panic("invalid slice parameters")
	}

	if dim == 0 && stride > 1 {
		return t.View(ctx,
			start*t.Stride(0), 1,
			stride*t.Stride(0), (end-start+1)/stride,
			t.Stride(1), t.Dim(1),
			t.Stride(2), t.Dim(2)*t.Dim(3),
		).Contiguous(ctx, (end-start+1)/stride, t.Dim(1), t.Dim(2), t.Dim(3))
	}

	args := []int{
		start * t.Stride(dim), t.Dim(0),
		t.Stride(1), t.Dim(1),
		t.Stride(2), t.Dim(2),
		t.Stride(3), t.Dim(3),
	}

	if stride == 1 {
		args[dim*2+1] = end - start
		return t.View(ctx, args[0], args[1:]...)
	} else {
		args[dim*2] = stride * t.Stride(dim)
		args[dim*2+1] = (end - start + 1) / stride
		return t.View(ctx, args[0], args[1:]...)
	}
}

func (t *Tensor) RoPE(ctx ml.Context, positions ml.Tensor, ropeDim int, ropeBase, ropeScale float32, options ...func(*rope.Options)) ml.Tensor {
	// Default options
	opts := rope.Options{Factors: &Tensor{}}

	// Apply any provided options
	for _, option := range options {
		option(&opts)
	}

	dequant := t.t
	if C.ggml_is_quantized(t.t._type) {
		dequant = C.ggml_cast(ctx.(*Context).ctx, t.t, C.GGML_TYPE_F32)
	}

	var tt *C.struct_ggml_tensor
	if len(opts.MRoPE.Sections) > 0 {
		mropeSections := make([]C.int32_t, 4)
		for i, section := range opts.MRoPE.Sections {
			mropeSections[i] = C.int32_t(section)
		}

		tt = C.ggml_rope_multi(
			ctx.(*Context).ctx,
			dequant,
			positions.(*Tensor).t,
			opts.Factors.(*Tensor).t,
			C.int(ropeDim),
			unsafe.SliceData(mropeSections),
			C.int(opts.Type),
			cmp.Or(C.int(opts.YaRN.OriginalContextLength), 128<<10),
			C.float(ropeBase), C.float(ropeScale),
			C.float(opts.YaRN.ExtrapolationFactor),
			cmp.Or(C.float(opts.YaRN.AttentionFactor), 1),
			cmp.Or(C.float(opts.YaRN.BetaFast), 32),
			cmp.Or(C.float(opts.YaRN.BetaSlow), 1),
		)
	} else {
		tt = C.ggml_rope_ext(
			ctx.(*Context).ctx,
			dequant,
			positions.(*Tensor).t,
			opts.Factors.(*Tensor).t,
			C.int(ropeDim), C.int(opts.Type),
			cmp.Or(C.int(opts.YaRN.OriginalContextLength), 128<<10),
			C.float(ropeBase), C.float(ropeScale),
			C.float(opts.YaRN.ExtrapolationFactor),
			cmp.Or(C.float(opts.YaRN.AttentionFactor), 1),
			cmp.Or(C.float(opts.YaRN.BetaFast), 32),
			cmp.Or(C.float(opts.YaRN.BetaSlow), 1),
		)
	}
	return &Tensor{b: t.b, t: tt}
}

func (t *Tensor) IM2Col(ctx ml.Context, t2 ml.Tensor, s0, s1, p0, p1, d0, d1 int) ml.Tensor {
	return &Tensor{
		b: t.b,
		t: C.ggml_im2col(ctx.(*Context).ctx, t.t, t2.(*Tensor).t, C.int(s0), C.int(s1), C.int(p0), C.int(p1), C.int(d0), C.int(d1), true, C.GGML_TYPE_F32),
	}
}

func (t *Tensor) GELU(ctx ml.Context, t2 ...ml.Tensor) ml.Tensor {
	if len(t2) > 0 {
		return &Tensor{
			b: t.b,
			t: C.ggml_geglu_split(ctx.(*Context).ctx, t.t, t2[0].(*Tensor).t),
		}
	}
	return &Tensor{
		b: t.b,
		t: C.ggml_gelu_inplace(ctx.(*Context).ctx, t.t),
	}
}

func (t *Tensor) SILU(ctx ml.Context, t2 ...ml.Tensor) ml.Tensor {
	if len(t2) > 0 {
		return &Tensor{
			b: t.b,
			t: C.ggml_swiglu_split(ctx.(*Context).ctx, t.t, t2[0].(*Tensor).t),
		}
	}
	return &Tensor{
		b: t.b,
		t: C.ggml_silu_inplace(ctx.(*Context).ctx, t.t),
	}
}

func (t *Tensor) RELU(ctx ml.Context, t2 ...ml.Tensor) ml.Tensor {
	if len(t2) > 0 {
		return &Tensor{
			b: t.b,
			t: C.ggml_reglu_split(ctx.(*Context).ctx, t.t, t2[0].(*Tensor).t),
		}
	}
	return &Tensor{
		b: t.b,
		t: C.ggml_relu_inplace(ctx.(*Context).ctx, t.t),
	}
}

func (t *Tensor) SILUAlphaLimit(ctx ml.Context, up ml.Tensor, alpha, limit float32) ml.Tensor {
	return &Tensor{
		b: t.b,
		t: C.ggml_swiglu_oai(ctx.(*Context).ctx, t.t, up.(*Tensor).t, C.float(alpha), C.float(limit)),
	}
}

func (t *Tensor) Conv2D(ctx ml.Context, t2 ml.Tensor, s0, s1, p0, p1, d0, d1 int) ml.Tensor {
	return &Tensor{
		b: t.b,
		t: C.ggml_conv_2d(ctx.(*Context).ctx, t.t, t2.(*Tensor).t, C.int(s0), C.int(s1), C.int(p0), C.int(p1), C.int(d0), C.int(d1)),
	}
}

func (t *Tensor) Conv3D(ctx ml.Context, t2 ml.Tensor, c, s0, s1, s2, p0, p1, p2, d0, d1, d2 int) ml.Tensor {
	var tt ml.Tensor = &Tensor{
		b: t.b,
		t: C.ggml_conv_3d(ctx.(*Context).ctx, t.t, t2.(*Tensor).t, C.int64_t(c), C.int(s0), C.int(s1), C.int(s2), C.int(p0), C.int(p1), C.int(p2), C.int(d0), C.int(d1), C.int(d2)),
	}

	tt = tt.Reshape(ctx, t.Dim(3)/c, t2.Dim(3)/c)
	return tt
}

func (t *Tensor) AvgPool2D(ctx ml.Context, k, s int, p float32) ml.Tensor {
	return &Tensor{
		b: t.b,
		t: C.ggml_pool_2d(ctx.(*Context).ctx, t.t, C.GGML_OP_POOL_AVG, C.int(k), C.int(k), C.int(s), C.int(s), C.float(p), C.float(p)),
	}
}

func (t *Tensor) Set(ctx ml.Context, t2 ml.Tensor, offset int, strides ...int) ml.Tensor {
	var tt *C.struct_ggml_tensor
	switch len(strides) {
	case 0:
		tt = C.ggml_set_1d(ctx.(*Context).ctx, t.t, t2.(*Tensor).t, C.size_t(offset))
	case 1:
		tt = C.ggml_set_2d(ctx.(*Context).ctx, t.t, t2.(*Tensor).t, C.size_t(offset), C.size_t(strides[0]))
	default:
		panic("unsupported number of dimensions")
	}

	return &Tensor{b: t.b, t: tt}
}

func (t *Tensor) ScaledDotProductAttention(ctx ml.Context, key, value, mask, sinks ml.Tensor, scale float64) ml.Tensor {
	var kqMask *C.struct_ggml_tensor
	if mask != nil {
		kqMask = mask.(*Tensor).t
	}

	query := t.Permute(ctx, 0, 2, 1, 3)
	key = key.Permute(ctx, 0, 2, 1, 3)

	if t.b.flashAttention {
		value = value.Permute(ctx, 0, 2, 1, 3)

		kqv := C.ggml_flash_attn_ext(ctx.(*Context).ctx, query.(*Tensor).t, key.(*Tensor).t, value.(*Tensor).t, kqMask, C.float(scale), 0, 0)
		if sinks != nil {
			C.ggml_flash_attn_ext_add_sinks(kqv, sinks.(*Tensor).t)
		}
		C.ggml_flash_attn_ext_set_prec(kqv, C.GGML_PREC_F32)
		return &Tensor{b: t.b, t: kqv}
	} else {
		if chunk := t.b.attnQueryChunk(key.Dim(1), query.Dim(1), query.Dim(2)); chunk < query.Dim(1) {
			return chunkedAttention(ctx, query.(*Tensor), key, value, kqMask, sinks, scale, chunk)
		}
		return attention(ctx, query, key, value, kqMask, sinks, scale)
	}
}

func (t *Tensor) QSAIndexScore(ctx ml.Context, slots, q, mask ml.Tensor) ml.Tensor {
	return &Tensor{
		b: t.b,
		t: C.ggml_qsa_index_score(ctx.(*Context).ctx, t.t, slots.(*Tensor).t, q.(*Tensor).t, mask.(*Tensor).t),
	}
}

func (t *Tensor) QSASelect(ctx ml.Context, score, cells, tail ml.Tensor, maskLen int) ml.Tensor {
	return &Tensor{
		b: t.b,
		t: C.ggml_qsa_select(ctx.(*Context).ctx, t.t, score.(*Tensor).t, cells.(*Tensor).t, tail.(*Tensor).t, C.int32_t(maskLen)),
	}
}

func (t *Tensor) QSAAttn(ctx ml.Context, key, value, idx ml.Tensor, scale float64, permutedV bool) ml.Tensor {
	query := t.Permute(ctx, 0, 2, 1, 3)
	k := key.Permute(ctx, 0, 2, 1, 3)
	var pv C.int32_t
	if permutedV {
		pv = 1
	}
	return &Tensor{
		b: t.b,
		t: C.ggml_qsa_attn(ctx.(*Context).ctx, query.(*Tensor).t, k.(*Tensor).t, value.(*Tensor).t, idx.(*Tensor).t, C.float(scale), pv),
	}
}

// groupMinRows is the fewest query rows whose heads are worth grouping: a batch of one
// takes the decode kernels, which need a row per matmul.
const groupMinRows = 32

// attention is attention without flash attention: query is [d, rows, heads], key
// [d, keys, kvHeads] and value [keys, d, kvHeads].
func attention(ctx ml.Context, query, key, value ml.Tensor, mask *C.struct_ggml_tensor, sinks ml.Tensor, scale float64) ml.Tensor {
	rows, heads, kvHeads := query.Dim(1), query.Dim(2), key.Dim(2)
	// A mask with a plane per head (inkling2's relative-position bias) keeps the heads apart.
	grouped := query.(*Tensor).b.groupHeads && rows >= groupMinRows && heads > kvHeads && (mask == nil || mask.ne[2] == 1)
	if grouped {
		// the heads that share a key/value head are consecutive
		query = query.Contiguous(ctx, query.Dim(0), rows*heads/kvHeads, kvHeads)
	}

	kq := key.MulmatFullPrec(ctx, query)
	if grouped {
		kq = kq.Reshape(ctx, key.Dim(1), rows, heads)
	}
	kq = &Tensor{
		b: query.(*Tensor).b,
		t: C.ggml_soft_max_ext(ctx.(*Context).ctx, kq.(*Tensor).t, mask, C.float(scale), 0),
	}
	if sinks != nil {
		C.ggml_soft_max_add_sinks(kq.(*Tensor).t, sinks.(*Tensor).t)
	}
	if grouped {
		kq = kq.Reshape(ctx, key.Dim(1), rows*heads/kvHeads, kvHeads)
	}

	kqv := value.Mulmat(ctx, kq)
	if grouped {
		kqv = kqv.Reshape(ctx, kqv.Dim(0), rows, heads)
	}
	if rows == 1 && kqv.Dim(3) == 1 {
		return kqv.Reshape(ctx, kqv.Dim(0), heads, 1)
	}
	return kqv.Permute(ctx, 0, 2, 1, 3).Contiguous(ctx)
}

// attnQueryChunk returns how many query rows one chunk of attention without
// flash attention may hold: its F32 scores, keys x rows x heads, stay under
// attnScoreBytes. It returns all rows when chunking is off or not needed.
func (b *Backend) attnQueryChunk(keys, rows, heads int) int {
	if b.attnScoreBytes == 0 || keys*heads == 0 {
		return rows
	}
	chunk := int(b.attnScoreBytes/int64(4*keys*heads)) / 32 * 32
	return min(max(chunk, 32), rows)
}

// chunkedAttention is attention without flash attention, run on query rows a
// chunk at a time so one chunk's scores, not the whole batch's, sit in memory
// (#609). Query rows are independent, so the result is the same.
func chunkedAttention(ctx ml.Context, query *Tensor, key, value ml.Tensor, mask *C.struct_ggml_tensor, sinks ml.Tensor, scale float64, chunk int) ml.Tensor {
	c := ctx.(*Context).ctx
	q := query.t
	var out ml.Tensor
	for q0 := 0; q0 < int(q.ne[1]); q0 += chunk {
		n := C.int64_t(min(chunk, int(q.ne[1])-q0))
		qc := &Tensor{b: query.b, t: C.ggml_view_4d(c, q, q.ne[0], n, q.ne[2], q.ne[3], q.nb[1], q.nb[2], q.nb[3], C.size_t(q0)*q.nb[1])}
		var mc *C.struct_ggml_tensor
		if mask != nil {
			mc = C.ggml_view_4d(c, mask, mask.ne[0], n, mask.ne[2], mask.ne[3], mask.nb[1], mask.nb[2], mask.nb[3], C.size_t(q0)*mask.nb[1])
			if mask.ne[2] > 1 {
				// softmax takes a contiguous mask, and a mask with a plane per head is not, cut by rows.
				mc = C.ggml_cont(c, mc)
			}
		}
		part := attention(ctx, qc, key, value, mc, sinks, scale)
		if out == nil {
			out = part
		} else {
			out = out.Concat(ctx, part, 2)
		}
	}
	return out
}

func (t *Tensor) Duplicate(ctx ml.Context) ml.Tensor {
	return &Tensor{
		b: t.b,
		t: C.ggml_dup(ctx.(*Context).ctx, t.t),
	}
}

func (t *Tensor) TopK(ctx ml.Context, k int) ml.Tensor {
	return &Tensor{
		b: t.b,
		t: C.ggml_top_k(ctx.(*Context).ctx, t.t, C.int(k)),
	}
}

func (t *Tensor) Argsort(ctx ml.Context) ml.Tensor {
	return &Tensor{
		b: t.b,
		t: C.ggml_argsort(ctx.(*Context).ctx, t.t, C.GGML_SORT_ORDER_ASC),
	}
}

func (t *Tensor) Mean(ctx ml.Context) ml.Tensor {
	return &Tensor{
		b: t.b,
		t: C.ggml_mean(ctx.(*Context).ctx, t.t),
	}
}

func (t *Tensor) Variance(ctx ml.Context) ml.Tensor {
	return t.Add(ctx, t.Mean(ctx).Scale(ctx, -1)).
		Sqr(ctx).
		SumRows(ctx).
		Scale(ctx, 1/float64(t.Dim(0)))
}

func (t *Tensor) Stddev(ctx ml.Context) ml.Tensor {
	return t.Variance(ctx).Sqrt(ctx)
}

func (t *Tensor) Sqr(ctx ml.Context) ml.Tensor {
	return &Tensor{
		b: t.b,
		t: C.ggml_sqr(ctx.(*Context).ctx, t.t),
	}
}

func (t *Tensor) Sqrt(ctx ml.Context) ml.Tensor {
	return &Tensor{
		b: t.b,
		t: C.ggml_sqrt(ctx.(*Context).ctx, t.t),
	}
}

func (t *Tensor) Abs(ctx ml.Context) ml.Tensor {
	return &Tensor{
		b: t.b,
		t: C.ggml_abs(ctx.(*Context).ctx, t.t),
	}
}

func (t *Tensor) Sgn(ctx ml.Context) ml.Tensor {
	return &Tensor{
		b: t.b,
		t: C.ggml_sgn(ctx.(*Context).ctx, t.t),
	}
}

func (t *Tensor) Clamp(ctx ml.Context, min, max float32) ml.Tensor {
	return &Tensor{
		b: t.b,
		t: C.ggml_clamp(ctx.(*Context).ctx, t.t, C.float(min), C.float(max)),
	}
}

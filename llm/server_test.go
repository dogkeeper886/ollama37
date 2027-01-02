package llm

import (
	"context"
	"errors"
	"fmt"
	"os"
	"strings"
	"testing"

	"github.com/ollama/ollama/api"
	"github.com/ollama/ollama/format"
	"github.com/ollama/ollama/fs/ggml"
	"github.com/ollama/ollama/ml"
	"golang.org/x/sync/semaphore"
)

func TestLLMServerFitGPU(t *testing.T) {
	type gpu struct {
		id   ml.DeviceID
		free int
	}

	minMemory := 457 * format.MebiByte

	tests := []struct {
		name        string
		gpus        []gpu
		layers      []int
		numGPU      int
		moe         bool
		requireFull bool
		expected    ml.GPULayersList
		expectedErr error
	}{
		{
			name:     "No GPU",
			layers:   []int{50 * format.MebiByte, 50 * format.MebiByte, 50 * format.MebiByte},
			numGPU:   -1,
			expected: ml.GPULayersList{},
		},
		{
			name:     "Full single GPU",
			gpus:     []gpu{{id: ml.DeviceID{ID: "gpu0"}, free: 256*format.MebiByte + minMemory}},
			layers:   []int{50 * format.MebiByte, 50 * format.MebiByte, 50 * format.MebiByte},
			numGPU:   -1,
			expected: ml.GPULayersList{{DeviceID: ml.DeviceID{ID: "gpu0"}, Layers: []int{0, 1, 2}}},
		},
		{
			name:     "Partial single GPU",
			gpus:     []gpu{{id: ml.DeviceID{ID: "gpu0"}, free: 256*format.MebiByte + minMemory}},
			layers:   []int{100 * format.MebiByte, 100 * format.MebiByte, 100 * format.MebiByte, 100 * format.MebiByte},
			numGPU:   -1,
			expected: ml.GPULayersList{{DeviceID: ml.DeviceID{ID: "gpu0"}, Layers: []int{1, 2}}},
		},
		{
			name:     "Partial single GPU keeps output layer",
			gpus:     []gpu{{id: ml.DeviceID{ID: "gpu0"}, free: 256*format.MebiByte + minMemory}},
			layers:   []int{100 * format.MebiByte, 100 * format.MebiByte, 100 * format.MebiByte, 40 * format.MebiByte},
			numGPU:   -1,
			expected: ml.GPULayersList{{DeviceID: ml.DeviceID{ID: "gpu0"}, Layers: []int{1, 2, 3}}},
		},
		{
			name:     "Partial single GPU MoE keeps output layer",
			gpus:     []gpu{{id: ml.DeviceID{ID: "gpu0"}, free: 256*format.MebiByte + minMemory}},
			layers:   []int{100 * format.MebiByte, 100 * format.MebiByte, 100 * format.MebiByte, 100 * format.MebiByte},
			numGPU:   -1,
			moe:      true,
			expected: ml.GPULayersList{{DeviceID: ml.DeviceID{ID: "gpu0"}, Layers: []int{2, 3}}},
		},
		{
			name:     "Partial single GPU MoE with numGPU 2",
			gpus:     []gpu{{id: ml.DeviceID{ID: "gpu0"}, free: 256*format.MebiByte + minMemory}},
			layers:   []int{100 * format.MebiByte, 100 * format.MebiByte, 100 * format.MebiByte, 100 * format.MebiByte},
			numGPU:   2,
			moe:      true,
			expected: ml.GPULayersList{{DeviceID: ml.DeviceID{ID: "gpu0"}, Layers: []int{1, 2}}},
		},
		{
			name:     "Single GPU with numGPU 1",
			gpus:     []gpu{{id: ml.DeviceID{ID: "gpu0"}, free: 256*format.MebiByte + minMemory}},
			layers:   []int{50 * format.MebiByte, 50 * format.MebiByte, 50 * format.MebiByte},
			numGPU:   1,
			expected: ml.GPULayersList{{DeviceID: ml.DeviceID{ID: "gpu0"}, Layers: []int{1}}},
		},
		{
			name:     "Single GPU with numGPU 0",
			gpus:     []gpu{{id: ml.DeviceID{ID: "gpu0"}, free: 256*format.MebiByte + minMemory}},
			layers:   []int{50 * format.MebiByte, 50 * format.MebiByte, 50 * format.MebiByte},
			numGPU:   0,
			expected: ml.GPULayersList{},
		},
		{
			name:     "Single GPU with numGPU 999",
			gpus:     []gpu{{id: ml.DeviceID{ID: "gpu0"}, free: 256*format.MebiByte + minMemory}},
			layers:   []int{100 * format.MebiByte, 100 * format.MebiByte, 100 * format.MebiByte, 100 * format.MebiByte},
			numGPU:   999,
			expected: ml.GPULayersList{{DeviceID: ml.DeviceID{ID: "gpu0"}, Layers: []int{0, 1, 2, 3}}},
		},
		{
			name:     "Multi GPU fits on one",
			gpus:     []gpu{{id: ml.DeviceID{ID: "gpu0"}, free: 128*format.MebiByte + minMemory}, {id: ml.DeviceID{ID: "gpu1"}, free: 256*format.MebiByte + minMemory}},
			layers:   []int{50 * format.MebiByte, 50 * format.MebiByte, 50 * format.MebiByte},
			numGPU:   -1,
			expected: ml.GPULayersList{{DeviceID: ml.DeviceID{ID: "gpu1"}, Layers: []int{0, 1, 2}}},
		},
		{
			name:     "Multi GPU split",
			gpus:     []gpu{{id: ml.DeviceID{ID: "gpu0"}, free: 128*format.MebiByte + minMemory}, {id: ml.DeviceID{ID: "gpu1"}, free: 256*format.MebiByte + minMemory}},
			layers:   []int{256 * format.MebiByte, 50 * format.MebiByte, 50 * format.MebiByte},
			numGPU:   -1,
			expected: ml.GPULayersList{{DeviceID: ml.DeviceID{ID: "gpu1"}, Layers: []int{0}}, {DeviceID: ml.DeviceID{ID: "gpu0"}, Layers: []int{1, 2}}},
		},
		{
			name:     "Multi GPU partial",
			gpus:     []gpu{{id: ml.DeviceID{ID: "gpu0"}, free: 128*format.MebiByte + minMemory}, {id: ml.DeviceID{ID: "gpu1"}, free: 256*format.MebiByte + minMemory}},
			layers:   []int{256 * format.MebiByte, 256 * format.MebiByte, 50 * format.MebiByte},
			numGPU:   -1,
			expected: ml.GPULayersList{{DeviceID: ml.DeviceID{ID: "gpu1"}, Layers: []int{1}}, {DeviceID: ml.DeviceID{ID: "gpu0"}, Layers: []int{2}}},
		},
		{
			name:     "Multi GPU numGPU 1",
			gpus:     []gpu{{id: ml.DeviceID{ID: "gpu0"}, free: 128*format.MebiByte + minMemory}, {id: ml.DeviceID{ID: "gpu1"}, free: 256*format.MebiByte + minMemory}},
			layers:   []int{50 * format.MebiByte, 50 * format.MebiByte, 50 * format.MebiByte},
			numGPU:   1,
			expected: ml.GPULayersList{{DeviceID: ml.DeviceID{ID: "gpu1"}, Layers: []int{1}}},
		},
		{
			name:     "Multi GPU numGPU 2",
			gpus:     []gpu{{id: ml.DeviceID{ID: "gpu0"}, free: 128*format.MebiByte + minMemory}, {id: ml.DeviceID{ID: "gpu1"}, free: 256*format.MebiByte + minMemory}},
			layers:   []int{256 * format.MebiByte, 50 * format.MebiByte, 50 * format.MebiByte},
			numGPU:   2,
			expected: ml.GPULayersList{{DeviceID: ml.DeviceID{ID: "gpu1"}, Layers: []int{0}}, {DeviceID: ml.DeviceID{ID: "gpu0"}, Layers: []int{1}}},
		},
		{
			name:     "Multi GPU numGPU 999",
			gpus:     []gpu{{id: ml.DeviceID{ID: "gpu0"}, free: 128*format.MebiByte + minMemory}, {id: ml.DeviceID{ID: "gpu1"}, free: 256*format.MebiByte + minMemory}},
			layers:   []int{256 * format.MebiByte, 256 * format.MebiByte, 50 * format.MebiByte},
			numGPU:   999,
			expected: ml.GPULayersList{{DeviceID: ml.DeviceID{ID: "gpu1"}, Layers: []int{0, 1}}, {DeviceID: ml.DeviceID{ID: "gpu0"}, Layers: []int{2}}},
		},
		{
			name:     "Multi GPU different libraries",
			gpus:     []gpu{{id: ml.DeviceID{Library: "CUDA", ID: "gpu0"}, free: 128*format.MebiByte + minMemory}, {id: ml.DeviceID{Library: "ROCm", ID: "gpu1"}, free: 256*format.MebiByte + minMemory}},
			layers:   []int{128 * format.MebiByte, 128 * format.MebiByte, 50 * format.MebiByte},
			numGPU:   -1,
			expected: ml.GPULayersList{{DeviceID: ml.DeviceID{ID: "gpu1", Library: "ROCm"}, Layers: []int{0, 1}}},
		},
		{
			name:        "requireFull",
			gpus:        []gpu{{id: ml.DeviceID{ID: "gpu0"}, free: 256*format.MebiByte + minMemory}},
			layers:      []int{100 * format.MebiByte, 100 * format.MebiByte, 100 * format.MebiByte, 100 * format.MebiByte},
			numGPU:      -1,
			requireFull: true,
			expectedErr: ErrLoadRequiredFull,
		},
		{
			name:        "requireFull numGPU",
			gpus:        []gpu{{id: ml.DeviceID{ID: "gpu0"}, free: 256 * format.MebiByte}},
			layers:      []int{100 * format.MebiByte, 100 * format.MebiByte, 100 * format.MebiByte, 100 * format.MebiByte},
			numGPU:      4,
			requireFull: true,
			expectedErr: ErrLoadRequiredFull,
		},
	}

	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			var systemInfo ml.SystemInfo
			systemInfo.TotalMemory = format.GibiByte
			systemInfo.FreeMemory = 512 * format.MebiByte
			systemInfo.FreeSwap = 256 * format.MebiByte

			gpus := make([]ml.DeviceInfo, len(tt.gpus))
			for i := range tt.gpus {
				gpus[i].DeviceID = tt.gpus[i].id
				gpus[i].FreeMemory = uint64(tt.gpus[i].free)
			}

			s := &ollamaServer{
				moe: tt.moe,
				llmServer: llmServer{
					totalLayers: uint64(len(tt.layers)),
					options: api.Options{
						Runner: api.Runner{
							NumGPU: tt.numGPU,
						},
					},
				},
			}

			s.mem = &ml.BackendMemory{CPU: ml.DeviceMemory{
				Weights: make([]uint64, s.totalLayers),
				Cache:   make([]uint64, s.totalLayers),
			}, GPUs: make([]ml.DeviceMemory, len(gpus))}

			for i := range tt.layers {
				s.mem.CPU.Weights[i] = uint64(tt.layers[i])
			}

			for i := range s.mem.GPUs {
				s.mem.GPUs[i].DeviceID = gpus[i].DeviceID
				s.mem.GPUs[i].Weights = make([]uint64, s.totalLayers)
				s.mem.GPUs[i].Cache = make([]uint64, s.totalLayers)
			}

			gpuLayers, _, _, err := s.createLayout(systemInfo, gpus, s.mem, tt.requireFull, 0, nil)
			if err != tt.expectedErr {
				t.Fatalf("fitGPU returned error: %v", err)
			}
			if gpuLayers.Hash() != tt.expected.Hash() {
				t.Errorf("fitGPU assigned %v, want %v", gpuLayers, tt.expected)
			}
		})
	}
}

func TestSelectiveMoEExpertOffload(t *testing.T) {
	t.Setenv("OLLAMA_MOE_CACHE", "0")
	minMemory := 457 * format.MebiByte
	systemInfo := ml.SystemInfo{TotalMemory: 32 * format.GibiByte, FreeMemory: 24 * format.GibiByte}
	gpu0 := ml.DeviceInfo{
		DeviceID:    ml.DeviceID{ID: "gpu0", Library: "CUDA"},
		TotalMemory: 2 * format.GibiByte,
		FreeMemory:  uint64(950*format.MebiByte + minMemory),
	}

	makeServer := func(numGPU int) *ollamaServer {
		return &ollamaServer{
			llmServer: llmServer{
				options:     api.Options{Runner: api.Runner{NumGPU: numGPU}},
				totalLayers: 5, // 4 repeating blocks (0..3) + output (4)
			},
			moe: true,
		}
	}

	// 4 repeating layers: 50 MiB attention/dense + 400 MiB routed experts each; output: 100 MiB.
	// Total = 1900 MiB (> 950 MiB VRAM), base = 300 MiB (fits easily with 650 MiB left -> 1 expert layer fits).
	memPass1 := &ml.BackendMemory{
		ExpertWeights: []uint64{400 * format.MebiByte, 400 * format.MebiByte, 400 * format.MebiByte, 400 * format.MebiByte, 0},
		CPU: ml.DeviceMemory{
			Weights: []uint64{450 * format.MebiByte, 450 * format.MebiByte, 450 * format.MebiByte, 450 * format.MebiByte, 100 * format.MebiByte},
			Cache:   make([]uint64, 5),
		},
		GPUs: []ml.DeviceMemory{{
			DeviceID: gpu0.DeviceID,
			Weights:  make([]uint64, 5),
			Cache:    make([]uint64, 5),
		}},
	}

	s := makeServer(-1)
	gpuLayers, hostExperts, expertCache, err := s.createLayout(systemInfo, []ml.DeviceInfo{gpu0}, memPass1, false, 0, nil)
	if err != nil {
		t.Fatalf("pass 1 error: %v", err)
	}
	if len(expertCache) != 0 {
		t.Fatalf("OLLAMA_MOE_CACHE=0 should not allocate expertCache, got %v", expertCache)
	}
	if gpuLayers.Sum() != 5 {
		t.Fatalf("pass 1 placed %d GPU layers, want 5 (%v)", gpuLayers.Sum(), gpuLayers)
	}
	wantHost := []int{0, 1, 2}
	if fmt.Sprint(hostExperts) != fmt.Sprint(wantHost) {
		t.Fatalf("pass 1 hostExperts = %v, want %v", hostExperts, wantHost)
	}

	// Pass 2 invariance: once layers 0,1,2 experts live in HostWeights, Weights[0..2] hold only base (50 MiB).
	memPass2 := &ml.BackendMemory{
		HostWeights:   3 * 400 * format.MebiByte,
		ExpertWeights: memPass1.ExpertWeights,
		CPU: ml.DeviceMemory{
			Weights: make([]uint64, 5),
			Cache:   make([]uint64, 5),
		},
		GPUs: []ml.DeviceMemory{{
			DeviceID: gpu0.DeviceID,
			Weights:  []uint64{50 * format.MebiByte, 50 * format.MebiByte, 50 * format.MebiByte, 450 * format.MebiByte, 100 * format.MebiByte},
			Cache:    make([]uint64, 5),
		}},
	}
	gpuLayers2, hostExperts2, _, err := s.createLayout(systemInfo, []ml.DeviceInfo{gpu0}, memPass2, false, 0, hostExperts)
	if err != nil {
		t.Fatalf("pass 2 error: %v", err)
	}
	if gpuLayers2.Hash() != gpuLayers.Hash() || fmt.Sprint(hostExperts2) != fmt.Sprint(wantHost) {
		t.Fatalf("pass 2 drifted: layers=%v hostExperts=%v, want layers=%v hostExperts=%v", gpuLayers2, hostExperts2, gpuLayers, wantHost)
	}

	// When full model fits in VRAM, no experts are offloaded.
	bigGPU := gpu0
	bigGPU.FreeMemory = uint64(3*format.GibiByte + minMemory)
	gpuLayersFull, hostExpertsFull, _, err := s.createLayout(systemInfo, []ml.DeviceInfo{bigGPU}, memPass1, false, 0, nil)
	if err != nil {
		t.Fatalf("full fit error: %v", err)
	}
	if gpuLayersFull.Sum() != 5 || len(hostExpertsFull) != 0 {
		t.Fatalf("full fit = layers %d hostExperts %v, want 5 and empty", gpuLayersFull.Sum(), hostExpertsFull)
	}

	// Explicit num_gpu disables selective expert offload.
	sExplicit := makeServer(2)
	_, hostExplicit, _, err := sExplicit.createLayout(systemInfo, []ml.DeviceInfo{gpu0}, memPass1, false, 0, nil)
	if err != nil {
		t.Fatalf("explicit num_gpu error: %v", err)
	}
	if len(hostExplicit) != 0 {
		t.Fatalf("explicit num_gpu hostExperts = %v, want empty", hostExplicit)
	}
}

func TestSelectiveMoEExpertOffloadMultiGPU(t *testing.T) {
	t.Setenv("OLLAMA_MOE_CACHE", "0")
	minMemory := 457 * format.MebiByte
	systemInfo := ml.SystemInfo{TotalMemory: 64 * format.GibiByte, FreeMemory: 48 * format.GibiByte}
	makeGPU := func(id string, freeMiB uint64) ml.DeviceInfo {
		var free uint64
		if freeMiB > 0 {
			free = freeMiB*format.MebiByte + uint64(minMemory)
		}
		return ml.DeviceInfo{
			DeviceID:    ml.DeviceID{ID: id, Library: "CUDA"},
			TotalMemory: 2 * format.GibiByte,
			FreeMemory:  free,
		}
	}

	// 6 repeating layers (50 MiB base + 400 MiB experts = 450 MiB each) + 100 MiB output = 2800 MiB total.
	// Base total = 400 MiB (fits easily on 1 GPU of 950 MiB, which previously trapped #753 on 1 die, #779).
	makeMem := func(gpus []ml.DeviceInfo) *ml.BackendMemory {
		devMems := make([]ml.DeviceMemory, len(gpus))
		for i, g := range gpus {
			devMems[i] = ml.DeviceMemory{
				DeviceID: g.DeviceID,
				Weights:  make([]uint64, 7),
				Cache:    make([]uint64, 7),
			}
		}
		return &ml.BackendMemory{
			ExpertWeights: []uint64{
				400 * format.MebiByte, 400 * format.MebiByte, 400 * format.MebiByte,
				400 * format.MebiByte, 400 * format.MebiByte, 400 * format.MebiByte,
				0,
			},
			CPU: ml.DeviceMemory{
				Weights: []uint64{
					450 * format.MebiByte, 450 * format.MebiByte, 450 * format.MebiByte,
					450 * format.MebiByte, 450 * format.MebiByte, 450 * format.MebiByte,
					100 * format.MebiByte,
				},
				Cache: make([]uint64, 7),
			},
			GPUs: devMems,
		}
	}

	s := &ollamaServer{
		llmServer: llmServer{
			options:     api.Options{Runner: api.Runner{NumGPU: -1}},
			totalLayers: 7,
		},
		moe: true,
	}

	// 2-die rig (1900 MiB total < 2800 MiB full): must spread base across BOTH dies and keep
	// experts on both dies instead of leaving GPU 1 empty.
	gpus2 := []ml.DeviceInfo{makeGPU("gpu0", 950), makeGPU("gpu1", 950)}
	gpuLayers2, hostExperts2, _, err := s.createLayout(systemInfo, gpus2, makeMem(gpus2), false, 0, nil)
	if err != nil {
		t.Fatalf("2-die pass 1 error: %v", err)
	}
	if gpuLayers2.Sum() != 7 {
		t.Fatalf("2-die placed %d layers, want 7 (%v)", gpuLayers2.Sum(), gpuLayers2)
	}
	if len(gpuLayers2) != 2 || len(gpuLayers2[0].Layers) == 0 || len(gpuLayers2[1].Layers) == 0 {
		t.Fatalf("2-die did not spread across both GPUs: %v", gpuLayers2)
	}
	// With ~750 MiB remaining on each GPU after base, each GPU keeps 1 expert layer -> 2 GPU / 4 host.
	// Wait: GPU0 holds 4 base layers (200 MiB -> 750 MiB left -> 1 expert), GPU1 holds 2 base + output (200 MiB -> 750 MiB left -> 1 expert),
	// so 2 expert layers stay on GPU (vs 1 on a single die) and 4 spill to host.
	if len(hostExperts2) > 4 {
		t.Fatalf("2-die hostExperts = %v (len %d), want <= 4 (both dies should retain experts)", hostExperts2, len(hostExperts2))
	}

	// Pass 2 convergence invariance on 2-die rig.
	memPass2 := makeMem(gpus2)
	memPass2.CPU.Weights = make([]uint64, 7)
	memPass2.HostWeights = uint64(len(hostExperts2)) * 400 * format.MebiByte
	hostSet := map[int]bool{}
	for _, l := range hostExperts2 {
		hostSet[l] = true
	}
	for gi, gl := range gpuLayers2 {
		for _, l := range gl.Layers {
			if l == 6 {
				memPass2.GPUs[gi].Weights[l] = 100 * format.MebiByte
			} else if hostSet[l] {
				memPass2.GPUs[gi].Weights[l] = 50 * format.MebiByte
			} else {
				memPass2.GPUs[gi].Weights[l] = 450 * format.MebiByte
			}
		}
	}
	gpuLayers2b, hostExperts2b, _, err := s.createLayout(systemInfo, gpus2, memPass2, false, 0, hostExperts2)
	if err != nil {
		t.Fatalf("2-die pass 2 error: %v", err)
	}
	if gpuLayers2b.Hash() != gpuLayers2.Hash() || fmt.Sprint(hostExperts2b) != fmt.Sprint(hostExperts2) {
		t.Fatalf("2-die pass 2 drifted: layers=%v hostExperts=%v, want layers=%v hostExperts=%v", gpuLayers2b, hostExperts2b, gpuLayers2, hostExperts2)
	}

	// 3-die rig (2400 MiB total < 2800 MiB full): must spread across all 3 GPUs and keep more experts on GPU.
	gpus3 := []ml.DeviceInfo{makeGPU("gpu0", 800), makeGPU("gpu1", 800), makeGPU("gpu2", 800)}
	gpuLayers3, hostExperts3, _, err := s.createLayout(systemInfo, gpus3, makeMem(gpus3), false, 0, nil)
	if err != nil {
		t.Fatalf("3-die error: %v", err)
	}
	if gpuLayers3.Sum() != 7 || len(gpuLayers3) != 3 {
		t.Fatalf("3-die did not spread across all 3 GPUs: %v", gpuLayers3)
	}
	for _, gl := range gpuLayers3 {
		if len(gl.Layers) == 0 {
			t.Fatalf("3-die left a GPU empty: %v", gpuLayers3)
		}
	}
	if len(hostExperts3) >= len(hostExperts2) {
		t.Fatalf("3-die hostExperts = %v (len %d), expected fewer host experts than 2-die (%d)", hostExperts3, len(hostExperts3), len(hostExperts2))
	}

	// Trailing GPU with 0 free memory must be skipped cleanly (no empty GPULayers entry).
	gpusZero := []ml.DeviceInfo{makeGPU("gpu0", 950), makeGPU("gpu1", 950), makeGPU("gpu2", 0)}
	gpuLayersZero, _, _, err := s.createLayout(systemInfo, gpusZero, makeMem(gpusZero), false, 0, nil)
	if err != nil {
		t.Fatalf("zero-mem trailing GPU error: %v", err)
	}
	if len(gpuLayersZero) != 2 {
		t.Fatalf("zero-mem trailing GPU should be excluded, got %v", gpuLayersZero)
	}
}

func TestHeterogeneousGPUPreference(t *testing.T) {
	minMemory := uint64(457 * format.MebiByte)
	systemInfo := ml.SystemInfo{TotalMemory: 64 * format.GibiByte, FreeMemory: 48 * format.GibiByte}

	// Simulate sm37-sm61: 2x K80 (sm_37, 11.2 GiB free) + 1x GTX 1080 Ti (sm_61, 10.5 GiB free).
	k80a := ml.DeviceInfo{
		DeviceID:     ml.DeviceID{ID: "k80-0", Library: "CUDA"},
		ComputeMajor: 3, ComputeMinor: 7,
		TotalMemory: 11441 * format.MebiByte,
		FreeMemory:  11200*format.MebiByte + minMemory,
	}
	k80b := ml.DeviceInfo{
		DeviceID:     ml.DeviceID{ID: "k80-1", Library: "CUDA"},
		ComputeMajor: 3, ComputeMinor: 7,
		TotalMemory: 11441 * format.MebiByte,
		FreeMemory:  11200*format.MebiByte + minMemory,
	}
	ti := ml.DeviceInfo{
		DeviceID:     ml.DeviceID{ID: "1080ti", Library: "CUDA"},
		ComputeMajor: 6, ComputeMinor: 1,
		TotalMemory: 11170 * format.MebiByte,
		FreeMemory:  10100*format.MebiByte + minMemory,
	}
	gpus := []ml.DeviceInfo{k80a, k80b, ti}

	makeMem := func(layerWeights []uint64) *ml.BackendMemory {
		n := len(layerWeights)
		devMems := make([]ml.DeviceMemory, len(gpus))
		for i, g := range gpus {
			devMems[i] = ml.DeviceMemory{DeviceID: g.DeviceID, Weights: make([]uint64, n), Cache: make([]uint64, n)}
		}
		return &ml.BackendMemory{
			CPU:  ml.DeviceMemory{Weights: layerWeights, Cache: make([]uint64, n)},
			GPUs: devMems,
		}
	}

	// 1-die model (6 GiB): must land on 1080 Ti, not K80.
	layers1 := make([]uint64, 6)
	for i := range layers1 {
		layers1[i] = 1000 * format.MebiByte
	}
	s1 := &ollamaServer{llmServer: llmServer{options: api.Options{Runner: api.Runner{NumGPU: -1}}, totalLayers: 6}}
	gl1, _, _, err := s1.createLayout(systemInfo, gpus, makeMem(layers1), false, 0, nil)
	if err != nil {
		t.Fatalf("1-die error: %v", err)
	}
	if len(gl1) != 1 || gl1[0].ID != "1080ti" {
		t.Fatalf("1-die model landed on %v, want 1080ti only", gl1)
	}

	// 2-die model (16 GiB): must use 1080 Ti + 1x K80, not 2x K80.
	layers2 := make([]uint64, 16)
	for i := range layers2 {
		layers2[i] = 1000 * format.MebiByte
	}
	s2 := &ollamaServer{llmServer: llmServer{options: api.Options{Runner: api.Runner{NumGPU: -1}}, totalLayers: 16}}
	gl2, _, _, err := s2.createLayout(systemInfo, gpus, makeMem(layers2), false, 0, nil)
	if err != nil {
		t.Fatalf("2-die error: %v", err)
	}
	if len(gl2) != 2 {
		t.Fatalf("2-die model used %d GPUs (%v), want 2", len(gl2), gl2)
	}
	hasTi := false
	for _, g := range gl2 {
		if g.ID == "1080ti" {
			hasTi = true
		}
	}
	if !hasTi {
		t.Fatalf("2-die model skipped 1080ti: %v", gl2)
	}
	// Output head (layer 15) must live on 1080 Ti, and 1080 Ti should be packed to its full 10 GiB
	// (10 layers) before spilling only 6 layers to K80.
	var tiLayers2, k80Layers2 []int
	for _, g := range gl2 {
		if g.ID == "1080ti" {
			tiLayers2 = g.Layers
		} else {
			k80Layers2 = append(k80Layers2, g.Layers...)
		}
	}
	if len(tiLayers2) != 10 || tiLayers2[len(tiLayers2)-1] != 15 {
		t.Fatalf("2-die 1080ti layers = %v, want 10 top layers ending at 15", tiLayers2)
	}
	if len(k80Layers2) != 6 {
		t.Fatalf("2-die k80 layers = %v, want 6", k80Layers2)
	}

	// 3-die model (24 GiB across 32.5 GiB total): 1080 Ti must pack 10 top layers (including output 23)
	// and the two K80 dies must balance the remaining 14 bottom layers (7 + 7).
	layers3 := make([]uint64, 24)
	for i := range layers3 {
		layers3[i] = 1000 * format.MebiByte
	}
	s3 := &ollamaServer{llmServer: llmServer{options: api.Options{Runner: api.Runner{NumGPU: -1}}, totalLayers: 24}}
	gl3, _, _, err := s3.createLayout(systemInfo, gpus, makeMem(layers3), false, 0, nil)
	if err != nil {
		t.Fatalf("3-die error: %v", err)
	}
	if len(gl3) != 3 || gl3.Sum() != 24 {
		t.Fatalf("3-die layout = %v, want 3 GPUs totaling 24 layers", gl3)
	}
	lastGPU := gl3[len(gl3)-1]
	if lastGPU.ID != "1080ti" || len(lastGPU.Layers) != 10 || lastGPU.Layers[len(lastGPU.Layers)-1] != 23 {
		t.Fatalf("3-die top GPU = %v, want 1080ti with 10 layers ending at 23", lastGPU)
	}
	if len(gl3[0].Layers) != 7 || len(gl3[1].Layers) != 7 {
		t.Fatalf("3-die K80 balance = %d + %d, want 7 + 7 (%v)", len(gl3[0].Layers), len(gl3[1].Layers), gl3)
	}
}

func TestDynamicMoEExpertCache(t *testing.T) {
	t.Setenv("OLLAMA_MOE_CACHE", "")
	minMemory := uint64(457 * format.MebiByte)
	systemInfo := ml.SystemInfo{TotalMemory: 64 * format.GibiByte, FreeMemory: 48 * format.GibiByte}

	makeGPU := func(id string, freeMiB uint64) ml.DeviceInfo {
		return ml.DeviceInfo{
			DeviceID:    ml.DeviceID{ID: id, Library: "CUDA"},
			TotalMemory: 12 * format.GibiByte,
			FreeMemory:  freeMiB*format.MebiByte + minMemory,
		}
	}

	// 4 repeating MoE layers (50 MiB base + 1000 MiB experts) + 100 MiB output = 4300 MiB total.
	// Base total = 300 MiB. On a 2000 MiB free GPU, remaining = 1700 MiB -> slab = 1568 MiB (1700 - 128 aligned to 16 MiB).
	gpu0 := makeGPU("gpu0", 2000)
	memPass1 := &ml.BackendMemory{
		ExpertWeights: []uint64{1000 * format.MebiByte, 1000 * format.MebiByte, 1000 * format.MebiByte, 1000 * format.MebiByte, 0},
		CPU: ml.DeviceMemory{
			Weights: []uint64{1050 * format.MebiByte, 1050 * format.MebiByte, 1050 * format.MebiByte, 1050 * format.MebiByte, 100 * format.MebiByte},
			Cache:   make([]uint64, 5),
		},
		GPUs: []ml.DeviceMemory{{
			DeviceID: gpu0.DeviceID,
			Weights:  make([]uint64, 5),
			Cache:    make([]uint64, 5),
		}},
	}
	s := &ollamaServer{
		llmServer: llmServer{
			options:     api.Options{Runner: api.Runner{NumGPU: -1}},
			totalLayers: 5,
		},
		moe: true,
	}

	gl, hostExperts, expertCache, err := s.createLayout(systemInfo, []ml.DeviceInfo{gpu0}, memPass1, false, 0, nil)
	if err != nil {
		t.Fatalf("pass 1 error: %v", err)
	}
	if gl.Sum() != 5 {
		t.Fatalf("placed %d GPU layers, want 5", gl.Sum())
	}
	wantHost := []int{0, 1, 2, 3}
	if fmt.Sprint(hostExperts) != fmt.Sprint(wantHost) {
		t.Fatalf("hostExperts = %v, want %v", hostExperts, wantHost)
	}
	if len(expertCache) != 1 || expertCache[0].DeviceID != gpu0.DeviceID {
		t.Fatalf("expertCache = %v, want 1 entry for gpu0", expertCache)
	}
	wantBudget := uint64(1568) * format.MebiByte
	if expertCache[0].Bytes != wantBudget {
		t.Fatalf("expertCache[0].Bytes = %d MiB, want %d MiB", expertCache[0].Bytes/format.MebiByte, wantBudget/format.MebiByte)
	}

	// Pass 2 convergence invariance: GPU Weights hold only base (50 MiB/layer) and ExpertCache holds allocated slab.
	memPass2 := &ml.BackendMemory{
		HostWeights:   4 * 1000 * format.MebiByte,
		ExpertWeights: memPass1.ExpertWeights,
		CPU:           ml.DeviceMemory{Weights: make([]uint64, 5), Cache: make([]uint64, 5)},
		GPUs: []ml.DeviceMemory{{
			DeviceID:    gpu0.DeviceID,
			Weights:     []uint64{50 * format.MebiByte, 50 * format.MebiByte, 50 * format.MebiByte, 50 * format.MebiByte, 100 * format.MebiByte},
			Cache:       make([]uint64, 5),
			ExpertCache: expertCache[0].Bytes,
		}},
	}
	gl2, hostExperts2, expertCache2, err := s.createLayout(systemInfo, []ml.DeviceInfo{gpu0}, memPass2, false, 0, hostExperts)
	if err != nil {
		t.Fatalf("pass 2 error: %v", err)
	}
	if gl2.Hash() != gl.Hash() || fmt.Sprint(hostExperts2) != fmt.Sprint(hostExperts) || fmt.Sprint(expertCache2) != fmt.Sprint(expertCache) {
		t.Fatalf("pass 2 drifted: got (%v, %v, %v), want (%v, %v, %v)", gl2, hostExperts2, expertCache2, gl, hostExperts, expertCache)
	}

	// Explicit MiB cap via OLLAMA_MOE_CACHE=512.
	t.Setenv("OLLAMA_MOE_CACHE", "512")
	_, _, cappedCache, err := s.createLayout(systemInfo, []ml.DeviceInfo{gpu0}, memPass1, false, 0, nil)
	if err != nil {
		t.Fatalf("capped error: %v", err)
	}
	if len(cappedCache) != 1 || cappedCache[0].Bytes != 512*format.MebiByte {
		t.Fatalf("capped expertCache = %v, want 512 MiB", cappedCache)
	}

	// Full-fit model never allocates expertCache.
	t.Setenv("OLLAMA_MOE_CACHE", "")
	bigGPU := makeGPU("big", 6000)
	memBig := &ml.BackendMemory{
		ExpertWeights: memPass1.ExpertWeights,
		CPU:           memPass1.CPU,
		GPUs:          []ml.DeviceMemory{{DeviceID: bigGPU.DeviceID, Weights: make([]uint64, 5), Cache: make([]uint64, 5)}},
	}
	_, hostFull, cacheFull, err := s.createLayout(systemInfo, []ml.DeviceInfo{bigGPU}, memBig, false, 0, nil)
	if err != nil {
		t.Fatalf("full fit error: %v", err)
	}
	if len(hostFull) != 0 || len(cacheFull) != 0 {
		t.Fatalf("full fit got host=%v cache=%v, want both empty", hostFull, cacheFull)
	}

	// 2-die spill: both GPUs overflow their owned MoE layers and both receive a cache slab.
	// 6 repeating layers (50 MiB base + 1000 MiB experts each) + 100 MiB output; 1500 MiB free per GPU.
	gpus2 := []ml.DeviceInfo{makeGPU("g0", 1500), makeGPU("g1", 1500)}
	mem2 := &ml.BackendMemory{
		ExpertWeights: []uint64{
			1000 * format.MebiByte, 1000 * format.MebiByte, 1000 * format.MebiByte,
			1000 * format.MebiByte, 1000 * format.MebiByte, 1000 * format.MebiByte,
			0,
		},
		CPU: ml.DeviceMemory{
			Weights: []uint64{
				1050 * format.MebiByte, 1050 * format.MebiByte, 1050 * format.MebiByte,
				1050 * format.MebiByte, 1050 * format.MebiByte, 1050 * format.MebiByte,
				100 * format.MebiByte,
			},
			Cache: make([]uint64, 7),
		},
		GPUs: []ml.DeviceMemory{
			{DeviceID: gpus2[0].DeviceID, Weights: make([]uint64, 7), Cache: make([]uint64, 7)},
			{DeviceID: gpus2[1].DeviceID, Weights: make([]uint64, 7), Cache: make([]uint64, 7)},
		},
	}
	s2 := &ollamaServer{
		llmServer: llmServer{
			options:     api.Options{Runner: api.Runner{NumGPU: -1}},
			totalLayers: 7,
		},
		moe: true,
	}
	glMulti, hostMulti, cacheMulti, err := s2.createLayout(systemInfo, gpus2, mem2, false, 0, nil)
	if err != nil {
		t.Fatalf("2-die cache error: %v", err)
	}
	if len(glMulti) != 2 || len(cacheMulti) != 2 || len(hostMulti) != 6 {
		t.Fatalf("2-die cache got gl=%v host=%v cache=%v, want 2 GPUs, 6 host layers, 2 cache slabs", glMulti, hostMulti, cacheMulti)
	}

	// High-VRAM spill (>50% experts fit): hybrid static+dynamic retains top layers statically
	// while keeping a >=50% slab for the spilled bottom layers.
	highGPU := makeGPU("high", 3600) // base=300 -> rem=3300 -> budget=3172 across 4*1000=4000 (79%): keeps 2 static (2000), 2 dynamic (1172 -> 1168 MiB = 58.4%).
	memHigh := &ml.BackendMemory{
		ExpertWeights: memPass1.ExpertWeights,
		CPU:           memPass1.CPU,
		GPUs:          []ml.DeviceMemory{{DeviceID: highGPU.DeviceID, Weights: make([]uint64, 5), Cache: make([]uint64, 5)}},
	}
	glHigh, hostHigh, cacheHigh, err := s.createLayout(systemInfo, []ml.DeviceInfo{highGPU}, memHigh, false, 0, nil)
	if err != nil {
		t.Fatalf("hybrid high-VRAM error: %v", err)
	}
	if glHigh.Sum() != 5 || fmt.Sprint(hostHigh) != "[0 1]" || len(cacheHigh) != 1 || cacheHigh[0].Bytes != 1168*format.MebiByte {
		t.Fatalf("hybrid high-VRAM got gl=%v host=%v cache=%v, want 5 layers, host=[0 1], cache=1168 MiB", glHigh, hostHigh, cacheHigh)
	}
}

func TestLLMServerCompletionFormat(t *testing.T) {
	// This test was written to fix an already deployed issue. It is a bit
	// of a mess, and but it's good enough, until we can refactoring the
	// Completion method to be more testable.

	ctx, cancel := context.WithCancel(t.Context())
	s := &llmServer{
		sem: semaphore.NewWeighted(1), // required to prevent nil panic
	}

	checkInvalid := func(format string) {
		t.Helper()
		err := s.Completion(ctx, CompletionRequest{
			Options: new(api.Options),
			Format:  []byte(format),
		}, nil)

		want := fmt.Sprintf("invalid format: %q; expected \"json\" or a valid JSON Schema", format)
		if err == nil || !strings.Contains(err.Error(), want) {
			t.Fatalf("err = %v; want %q", err, want)
		}
	}

	checkInvalid("X")   // invalid format
	checkInvalid(`"X"`) // invalid JSON Schema

	cancel() // prevent further processing if request makes it past the format check

	checkValid := func(err error) {
		t.Helper()
		if !errors.Is(err, context.Canceled) {
			t.Fatalf("Completion: err = %v; expected context.Canceled", err)
		}
	}

	valids := []string{
		// "missing"
		``,
		`""`,
		`null`,

		// JSON
		`"json"`,
		`{"type":"object"}`,
	}
	for _, valid := range valids {
		err := s.Completion(ctx, CompletionRequest{
			Options: new(api.Options),
			Format:  []byte(valid),
		}, nil)
		checkValid(err)
	}

	err := s.Completion(ctx, CompletionRequest{
		Options: new(api.Options),
		Format:  nil, // missing format
	}, nil)
	checkValid(err)
}

func TestDynamicMoEExpertCachePass2Reclaim(t *testing.T) {
	t.Setenv("OLLAMA_MOE_CACHE", "")
	minMemory := uint64(457 * format.MebiByte)
	systemInfo := ml.SystemInfo{TotalMemory: 64 * format.GibiByte, FreeMemory: 48 * format.GibiByte}

	gpu0 := ml.DeviceInfo{
		DeviceID:    ml.DeviceID{ID: "gpu0", Library: "CUDA"},
		TotalMemory: 12 * format.GibiByte,
		FreeMemory:  3000*format.MebiByte + minMemory,
	}
	s := &ollamaServer{
		llmServer: llmServer{
			options:     api.Options{Runner: api.Runner{NumGPU: -1}},
			totalLayers: 5,
		},
		moe: true,
	}

	// Pass 1: oversized Graph (1000 MiB) leaves 1568 MiB for ExpertCache.
	memPass1 := &ml.BackendMemory{
		ExpertWeights: []uint64{1000 * format.MebiByte, 1000 * format.MebiByte, 1000 * format.MebiByte, 1000 * format.MebiByte, 0},
		CPU: ml.DeviceMemory{
			Weights: []uint64{1050 * format.MebiByte, 1050 * format.MebiByte, 1050 * format.MebiByte, 1050 * format.MebiByte, 100 * format.MebiByte},
			Cache:   make([]uint64, 5),
		},
		GPUs: []ml.DeviceMemory{{
			DeviceID: gpu0.DeviceID,
			Weights:  make([]uint64, 5),
			Cache:    make([]uint64, 5),
			Graph:    1000 * format.MebiByte,
		}},
	}
	gl1, host1, cache1, err := s.createLayout(systemInfo, []ml.DeviceInfo{gpu0}, memPass1, false, 0, nil)
	if err != nil {
		t.Fatalf("pass 1 error: %v", err)
	}
	wantPass1 := uint64(1568) * format.MebiByte
	if len(cache1) != 1 || cache1[0].Bytes != wantPass1 {
		t.Fatalf("pass 1 expertCache = %v, want %d MiB", cache1, wantPass1/format.MebiByte)
	}

	// Pass 2: Graph shrinks from 1000 MiB to 600 MiB after experts move to host RAM -> frees 400 MiB.
	memPass2 := &ml.BackendMemory{
		HostWeights:   4 * 1000 * format.MebiByte,
		ExpertWeights: memPass1.ExpertWeights,
		CPU:           ml.DeviceMemory{Weights: make([]uint64, 5), Cache: make([]uint64, 5)},
		GPUs: []ml.DeviceMemory{{
			DeviceID:    gpu0.DeviceID,
			Weights:     []uint64{50 * format.MebiByte, 50 * format.MebiByte, 50 * format.MebiByte, 50 * format.MebiByte, 100 * format.MebiByte},
			Cache:       make([]uint64, 5),
			Graph:       600 * format.MebiByte,
			ExpertCache: cache1[0].Bytes,
		}},
	}
	gl2, host2, cache2, err := s.createLayout(systemInfo, []ml.DeviceInfo{gpu0}, memPass2, false, 0, host1)
	if err != nil {
		t.Fatalf("pass 2 error: %v", err)
	}
	wantPass2 := uint64(1968) * format.MebiByte
	if len(cache2) != 1 || cache2[0].Bytes != wantPass2 {
		t.Fatalf("pass 2 expertCache = %v, want %d MiB", cache2, wantPass2/format.MebiByte)
	}

	// Verify bounded growth policy in Load().
	accept, grew := shouldAcceptLayoutUpdate(gl1.Sum(), gl2.Sum(), len(host1), len(host2), cache1[0].Bytes, cache2[0].Bytes, true, 0)
	if !accept || !grew {
		t.Fatalf("expected pass-2 slab growth (+400 MiB) to be accepted, got accept=%v grew=%v", accept, grew)
	}
	// Small jitter (< 64 MiB) must not trigger extra growth passes.
	accept, grew = shouldAcceptLayoutUpdate(5, 5, 4, 4, cache1[0].Bytes, cache1[0].Bytes+32*format.MebiByte, true, 0)
	if accept || grew {
		t.Fatalf("expected small (<64 MiB) cache growth to be rejected, got accept=%v grew=%v", accept, grew)
	}
	// Growth is strictly bounded by maxExpertCacheGrowths to guarantee convergence.
	accept, grew = shouldAcceptLayoutUpdate(5, 5, 4, 4, cache1[0].Bytes, cache2[0].Bytes, true, maxExpertCacheGrowths)
	if accept || grew {
		t.Fatalf("expected growth beyond maxExpertCacheGrowths to be rejected, got accept=%v grew=%v", accept, grew)
	}
	// Growth must not happen when the previous allocation failed.
	accept, grew = shouldAcceptLayoutUpdate(5, 5, 4, 4, cache1[0].Bytes, cache2[0].Bytes, false, 0)
	if accept || grew {
		t.Fatalf("expected growth on failed resp to be rejected, got accept=%v grew=%v", accept, grew)
	}
	// Shrinking ExpertCache is still always accepted as tighter even at growth limit.
	accept, grew = shouldAcceptLayoutUpdate(5, 5, 4, 4, cache2[0].Bytes, cache1[0].Bytes, false, maxExpertCacheGrowths)
	if !accept || grew {
		t.Fatalf("expected cache shrink to be accepted as tighter, got accept=%v grew=%v", accept, grew)
	}
}

func TestMoECacheAutoDisableOnKeplerOnly(t *testing.T) {
	minMemory := uint64(457 * format.MebiByte)
	systemInfo := ml.SystemInfo{TotalMemory: 64 * format.GibiByte, FreeMemory: 48 * format.GibiByte}

	makeGPU := func(id string, major, minor int, freeMiB uint64) ml.DeviceInfo {
		return ml.DeviceInfo{
			DeviceID:     ml.DeviceID{ID: id, Library: "CUDA"},
			ComputeMajor: major,
			ComputeMinor: minor,
			TotalMemory:  12 * format.GibiByte,
			FreeMemory:   freeMiB*format.MebiByte + minMemory,
		}
	}

	makeMem := func(gpus []ml.DeviceInfo) *ml.BackendMemory {
		gpuMems := make([]ml.DeviceMemory, len(gpus))
		for i, g := range gpus {
			gpuMems[i] = ml.DeviceMemory{
				DeviceID: g.DeviceID,
				Weights:  make([]uint64, 5),
				Cache:    make([]uint64, 5),
			}
		}
		return &ml.BackendMemory{
			ExpertWeights: []uint64{1000 * format.MebiByte, 1000 * format.MebiByte, 1000 * format.MebiByte, 1000 * format.MebiByte, 0},
			CPU: ml.DeviceMemory{
				Weights: []uint64{1050 * format.MebiByte, 1050 * format.MebiByte, 1050 * format.MebiByte, 1050 * format.MebiByte, 100 * format.MebiByte},
				Cache:   make([]uint64, 5),
			},
			GPUs: gpuMems,
		}
	}

	s := &ollamaServer{
		llmServer: llmServer{
			options:     api.Options{Runner: api.Runner{NumGPU: -1}},
			totalLayers: 5,
		},
		moe: true,
	}

	k80Pair := []ml.DeviceInfo{
		makeGPU("k80-0", 3, 7, 1500),
		makeGPU("k80-1", 3, 7, 1500),
	}

	// 1. Kepler-only rig with unset or "auto" disables dynamic GPU slab and packs static layers instead.
	for _, envVal := range []string{"", "auto"} {
		t.Setenv("OLLAMA_MOE_CACHE", envVal)
		gl, hostExperts, expertCache, err := s.createLayout(systemInfo, k80Pair, makeMem(k80Pair), false, 0, nil)
		if err != nil {
			t.Fatalf("kepler env=%q error: %v", envVal, err)
		}
		if gl.Sum() != 5 {
			t.Fatalf("kepler env=%q placed %d layers, want 5", envVal, gl.Sum())
		}
		if len(expertCache) != 0 {
			t.Fatalf("kepler env=%q allocated expertCache=%v, want empty (auto-disabled)", envVal, expertCache)
		}
		// Each K80 has 1500 MiB free - ~150 MiB base = ~1350 MiB -> keeps 1 static 1000 MiB expert layer per die (2 total), spilling only 2.
		if len(hostExperts) != 2 {
			t.Fatalf("kepler env=%q hostExperts=%v, want 2 spilled layers (2 static kept)", envVal, hostExperts)
		}
	}

	// 2. Explicit OLLAMA_MOE_CACHE=1 or MiB cap still forces the dynamic GPU slab on Kepler.
	for _, envVal := range []string{"1", "1024"} {
		t.Setenv("OLLAMA_MOE_CACHE", envVal)
		_, _, expertCache, err := s.createLayout(systemInfo, k80Pair, makeMem(k80Pair), false, 0, nil)
		if err != nil {
			t.Fatalf("kepler explicit env=%q error: %v", envVal, err)
		}
		if len(expertCache) == 0 {
			t.Fatalf("kepler explicit env=%q failed to force expertCache", envVal)
		}
	}

	// 3. Mixed Pascal + Kepler rig keeps dynamic cache enabled under auto.
	t.Setenv("OLLAMA_MOE_CACHE", "")
	mixed := []ml.DeviceInfo{
		makeGPU("p1080ti", 6, 1, 1500),
		makeGPU("k80-0", 3, 7, 1500),
	}
	_, _, mixedCache, err := s.createLayout(systemInfo, mixed, makeMem(mixed), false, 0, nil)
	if err != nil {
		t.Fatalf("mixed rig error: %v", err)
	}
	if len(mixedCache) == 0 {
		t.Fatal("expected mixed Pascal+Kepler rig to keep dynamic expertCache enabled in auto mode")
	}

	// 4. Single Pascal rig keeps dynamic cache enabled under auto.
	pascal := []ml.DeviceInfo{makeGPU("p1080ti", 6, 1, 2000)}
	_, _, pascalCache, err := s.createLayout(systemInfo, pascal, makeMem(pascal), false, 0, nil)
	if err != nil {
		t.Fatalf("pascal rig error: %v", err)
	}
	if len(pascalCache) != 1 {
		t.Fatalf("expected Pascal rig to allocate 1 expertCache entry, got %v", pascalCache)
	}
}

func TestResolveFlashAttentionAndKV(t *testing.T) {
	cuda := func(major, minor int) ml.DeviceInfo {
		return ml.DeviceInfo{DeviceID: ml.DeviceID{Library: "CUDA"}, ComputeMajor: major, ComputeMinor: minor}
	}
	makeGGML := func(kv ggml.KV) *ggml.GGML {
		t.Helper()
		tmp, err := os.CreateTemp(t.TempDir(), "test-*.gguf")
		if err != nil {
			t.Fatalf("CreateTemp: %v", err)
		}
		defer tmp.Close()
		if err := ggml.WriteGGUF(tmp, kv, nil); err != nil {
			t.Fatalf("WriteGGUF: %v", err)
		}
		if _, err := tmp.Seek(0, 0); err != nil {
			t.Fatalf("Seek: %v", err)
		}
		f, err := ggml.Decode(tmp, -1)
		if err != nil {
			t.Fatalf("Decode: %v", err)
		}
		return f
	}
	qwen35 := makeGGML(ggml.KV{
		"general.architecture": "qwen35moe",
	})
	qwen4 := makeGGML(ggml.KV{
		"general.architecture":              "qwen35moe",
		"qwen35moe.attention.indexer.top_k": uint32(16),
	})
	flint := makeGGML(ggml.KV{
		"general.architecture":          "flint",
		"flint.attention.key_length":    uint32(128),
		"flint.attention.value_length":  uint32(128),
		"flint.attention.head_count":    uint32(32),
		"flint.attention.head_count_kv": uint32(4),
	})
	gemma4 := makeGGML(ggml.KV{
		"general.architecture": "gemma4",
	})

	tests := []struct {
		name     string
		f        *ggml.GGML
		gpus     []ml.DeviceInfo
		faEnv    string
		kvEnv    string
		wantFA   bool
		wantKVCT string
	}{
		// Default f16 stays FA=false on sm_61 and sm_37.
		{"sm61_default_qwen35", qwen35, []ml.DeviceInfo{cuda(6, 1)}, "", "", false, ""},
		{"sm61_f16_qwen35", qwen35, []ml.DeviceInfo{cuda(6, 1)}, "", "f16", false, ""},
		{"sm37_default_qwen35", qwen35, []ml.DeviceInfo{cuda(3, 7)}, "", "", false, ""},
		// Explicit q8_0 unlocks FA+q8_0 on sm_61, sm_37, and mixed sm37-sm61.
		{"sm61_q8_qwen35", qwen35, []ml.DeviceInfo{cuda(6, 1)}, "", "q8_0", true, "q8_0"},
		{"sm61_q8_flint", flint, []ml.DeviceInfo{cuda(6, 1)}, "", "q8_0", true, "q8_0"},
		{"sm37_q8_flint", flint, []ml.DeviceInfo{cuda(3, 7)}, "", "q8_0", true, "q8_0"},
		{"mixed_q8_qwen35", qwen35, []ml.DeviceInfo{cuda(6, 1), cuda(3, 7)}, "", "q8_0", true, "q8_0"},
		// Explicit OLLAMA_FLASH_ATTENTION=0 opt-out is respected.
		{"sm61_q8_fa_off", qwen35, []ml.DeviceInfo{cuda(6, 1)}, "0", "q8_0", false, ""},
		// QSA (qwen4) and gemma4 safely fall back to f16 / FA=false.
		{"sm61_q8_qwen4_fallback", qwen4, []ml.DeviceInfo{cuda(6, 1)}, "", "q8_0", false, ""},
		{"sm61_q8_gemma4_fallback", gemma4, []ml.DeviceInfo{cuda(6, 1)}, "", "q8_0", false, ""},
	}

	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			t.Setenv("OLLAMA_FLASH_ATTENTION", tc.faEnv)
			t.Setenv("OLLAMA_KV_CACHE_TYPE", tc.kvEnv)
			gotFA, gotKV := resolveFlashAttentionAndKV(tc.f, tc.gpus)
			if gotFA != tc.wantFA || gotKV != tc.wantKVCT {
				t.Fatalf("resolveFlashAttentionAndKV = (%v, %q), want (%v, %q)", gotFA, gotKV, tc.wantFA, tc.wantKVCT)
			}
		})
	}
}

func TestShouldUseStreamedPrefillBatch2048(t *testing.T) {
	const gib = uint64(1 << 30)
	cuda := func(major, minor int, freeGiB uint64) ml.DeviceInfo {
		return ml.DeviceInfo{DeviceID: ml.DeviceID{Library: "CUDA"}, ComputeMajor: major, ComputeMinor: minor, FreeMemory: freeGiB * gib}
	}
	tests := []struct {
		name         string
		gpus         []ml.DeviceInfo
		modelGiB     uint64
		cacheEnabled bool
		want         bool
	}{
		{"sm61_oversized_auto", []ml.DeviceInfo{cuda(6, 1, 11)}, 21, true, true},
		{"sm86_oversized_auto", []ml.DeviceInfo{cuda(8, 6, 12)}, 21, true, true},
		{"sm61_oversized_disabled", []ml.DeviceInfo{cuda(6, 1, 11)}, 21, false, false},
		{"sm61_fullfit_stays_1024", []ml.DeviceInfo{cuda(6, 1, 11)}, 8, true, false},
		{"sm37_2die_kepler_stays_1024", []ml.DeviceInfo{cuda(3, 7, 11), cuda(3, 7, 11)}, 24, true, false},
		{"sm37_sm61_mixed_stays_1024", []ml.DeviceInfo{cuda(6, 1, 11), cuda(3, 7, 11), cuda(3, 7, 11)}, 35, true, false},
		{"empty_gpus", nil, 21, true, false},
	}
	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			if got := shouldUseStreamedPrefillBatch2048(tc.gpus, tc.modelGiB*gib, tc.cacheEnabled); got != tc.want {
				t.Fatalf("shouldUseStreamedPrefillBatch2048 = %v, want %v", got, tc.want)
			}
		})
	}
}

func TestExpertCacheBackoffAndGraphReclaim(t *testing.T) {
	if got := nextLoadBackoff(0, false); got < 0.099 || got > 0.101 {
		t.Fatalf("nextLoadBackoff(0, false) = %v, want 0.10", got)
	}
	if got := nextLoadBackoff(0, true); got < 0.039 || got > 0.041 {
		t.Fatalf("nextLoadBackoff(0, true) = %v, want 0.04", got)
	}

	const gib = uint64(format.GibiByte)
	gpu0 := ml.DeviceInfo{DeviceID: ml.DeviceID{ID: "gpu0", Library: "CUDA"}, FreeMemory: 10 * gib}
	gpu1 := ml.DeviceInfo{DeviceID: ml.DeviceID{ID: "gpu1", Library: "CUDA"}, FreeMemory: 10 * gib}

	// Single GPU: graph grew from 0.5 GiB to 1.5 GiB (+1.0 GiB = 10% of 10 GiB) -> backoff 0.16 drops to 0.06.
	prev := &ml.BackendMemory{GPUs: []ml.DeviceMemory{{DeviceID: gpu0.DeviceID, Graph: 512 * format.MebiByte}}}
	cur := &ml.BackendMemory{GPUs: []ml.DeviceMemory{{DeviceID: gpu0.DeviceID, Graph: 1536 * format.MebiByte}}}
	got := reclaimBackoffForGraphGrowth(0.16, []ml.DeviceInfo{gpu0}, prev, cur)
	if got < 0.059 || got > 0.061 {
		t.Fatalf("reclaimBackoffForGraphGrowth single-GPU = %.4f, want ~0.06", got)
	}

	// Graph growth exceeding current backoff clamps cleanly at 0 (never negative).
	if got := reclaimBackoffForGraphGrowth(0.05, []ml.DeviceInfo{gpu0}, prev, cur); got != 0 {
		t.Fatalf("reclaimBackoffForGraphGrowth clamp = %v, want 0", got)
	}

	// Multi-GPU conservative minimum: GPU0 grew +10%, GPU1 grew +0% -> must keep backoff unchanged so GPU1 never OOMs.
	prev2 := &ml.BackendMemory{GPUs: []ml.DeviceMemory{
		{DeviceID: gpu0.DeviceID, Graph: 512 * format.MebiByte},
		{DeviceID: gpu1.DeviceID, Graph: 512 * format.MebiByte},
	}}
	cur2 := &ml.BackendMemory{GPUs: []ml.DeviceMemory{
		{DeviceID: gpu0.DeviceID, Graph: 1536 * format.MebiByte},
		{DeviceID: gpu1.DeviceID, Graph: 512 * format.MebiByte},
	}}
	if got := reclaimBackoffForGraphGrowth(0.16, []ml.DeviceInfo{gpu0, gpu1}, prev2, cur2); got != 0.16 {
		t.Fatalf("reclaimBackoffForGraphGrowth multi-GPU conservative = %v, want 0.16", got)
	}

	// No reduction when graph shrank or stayed equal.
	if got := reclaimBackoffForGraphGrowth(0.12, []ml.DeviceInfo{gpu0}, cur, prev); got != 0.12 {
		t.Fatalf("reclaimBackoffForGraphGrowth shrink = %v, want 0.12", got)
	}
}

func TestHeterogeneousMoESpillPlacement(t *testing.T) {
	t.Setenv("OLLAMA_MOE_CACHE", "")
	minMemory := uint64(457 * format.MebiByte)
	systemInfo := ml.SystemInfo{TotalMemory: 64 * format.GibiByte, FreeMemory: 48 * format.GibiByte}

	// Simulate sm61-sm86: RTX 3060 (sm_86, 10 GiB free) + GTX 1080 Ti (sm_61, 9 GiB free).
	rtx3060 := ml.DeviceInfo{
		DeviceID:     ml.DeviceID{ID: "rtx3060", Library: "CUDA"},
		ComputeMajor: 8, ComputeMinor: 6,
		TotalMemory: 12 * format.GibiByte,
		FreeMemory:  10*format.GibiByte + minMemory,
	}
	ti1080 := ml.DeviceInfo{
		DeviceID:     ml.DeviceID{ID: "1080ti", Library: "CUDA"},
		ComputeMajor: 6, ComputeMinor: 1,
		TotalMemory: 11 * format.GibiByte,
		FreeMemory:  9*format.GibiByte + minMemory,
	}
	gpus := []ml.DeviceInfo{ti1080, rtx3060} // deliberately unsorted to verify BySchedulingPreference

	// 1. Oversized MoE (30 repeating layers x 550 MiB = 16.5 GiB + 500 MiB output, ~22 GiB > 19 GiB free
	// with 1 GiB graph per GPU): secondary 1080 Ti must hold static whole bottom layers with ZERO host
	// experts and ZERO ExpertCache; primary RTX 3060 must own all host-spilled layers + ExpertCache.
	const nLayers = 31
	weights := make([]uint64, nLayers)
	experts := make([]uint64, nLayers)
	for i := 0; i < nLayers-1; i++ {
		weights[i] = 750 * format.MebiByte
		experts[i] = 650 * format.MebiByte
	}
	weights[nLayers-1] = 500 * format.MebiByte
	mem := &ml.BackendMemory{
		ExpertWeights: experts,
		CPU:           ml.DeviceMemory{Weights: weights, Cache: make([]uint64, nLayers)},
		GPUs: []ml.DeviceMemory{
			{DeviceID: ti1080.DeviceID, Weights: make([]uint64, nLayers), Cache: make([]uint64, nLayers), Graph: format.GibiByte},
			{DeviceID: rtx3060.DeviceID, Weights: make([]uint64, nLayers), Cache: make([]uint64, nLayers), Graph: format.GibiByte},
		},
	}
	s := &ollamaServer{
		llmServer: llmServer{options: api.Options{Runner: api.Runner{NumGPU: -1}}, totalLayers: nLayers},
		moe:       true,
	}
	gl, hostExperts, expertCache, err := s.createLayout(systemInfo, gpus, mem, false, 0, nil)
	if err != nil {
		t.Fatalf("sm61-sm86 MoE layout error: %v", err)
	}
	if gl.Sum() != nLayers {
		t.Fatalf("placed %d layers, want %d", gl.Sum(), nLayers)
	}
	// Verify ExpertCache exists ONLY on primary rtx3060.
	if len(expertCache) != 1 || expertCache[0].DeviceID != rtx3060.DeviceID {
		t.Fatalf("expertCache = %v, want single slab on primary rtx3060 only", expertCache)
	}
	// Verify every layer on secondary 1080ti is static (not in hostExperts).
	var tiLayers, rtxLayers []int
	for _, g := range gl {
		if g.DeviceID == ti1080.DeviceID {
			tiLayers = g.Layers
		} else if g.DeviceID == rtx3060.DeviceID {
			rtxLayers = g.Layers
		}
	}
	if len(tiLayers) == 0 || len(rtxLayers) == 0 {
		t.Fatalf("expected both GPUs used: ti=%v rtx=%v", tiLayers, rtxLayers)
	}
	if rtxLayers[len(rtxLayers)-1] != nLayers-1 {
		t.Fatalf("output head not on primary rtx3060: %v", rtxLayers)
	}
	hostSet := make(map[int]bool, len(hostExperts))
	for _, l := range hostExperts {
		hostSet[l] = true
	}
	for _, l := range tiLayers {
		if hostSet[l] {
			t.Fatalf("secondary 1080ti layer %d was spilled to host RAM (hostExperts=%v)", l, hostExperts)
		}
	}

	// 2. Dense 2-die fit (e.g. qwen3.8:27b): untouched, splits across both GPUs with 0 host experts.
	denseWeights := make([]uint64, 16)
	for i := range denseWeights {
		denseWeights[i] = format.GibiByte
	}
	denseMem := &ml.BackendMemory{
		CPU: ml.DeviceMemory{Weights: denseWeights, Cache: make([]uint64, 16)},
		GPUs: []ml.DeviceMemory{
			{DeviceID: ti1080.DeviceID, Weights: make([]uint64, 16), Cache: make([]uint64, 16)},
			{DeviceID: rtx3060.DeviceID, Weights: make([]uint64, 16), Cache: make([]uint64, 16)},
		},
	}
	sDense := &ollamaServer{
		llmServer: llmServer{options: api.Options{Runner: api.Runner{NumGPU: -1}}, totalLayers: 16},
		moe:       false,
	}
	denseGL, denseHost, denseCache, err := sDense.createLayout(systemInfo, gpus, denseMem, false, 0, nil)
	if err != nil {
		t.Fatalf("dense 2-die error: %v", err)
	}
	if denseGL.Sum() != 16 || len(denseHost) != 0 || len(denseCache) != 0 {
		t.Fatalf("dense 2-die got sum=%d host=%v cache=%v, want 16/0/0", denseGL.Sum(), denseHost, denseCache)
	}

	// 3. Fallback when remaining baseLayers exceed primary GPU VRAM: returns nil so buildLayout falls back.
	tinyPrimary := rtx3060
	tinyPrimary.FreeMemory = 200 * format.MebiByte
	if got := assignHeterogeneousMoEBaseLayers(weights, weights, []ml.DeviceInfo{tinyPrimary, ti1080}); got != nil {
		t.Fatalf("expected nil fallback when baseLayers exceed primary VRAM, got %v", got)
	}
}

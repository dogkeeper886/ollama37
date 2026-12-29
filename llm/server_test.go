package llm

import (
	"context"
	"errors"
	"fmt"
	"strings"
	"testing"

	"github.com/ollama/ollama/api"
	"github.com/ollama/ollama/format"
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

			gpuLayers, _, err := s.createLayout(systemInfo, gpus, s.mem, tt.requireFull, 0, nil)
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
	gpuLayers, hostExperts, err := s.createLayout(systemInfo, []ml.DeviceInfo{gpu0}, memPass1, false, 0, nil)
	if err != nil {
		t.Fatalf("pass 1 error: %v", err)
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
	gpuLayers2, hostExperts2, err := s.createLayout(systemInfo, []ml.DeviceInfo{gpu0}, memPass2, false, 0, hostExperts)
	if err != nil {
		t.Fatalf("pass 2 error: %v", err)
	}
	if gpuLayers2.Hash() != gpuLayers.Hash() || fmt.Sprint(hostExperts2) != fmt.Sprint(wantHost) {
		t.Fatalf("pass 2 drifted: layers=%v hostExperts=%v, want layers=%v hostExperts=%v", gpuLayers2, hostExperts2, gpuLayers, wantHost)
	}

	// When full model fits in VRAM, no experts are offloaded.
	bigGPU := gpu0
	bigGPU.FreeMemory = uint64(3*format.GibiByte + minMemory)
	gpuLayersFull, hostExpertsFull, err := s.createLayout(systemInfo, []ml.DeviceInfo{bigGPU}, memPass1, false, 0, nil)
	if err != nil {
		t.Fatalf("full fit error: %v", err)
	}
	if gpuLayersFull.Sum() != 5 || len(hostExpertsFull) != 0 {
		t.Fatalf("full fit = layers %d hostExperts %v, want 5 and empty", gpuLayersFull.Sum(), hostExpertsFull)
	}

	// Explicit num_gpu disables selective expert offload.
	sExplicit := makeServer(2)
	_, hostExplicit, err := sExplicit.createLayout(systemInfo, []ml.DeviceInfo{gpu0}, memPass1, false, 0, nil)
	if err != nil {
		t.Fatalf("explicit num_gpu error: %v", err)
	}
	if len(hostExplicit) != 0 {
		t.Fatalf("explicit num_gpu hostExperts = %v, want empty", hostExplicit)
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

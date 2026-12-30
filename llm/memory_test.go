package llm

import (
	"bytes"
	"fmt"
	"os"
	"testing"

	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"

	"github.com/ollama/ollama/api"
	"github.com/ollama/ollama/format"
	"github.com/ollama/ollama/fs/ggml"
	"github.com/ollama/ollama/ml"
)

func TestEstimateGPULayers(t *testing.T) {
	t.Setenv("OLLAMA_DEBUG", "1")
	t.Setenv("OLLAMA_KV_CACHE_TYPE", "") // Ensure default f16
	t.Setenv("OLLAMA_CONTEXT_LENGTH", "2048")
	// The fork scales graph estimates for K80 headroom (#352, default 2.5x).
	// The GPU budgets below are upstream's raw graph sizes; this test came from
	// upstream (6fd04ca9), which deleted it with llm/memory.go in f560bd07.
	t.Setenv("OLLAMA_GRAPH_SAFETY_MULTIPLIER", "1")

	modelName := "dummy"
	f, err := os.CreateTemp(t.TempDir(), modelName)
	require.NoError(t, err)
	defer f.Close()
	inputLayerCount := 5

	tensors := []*ggml.Tensor{
		{Name: "blk.0.attn.weight", Kind: uint32(0), Offset: uint64(0), Shape: []uint64{1, 1, 1, 1}, WriterTo: bytes.NewReader(make([]byte, 32))},
		{Name: "blk.1.attn.weight", Kind: uint32(0), Offset: uint64(0), Shape: []uint64{1, 1, 1, 1}, WriterTo: bytes.NewReader(make([]byte, 32))},
		{Name: "blk.2.attn.weight", Kind: uint32(0), Offset: uint64(0), Shape: []uint64{1, 1, 1, 1}, WriterTo: bytes.NewReader(make([]byte, 32))},
		{Name: "blk.3.attn.weight", Kind: uint32(0), Offset: uint64(0), Shape: []uint64{1, 1, 1, 1}, WriterTo: bytes.NewReader(make([]byte, 32))},
		{Name: "blk.4.attn.weight", Kind: uint32(0), Offset: uint64(0), Shape: []uint64{1, 1, 1, 1}, WriterTo: bytes.NewReader(make([]byte, 32))},
		{Name: "output.weight", Kind: uint32(0), Offset: uint64(0), Shape: []uint64{1, 1, 1, 1}, WriterTo: bytes.NewReader(make([]byte, 32))},
	}
	assert.Len(t, tensors, inputLayerCount+1)
	err = ggml.WriteGGUF(f, ggml.KV{
		"general.architecture":          "llama",
		"llama.context_length":          uint32(32),
		"llama.embedding_length":        uint32(4096),
		"llama.block_count":             uint32(inputLayerCount),
		"llama.attention.head_count":    uint32(32),
		"llama.attention.head_count_kv": uint32(32),
		"tokenizer.ggml.tokens":         []string{" "},
		"tokenizer.ggml.scores":         []float32{0},
		"tokenizer.ggml.token_type":     []int32{0},
	}, tensors)
	require.NoError(t, err)

	ggml, err := LoadModel(f.Name(), 0)
	if err != nil {
		t.Fatal(err)
	}

	// Simple CPU scenario
	gpus := []ml.DeviceInfo{}
	projectors := []string{}
	opts := api.DefaultOptions()
	t.Run("cpu", func(t *testing.T) {
		estimate := estimateGPULayers(gpus, ggml, projectors, opts, 1)
		assert.Equal(t, 0, estimate.Layers)
		assert.Equal(t, uint64(0), estimate.Graph)
	})

	// derived from the dummy ggml file above
	graphPartialOffload := uint64(202377216)
	graphFullOffload := uint64(171968512)
	layerSize := uint64(33554436)
	projectorSize := uint64(0)
	memoryLayerOutput := uint64(4)

	// Dual CUDA scenario with asymmetry
	gpuMinimumMemory := uint64(457 * format.MebiByte)
	gpus = []ml.DeviceInfo{
		{
			DeviceID: ml.DeviceID{
				Library: "CUDA",
			},
		},
		{
			DeviceID: ml.DeviceID{
				Library: "CUDA",
			},
		},
	}
	// Nested array: GPU0 layer space, GPU1 layer space, expected gpu0, expected gpu1
	for i, s := range []struct {
		layer0, layer1   uint64
		expect0, expect1 int
	}{
		{1, 1, 1, 1},
		{2, 1, 2, 1},
		{2, 2, 2, 2},
		{1, 2, 1, 2},
		{3, 3, 3, 3},
		{4, 4, 3, 3},
		{6, 6, 3, 3},
		{0, 3, 0, 3},
	} {
		t.Run(fmt.Sprintf("%v", s), func(t *testing.T) {
			gpus[0].FreeMemory = 0
			gpus[1].FreeMemory = 0
			gpus[0].FreeMemory += projectorSize
			if s.layer0 > 0 {
				gpus[0].FreeMemory += memoryLayerOutput
			} else {
				gpus[1].FreeMemory += memoryLayerOutput
			}
			gpus[0].FreeMemory += gpuMinimumMemory + layerSize + s.layer0*layerSize + 1
			gpus[1].FreeMemory += gpuMinimumMemory + layerSize + s.layer1*layerSize + 1
			gpus[0].FreeMemory += max(graphFullOffload, graphPartialOffload)
			gpus[1].FreeMemory += max(graphFullOffload, graphPartialOffload)
			estimate := estimateGPULayers(gpus, ggml, projectors, opts, 1)
			assert.Equal(t, s.expect0+s.expect1, estimate.Layers, "scenario %d: %v", i, s)
			assert.Equal(t, []int{s.expect0, s.expect1}, estimate.TensorSplit, "scenario %d: %v", i, s)
			var layerSums uint64
			for _, b := range estimate.GPUSizes {
				layerSums += b
			}
			if estimate.Layers < inputLayerCount+1 {
				assert.Less(t, estimate.VRAMSize, estimate.TotalSize, "scenario %d: %v %+v", i, s, estimate)
				assert.Equal(t, estimate.VRAMSize, layerSums, "scenario %d: %v %+v", i, s, estimate)
			} else {
				assert.Equal(t, estimate.VRAMSize, estimate.TotalSize, "scenario %d: %v %+v", i, s, estimate)
				assert.Equal(t, estimate.TotalSize, layerSums, "scenario %d: %v %+v", i, s, estimate)
			}
		})
	}
}

func TestPickBestFitByLibraryHeterogeneous(t *testing.T) {
	t.Setenv("OLLAMA_KV_CACHE_TYPE", "")
	t.Setenv("OLLAMA_CONTEXT_LENGTH", "2048")
	t.Setenv("OLLAMA_GRAPH_SAFETY_MULTIPLIER", "1")
	t.Setenv("OLLAMA_SCHED_SPREAD", "0")

	f, err := os.CreateTemp(t.TempDir(), "hetero-*.gguf")
	require.NoError(t, err)
	defer f.Close()

	// 8 layers; each layer has a ~512 MiB weight tensor so the model needs ~4.5 GiB total.
	const layers = 8
	tensors := make([]*ggml.Tensor, 0, layers+1)
	for i := range layers {
		tensors = append(tensors, &ggml.Tensor{
			Name:     fmt.Sprintf("blk.%d.attn.weight", i),
			Kind:     uint32(0), // F32
			Offset:   uint64(i) * 32,
			Shape:    []uint64{134217728, 1, 1, 1}, // 512 MiB
			WriterTo: bytes.NewReader(make([]byte, 32)),
		})
	}
	tensors = append(tensors, &ggml.Tensor{
		Name:     "output.weight",
		Kind:     uint32(0),
		Offset:   uint64(layers) * 32,
		Shape:    []uint64{1, 1, 1, 1},
		WriterTo: bytes.NewReader(make([]byte, 32)),
	})
	err = ggml.WriteGGUF(f, ggml.KV{
		"general.architecture":          "llama",
		"llama.context_length":          uint32(2048),
		"llama.embedding_length":        uint32(4096),
		"llama.block_count":             uint32(layers),
		"llama.attention.head_count":    uint32(32),
		"llama.attention.head_count_kv": uint32(8),
		"tokenizer.ggml.tokens":         []string{" "},
		"tokenizer.ggml.scores":         []float32{0},
		"tokenizer.ggml.token_type":     []int32{0},
	}, tensors)
	require.NoError(t, err)

	model, err := LoadModel(f.Name(), 0)
	require.NoError(t, err)
	opts := api.DefaultOptions()

	makeGPU := func(id string, major, minor int, freeMiB uint64) ml.DeviceInfo {
		return ml.DeviceInfo{
			DeviceID:     ml.DeviceID{Library: "CUDA", ID: id},
			ComputeMajor: major,
			ComputeMinor: minor,
			TotalMemory:  freeMiB * format.MebiByte,
			FreeMemory:   freeMiB * format.MebiByte,
		}
	}

	t.Run("mixed sm61 and 2x sm37 single-GPU fit prefers faster sm61 despite lower VRAM", func(t *testing.T) {
		// K80 dies report 11441 MiB free vs 1080 Ti 11170 MiB; legacy runner must still pick sm61 (#792).
		gpus := []ml.DeviceInfo{
			makeGPU("k80-0", 3, 7, 11441),
			makeGPU("k80-1", 3, 7, 11441),
			makeGPU("1080ti", 6, 1, 11170),
		}
		got := pickBestFullFitByLibrary(model, f.Name(), nil, nil, opts, gpus, 1)
		require.Len(t, got, 1)
		assert.Equal(t, "1080ti", got[0].ID)
	})

	t.Run("mixed fast small GPU falls back to single larger slower GPU before splitting", func(t *testing.T) {
		gpus := []ml.DeviceInfo{
			makeGPU("fast-small", 6, 1, 2048),
			makeGPU("k80-0", 3, 7, 11441),
		}
		got := pickBestFullFitByLibrary(model, f.Name(), nil, nil, opts, gpus, 1)
		require.Len(t, got, 1)
		assert.Equal(t, "k80-0", got[0].ID)
	})

	t.Run("mixed multi-GPU spillover orders faster GPU first", func(t *testing.T) {
		gpus := []ml.DeviceInfo{
			makeGPU("k80-0", 3, 7, 4200),
			makeGPU("k80-1", 3, 7, 4200),
			makeGPU("1080ti", 6, 1, 4000),
		}
		got := pickBestFullFitByLibrary(model, f.Name(), nil, nil, opts, gpus, 1)
		require.Len(t, got, 2)
		assert.Equal(t, "1080ti", got[0].ID)
		assert.Equal(t, "k80-0", got[1].ID)
	})

	t.Run("partial fit orders faster GPU first", func(t *testing.T) {
		gpus := []ml.DeviceInfo{
			makeGPU("k80-0", 3, 7, 2500),
			makeGPU("1080ti", 6, 1, 2200),
		}
		got := pickBestPartialFitByLibrary(model, nil, nil, opts, gpus, 1)
		require.Len(t, got, 2)
		assert.Equal(t, "1080ti", got[0].ID)
		assert.Equal(t, "k80-0", got[1].ID)
	})

	t.Run("homogeneous 2x sm37 remains ordered by descending free VRAM", func(t *testing.T) {
		gpus := []ml.DeviceInfo{
			makeGPU("k80-0", 3, 7, 10800),
			makeGPU("k80-1", 3, 7, 11441),
		}
		got := pickBestFullFitByLibrary(model, f.Name(), nil, nil, opts, gpus, 1)
		require.Len(t, got, 1)
		assert.Equal(t, "k80-1", got[0].ID)
	})
}

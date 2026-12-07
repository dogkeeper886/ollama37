package llm

import (
	"testing"

	"github.com/ollama/ollama/format"
	"github.com/ollama/ollama/ml"
)

// A model with every layer on the GPUs reports its input weights as offloaded, but not the weights it keeps
// in system memory for good, as qwen4 does with its n-gram table.
func TestHostWeightsStayOutOfVRAM(t *testing.T) {
	s := &ollamaServer{mem: &ml.BackendMemory{
		InputWeights: 1 * format.GibiByte,
		HostWeights:  13 * format.GibiByte,
		CPU:          ml.DeviceMemory{Weights: make([]uint64, 2), Cache: make([]uint64, 2), Graph: 4 * format.MebiByte},
		GPUs: []ml.DeviceMemory{{
			Weights: []uint64{10 * format.GibiByte, 10 * format.GibiByte},
			Cache:   []uint64{1 * format.GibiByte, 0},
		}},
	}}

	gpu := uint64(21 * format.GibiByte)
	if got, want := s.VRAMSize(), gpu+1*format.GibiByte+4*format.MebiByte; got != want {
		t.Errorf("VRAMSize = %s, want %s: the GPUs plus the input weights and the CPU graph",
			format.HumanBytes2(got), format.HumanBytes2(want))
	}
	if got, want := s.TotalSize(), gpu+14*format.GibiByte+4*format.MebiByte; got != want {
		t.Errorf("TotalSize = %s, want %s", format.HumanBytes2(got), format.HumanBytes2(want))
	}
}

package ollamarunner

import (
	"os"
	"slices"
	"sync"
	"testing"

	"github.com/ollama/ollama/fs"
	fsggml "github.com/ollama/ollama/fs/ggml"
	"github.com/ollama/ollama/kvcache"
	"github.com/ollama/ollama/ml"
	_ "github.com/ollama/ollama/ml/backend/ggml"
	"github.com/ollama/ollama/model"
	"github.com/ollama/ollama/model/input"
)

// batchModel computes nothing; its cache decides which batches it accepts.
type batchModel struct {
	model.Base
}

func (m *batchModel) Forward(ctx ml.Context, batch input.Batch) (ml.Tensor, error) {
	return ctx.Input().FromFloats([]float32{0}, 1), nil
}

// testCache620 is the cache the next batchModel gets.
var testCache620 kvcache.Cache

func init() {
	model.Register("test620", func(fs.Config) (model.Model, error) {
		m := &batchModel{}
		m.Cache = testCache620
		return m, nil
	})
}

// TestForwardBatchRecurrent covers #620: a recurrent cache takes only equal-length
// sequences in a batch, so a request that decodes and one that prefills take turns.
func TestForwardBatchRecurrent(t *testing.T) {
	f, err := os.CreateTemp(t.TempDir(), "*.bin")
	if err != nil {
		t.Fatal(err)
	}
	defer f.Close()
	if err := fsggml.WriteGGUF(f, fsggml.KV{"general.architecture": "test620"}, nil); err != nil {
		t.Fatal(err)
	}
	for _, tc := range []struct {
		name  string
		cache kvcache.Cache
		want  [][]int // the sequence of each input, batch by batch
	}{
		{"recurrent", kvcache.NewRecurrentCache(kvcache.RecurrentConfig{}), [][]int{{0}, {1, 1, 1, 1}, {1, 1}}},
		{"causal", kvcache.NewCausalCache(nil), [][]int{{0, 1, 1, 1}, {1, 1, 1}}},
	} {
		t.Run(tc.name, func(t *testing.T) {
			testCache620 = tc.cache
			m, err := model.New(f.Name(), ml.BackendParams{AllocMemory: true})
			if err != nil {
				t.Fatal(err)
			}
			defer m.Backend().Close()
			tc.cache.Init(m.Backend(), ml.DTypeF16, 2, 32, 4)
			defer tc.cache.Close()
			s := &Server{model: m, batchSize: 4, cache: &InputCache{enabled: true, numCtx: 32, cache: tc.cache}}
			s.cond = sync.NewCond(&s.mu)
			tokens := func(n int) (in []*input.Input) {
				for i := range n {
					in = append(in, &input.Input{Token: int32(i)})
				}
				return in
			}
			s.seqs = []*Sequence{ // one decodes, one prefills six tokens
				{cache: &InputCacheSlot{Id: 0}, inputs: tokens(1), numPredicted: 1},
				{cache: &InputCacheSlot{Id: 1}, inputs: tokens(6)},
			}

			for i, want := range tc.want {
				batch, err := s.forwardBatch(batchState{})
				if err != nil {
					t.Fatalf("batch %d: %v", i, err)
				}
				if !slices.Equal(batch.batch.Sequences, want) {
					t.Fatalf("batch %d holds sequences %v, want %v", i, batch.batch.Sequences, want)
				}
				batch.ctx.Close()
				for _, seq := range s.seqs { // as computeBatch does
					seq.cache.Inputs = append(seq.cache.Inputs, seq.pendingInputs...)
					seq.pendingInputs = nil
				}
			}
		})
	}
}

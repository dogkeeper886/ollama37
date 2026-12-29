package gemma4

import (
	"errors"
	"math"

	"github.com/ollama/ollama/fs"
	"github.com/ollama/ollama/kvcache"
	"github.com/ollama/ollama/ml"
	"github.com/ollama/ollama/ml/nn"
)

// Draft is Gemma 4's MTP drafter, "gemma4-assistant" (#461), merged into the model file under draft.*. From a
// token and the target's final-norm hidden state at the position before it, it predicts the next token and the
// hidden state for the next draft. Its layers have queries only: they attend to the target's cache, the sliding
// layers to the target's second-to-last layer and the full layer to its last, as llama.cpp's
// llama_kv_cache_iswa share callback maps them.
type Draft struct {
	PreProj     *nn.Linear  `gguf:"nextn.pre_projection"`
	PostProj    *nn.Linear  `gguf:"nextn.post_projection"`
	Layers      []TextLayer `gguf:"blk"`
	OutputNorm  *nn.RMSNorm `gguf:"output_norm"`
	Output      *nn.Linear  `gguf:"token_embd"` // tied: the drafter's embedding table is its output head
	RopeFactors ml.Tensor   `gguf:"rope_freqs.weight"`

	TextOptions
}

func newDraft(c fs.Config) *Draft {
	n := int(c.Uint("draft.block_count"))
	if n == 0 {
		return nil
	}
	pattern := c.Bools("draft.attention.sliding_window_pattern")
	kvHeads := c.Ints("draft.attention.head_count_kv")
	var numKVHeads, numGlobalKVHeads int
	if len(kvHeads) == 0 {
		h := int(c.Uint("draft.attention.head_count_kv"))
		numKVHeads, numGlobalKVHeads = h, h
	} else {
		for i, h := range kvHeads {
			if i < len(pattern) && pattern[i] {
				numKVHeads = int(h)
			} else {
				numGlobalKVHeads = int(h)
			}
		}
	}
	return &Draft{
		Layers: make([]TextLayer, n),
		TextOptions: TextOptions{
			hiddenSize:           int(c.Uint("draft.embedding_length")),
			numHeads:             int(c.Uint("draft.attention.head_count")),
			numKVHeads:           numKVHeads,
			numGlobalKVHeads:     numGlobalKVHeads,
			headDim:              int(c.Uint("draft.attention.key_length_swa", 256)),
			globalHeadDim:        int(c.Uint("draft.attention.key_length", 512)),
			hiddenLayers:         n,
			eps:                  c.Float("draft.attention.layer_norm_rms_epsilon", 1e-06),
			ropeBase:             c.Float("draft.rope.freq_base", 1000000.0),
			ropeLocalBase:        c.Float("draft.rope.freq_base_swa", 10000.0),
			partialRotaryDims:    int(c.Uint("draft.rope.dimension_count", 512)),
			slidingWindowPattern: pattern,
		},
	}
}

// Forward runs one drafter step on the target's token embedding and hidden state h; positions are the queries'.
func (d *Draft) Forward(ctx ml.Context, target *TextModel, tokens, h, positions ml.Tensor, cache *kvcache.WrapperCache) (logits, hNext ml.Tensor) {
	x := target.TokenEmbedding.Forward(ctx, tokens)
	x = x.Scale(ctx, math.Sqrt(float64(target.hiddenSize)))
	cur := d.PreProj.Forward(ctx, x.Concat(ctx, h, 0))

	last := len(target.Layers) - 1
	for i := range d.Layers {
		donor, cacheType := last, cacheTypeCausal
		if d.isLocal(i) {
			donor, cacheType = last-1, cacheTypeSWA
		}
		if mapped, ok := target.kvDonorMap[donor]; ok {
			donor = mapped
		}
		cache.SetLayer(donor)
		cache.SetLayerType(cacheType)
		cur = d.Layers[i].Forward(ctx, i, cur, positions, nil, nil, cache, true, &d.TextOptions)
	}

	cur = d.OutputNorm.Forward(ctx, cur, d.eps)
	return d.Output.Forward(ctx, cur), d.PostProj.Forward(ctx, cur)
}

// DraftReady reports whether the model file carries a drafter (#461).
func (m *Model) DraftReady() bool {
	return m.Draft != nil && m.Draft.PreProj != nil && m.Draft.PreProj.Weight != nil
}

// LastHidden returns the final-norm hidden states of the last Forward, one column per output (#461).
func (m *Model) LastHidden() ml.Tensor {
	return m.lastHidden
}

// DraftStep builds one drafter step for seq: token at pos, after the target's hidden state h at pos-1 (#461).
func (m *Model) DraftStep(ctx ml.Context, seq int, token, pos int32, h []float32) (logits, hNext ml.Tensor, err error) {
	if !m.DraftReady() {
		return nil, nil, errors.New("gemma4: the model file carries no drafter")
	}
	wc, ok := m.Cache.(*kvcache.WrapperCache)
	if !ok {
		return nil, nil, errors.New("gemma4: drafting needs the wrapper cache")
	}
	if err := wc.StartRead(ctx, seq, []int32{pos}); err != nil {
		return nil, nil, err
	}
	tokens := ctx.Input().FromInts([]int32{token}, 1)
	hidden := ctx.Input().FromFloats(h, len(h), 1)
	positions := ctx.Input().FromInts([]int32{pos}, 1)
	logits, hNext = m.Draft.Forward(ctx, m.TextModel, tokens, hidden, positions, wc)
	return logits, hNext, nil
}

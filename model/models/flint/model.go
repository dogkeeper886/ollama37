// Package flint implements Recursive's Flint, a mixture-of-experts model for coding agents.
//
// Ported from llama.cpp v1.1.1 (src/models/flint.cpp). Each layer has grouped-query attention
// with per-head QK RMS norm and attention sinks. The sliding-window layers use RoPE and the
// full-attention layers use none. The first leading_dense_block_count layers run a dense FFN;
// the rest route each token to expert_used_count experts with a sigmoid router and add a
// shared-expert FFN.
package flint

import (
	"fmt"
	"math"
	"strings"

	"github.com/ollama/ollama/fs"
	"github.com/ollama/ollama/kvcache"
	"github.com/ollama/ollama/ml"
	"github.com/ollama/ollama/ml/nn"
	"github.com/ollama/ollama/ml/nn/fast"
	"github.com/ollama/ollama/ml/nn/rope"
	"github.com/ollama/ollama/model"
	"github.com/ollama/ollama/model/input"
)

// expertGatingSigmoid is llama.cpp's LLAMA_EXPERT_GATING_FUNC_TYPE_SIGMOID.
const expertGatingSigmoid = 2

type Options struct {
	hiddenSize, numHeads, numKVHeads, headDim int
	numExperts, numExpertsUsed                int

	eps, ropeBase      float32
	expertWeightsNorm  bool
	expertWeightsScale float32

	// slidingWindow and rope hold llama.cpp's sliding_window_pattern and rope_pattern, per layer.
	slidingWindow, rope []bool
}

func (o *Options) applyRoPE(ctx ml.Context, layer int, states, positions ml.Tensor) ml.Tensor {
	if !o.rope[layer] {
		return states
	}
	return fast.RoPE(ctx, states, positions, o.headDim, o.ropeBase, 1, rope.WithTypeNeoX())
}

type Attention struct {
	Query     *nn.Linear  `gguf:"attn_q"`
	QueryNorm *nn.RMSNorm `gguf:"attn_q_norm"`
	Key       *nn.Linear  `gguf:"attn_k"`
	KeyNorm   *nn.RMSNorm `gguf:"attn_k_norm"`
	Value     *nn.Linear  `gguf:"attn_v"`
	Output    *nn.Linear  `gguf:"attn_output"`
	Sinks     ml.Tensor   `gguf:"attn_sinks,alt:attn_sinks.weight"`
}

func (sa *Attention) Forward(ctx ml.Context, layer int, hiddenStates, positions ml.Tensor, cache kvcache.Cache, opts *Options) ml.Tensor {
	batchSize := hiddenStates.Dim(1)

	query := sa.Query.Forward(ctx, hiddenStates).Reshape(ctx, opts.headDim, opts.numHeads, batchSize)
	key := sa.Key.Forward(ctx, hiddenStates).Reshape(ctx, opts.headDim, opts.numKVHeads, batchSize)
	value := sa.Value.Forward(ctx, hiddenStates).Reshape(ctx, opts.headDim, opts.numKVHeads, batchSize)

	query = sa.QueryNorm.Forward(ctx, query, opts.eps)
	key = sa.KeyNorm.Forward(ctx, key, opts.eps)

	query = opts.applyRoPE(ctx, layer, query, positions)
	key = opts.applyRoPE(ctx, layer, key, positions)

	attention := nn.AttentionWithSinks(ctx, query, key, value, sa.Sinks, 1/math.Sqrt(float64(opts.headDim)), cache)
	attention = attention.Reshape(ctx, attention.Dim(0)*attention.Dim(1), batchSize)
	return sa.Output.Forward(ctx, attention)
}

type MLP interface {
	Forward(ml.Context, ml.Tensor, *Options) ml.Tensor
}

type dense struct {
	Gate *nn.Linear `gguf:"ffn_gate"`
	Up   *nn.Linear `gguf:"ffn_up"`
	Down *nn.Linear `gguf:"ffn_down"`
}

func (mlp *dense) Forward(ctx ml.Context, hiddenStates ml.Tensor, _ *Options) ml.Tensor {
	hiddenStates = mlp.Gate.Forward(ctx, hiddenStates).SILU(ctx, mlp.Up.Forward(ctx, hiddenStates))
	return mlp.Down.Forward(ctx, hiddenStates)
}

type sparse struct {
	Router       *nn.Linear      `gguf:"ffn_gate_inp"`
	ExpProbsBias ml.Tensor       `gguf:"exp_probs_b.bias,alt:exp_probs_b"`
	Gate         *nn.LinearBatch `gguf:"ffn_gate_exps"`
	Up           *nn.LinearBatch `gguf:"ffn_up_exps"`
	Down         *nn.LinearBatch `gguf:"ffn_down_exps"`
	SharedExpert *dense          `gguf:",suf:_shexp"`
}

func (mlp *sparse) Forward(ctx ml.Context, hiddenStates ml.Tensor, opts *Options) ml.Tensor {
	numTokens := hiddenStates.Dim(1)

	// llama.cpp's build_moe_ffn with sigmoid gating: the bias, when present, moves the choice of
	// experts but not their weights.
	scores := mlp.Router.Forward(ctx, hiddenStates).Sigmoid(ctx)
	selection := scores
	if mlp.ExpProbsBias != nil {
		selection = selection.Add(ctx, mlp.ExpProbsBias)
	}
	selectedExperts := selection.TopK(ctx, opts.numExpertsUsed)
	routingWeights := scores.Reshape(ctx, 1, opts.numExperts, numTokens).Rows(ctx, selectedExperts)
	if opts.expertWeightsNorm {
		routingWeights = routingWeights.Reshape(ctx, opts.numExpertsUsed, numTokens)
		routingWeights = routingWeights.Div(ctx, routingWeights.SumRows(ctx))
		routingWeights = routingWeights.Reshape(ctx, 1, opts.numExpertsUsed, numTokens)
	}
	if opts.expertWeightsScale != 1 {
		routingWeights = routingWeights.Scale(ctx, float64(opts.expertWeightsScale))
	}
	// The routing ops enter the graph before the experts, in the order ggml fuses into one top-k MoE launch (#628).
	ctx.Forward(routingWeights)

	// Schedule the independent shared-expert MLP right after routing so #787 can overlap
	// missed routed-expert H2D transfers on the CUDA copy stream with SharedExpert compute.
	sharedOut := mlp.SharedExpert.Forward(ctx, hiddenStates, opts)
	ctx.Forward(sharedOut)

	hiddenStates3D := hiddenStates.Reshape(ctx, hiddenStates.Dim(0), 1, numTokens)
	experts := mlp.Gate.Forward(ctx, hiddenStates3D, selectedExperts).SILU(ctx, mlp.Up.Forward(ctx, hiddenStates3D, selectedExperts))
	experts = mlp.Down.Forward(ctx, experts, selectedExperts)
	experts = experts.Mul(ctx, routingWeights)

	// Sum over experts. The views enter the graph ahead of the adds, so ggml fuses the adds into one launch (#628).
	views := make([]ml.Tensor, opts.numExpertsUsed)
	for i := range views {
		views[i] = experts.View(ctx, i*experts.Stride(1), experts.Dim(0), experts.Stride(2), experts.Dim(2))
	}
	ctx.Forward(views...)
	moeOut := views[0]
	for _, view := range views[1:] {
		moeOut = moeOut.Add(ctx, view)
	}

	return moeOut.Add(ctx, sharedOut)
}

type Layer struct {
	AttentionNorm *nn.RMSNorm `gguf:"attn_norm"`
	Attention     *Attention
	MLPNorm       *nn.RMSNorm `gguf:"ffn_norm"`
	MLP           MLP
}

func (l *Layer) Forward(ctx ml.Context, layer int, hiddenStates, positions, outputs ml.Tensor, cache kvcache.Cache, opts *Options) ml.Tensor {
	residual := hiddenStates
	hiddenStates = l.AttentionNorm.Forward(ctx, hiddenStates, opts.eps)
	hiddenStates = l.Attention.Forward(ctx, layer, hiddenStates, positions, cache, opts)

	if outputs != nil {
		hiddenStates = hiddenStates.Rows(ctx, outputs)
		residual = residual.Rows(ctx, outputs)
	}

	hiddenStates = hiddenStates.Add(ctx, residual)
	residual = hiddenStates

	hiddenStates = l.MLPNorm.Forward(ctx, hiddenStates, opts.eps)
	hiddenStates = l.MLP.Forward(ctx, hiddenStates, opts)
	return hiddenStates.Add(ctx, residual)
}

type Model struct {
	model.Base
	model.BytePairEncoding

	TokenEmbedding *nn.Embedding `gguf:"token_embd"`
	Layers         []Layer       `gguf:"blk"`
	OutputNorm     *nn.RMSNorm   `gguf:"output_norm"`
	Output         *nn.Linear    `gguf:"output,alt:token_embd"`

	*Options
}

func (m *Model) Forward(ctx ml.Context, batch input.Batch) (ml.Tensor, error) {
	positions := ctx.Input().FromInts(batch.Positions, len(batch.Positions))
	hiddenStates := m.TokenEmbedding.Forward(ctx, batch.Inputs)

	for i, layer := range m.Layers {
		m.Cache.SetLayer(i)
		if c, ok := m.Cache.(*kvcache.WrapperCache); ok {
			if m.slidingWindow[i] {
				c.SetLayerType(0)
			} else {
				c.SetLayerType(1)
			}
		}

		var outputs ml.Tensor
		if i == len(m.Layers)-1 {
			outputs = batch.Outputs
		}

		hiddenStates = layer.Forward(ctx, i, hiddenStates, positions, outputs, m.Cache, m.Options)
	}

	hiddenStates = m.OutputNorm.Forward(ctx, hiddenStates, m.eps)
	return m.Output.Forward(ctx, hiddenStates), nil
}

func (m *Model) Shift(ctx ml.Context, layer int, key, shift ml.Tensor) (ml.Tensor, error) {
	return m.applyRoPE(ctx, layer, key, shift), nil
}

func New(c fs.Config) (model.Model, error) {
	if gating := c.Uint("expert_gating_func"); gating != expertGatingSigmoid {
		return nil, fmt.Errorf("flint: expert_gating_func %d is not supported, only sigmoid (%d)", gating, expertGatingSigmoid)
	}

	numLayers := int(c.Uint("block_count"))
	layers := make([]Layer, numLayers)
	for i := range layers {
		if i < int(c.Uint("leading_dense_block_count")) {
			layers[i].MLP = &dense{}
		} else {
			layers[i].MLP = &sparse{}
		}
	}

	// llama.cpp also ends a turn at <|user|> and <|observation|>.
	tokens := c.Strings("tokenizer.ggml.tokens")
	eos := []int32{int32(c.Uint("tokenizer.ggml.eos_token_id"))}
	for i, token := range tokens {
		if token == "<|user|>" || token == "<|observation|>" {
			eos = append(eos, int32(i))
		}
	}

	m := Model{
		BytePairEncoding: model.NewBytePairEncoding(
			&model.Vocabulary{
				Values: tokens,
				Types:  c.Ints("tokenizer.ggml.token_type"),
				Merges: c.Strings("tokenizer.ggml.merges"),
				AddBOS: c.Bool("tokenizer.ggml.add_bos_token", false),
				BOS:    []int32{int32(c.Uint("tokenizer.ggml.bos_token_id"))},
				AddEOS: c.Bool("tokenizer.ggml.add_eos_token", false),
				EOS:    eos,
			},
			// llama.cpp's LLAMA_VOCAB_PRE_TYPE_FLINT, applied in order.
			`\p{N}{1,3}`,
			`[一-龥぀-ゟ゠-ヿ]+`,
			strings.Join([]string{
				`[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]*[\p{Ll}\p{Lm}\p{Lo}\p{M}]+(?:'[sS]|'[tT]|'[rR][eE]|'[vV][eE]|'[mM]|'[lL][lL]|'[dD])?`,
				`[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]+[\p{Ll}\p{Lm}\p{Lo}\p{M}]*(?:'[sS]|'[tT]|'[rR][eE]|'[vV][eE]|'[mM]|'[lL][lL]|'[dD])?`,
				` ?[\p{P}\p{S}]+[\r\n]*`,
				`\s*[\r\n]+`,
				`\s+(?!\S)`,
				`\s+`,
			}, "|"),
		),
		Layers: layers,
		Options: &Options{
			hiddenSize:         int(c.Uint("embedding_length")),
			numHeads:           int(c.Uint("attention.head_count")),
			numKVHeads:         int(c.Uint("attention.head_count_kv")),
			headDim:            int(c.Uint("attention.key_length")),
			numExperts:         int(c.Uint("expert_count")),
			numExpertsUsed:     int(c.Uint("expert_used_count")),
			eps:                c.Float("attention.layer_norm_rms_epsilon"),
			ropeBase:           c.Float("rope.freq_base"),
			expertWeightsNorm:  c.Bool("expert_weights_norm", false),
			expertWeightsScale: c.Float("expert_weights_scale", 1),
			slidingWindow:      c.Bools("attention.sliding_window_pattern"),
			rope:               c.Bools("attention.rope_pattern"),
		},
	}

	if len(m.slidingWindow) != numLayers || len(m.rope) != numLayers {
		return nil, fmt.Errorf("flint: sliding_window_pattern has %d layers and rope_pattern %d, want %d",
			len(m.slidingWindow), len(m.rope), numLayers)
	}

	// llama.cpp masks a key at p1-p0 >= sliding_window; the cache masks at p1-p0 > its window,
	// so the window is one less to cover the same sliding_window keys.
	m.Cache = kvcache.NewWrapperCache(
		kvcache.NewSWAMemCache(int32(c.Uint("attention.sliding_window"))-1, 4096, m.Shift),
		kvcache.NewCausalCache(m.Shift),
	)
	return &m, nil
}

func init() {
	model.Register("flint", New)
}

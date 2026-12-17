// Package k2horizon implements the K2-Horizon architecture (IFM), ported from
// llama.cpp's src/models/k2-horizon.cpp (b12973).
package k2horizon

import (
	"cmp"
	"math"
	"slices"

	"github.com/ollama/ollama/fs"
	"github.com/ollama/ollama/kvcache"
	"github.com/ollama/ollama/ml"
	"github.com/ollama/ollama/ml/nn"
	"github.com/ollama/ollama/ml/nn/fast"
	"github.com/ollama/ollama/ml/nn/rope"
	"github.com/ollama/ollama/model"
	"github.com/ollama/ollama/model/input"
)

const (
	// k2HorizonPreTokenizer matches llama.cpp's LLAMA_VOCAB_PRE_TYPE_K2_HORIZON
	// (llama3 splitter with Unicode marks + ZWNJ/ZWJ inside letter runs).
	k2HorizonPreTokenizer = `(?:'[sS]|'[tT]|'[rR][eE]|'[vV][eE]|'[mM]|'[lL][lL]|'[dD])|[^\r\n\p{L}\p{N}]?(?:\p{L}|\p{M}|\u200C|\u200D)+|\p{N}{1,3}| ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+`

	// llama_expert_gating_func_type values in GGUF metadata.
	gatingFuncNone    = 0
	gatingFuncSoftmax = 1
	gatingFuncSigmoid = 2
)

type Options struct {
	hiddenSize,
	numHeads,
	numKVHeads,
	keyLength,
	valueLength,
	ropeDim,
	numNormGroups int

	eps,
	ropeBase,
	ropeScale float32

	numExperts,
	numExpertsUsed,
	leadingDenseBlocks,
	numSharedExperts,
	expertGatingFunc int
	expertWeightsNorm  bool
	expertWeightsScale float32

	numValueExperts,
	numValueExpertsUsed int
}

func (o Options) headDim() int {
	return cmp.Or(o.valueLength, o.keyLength, o.hiddenSize/o.numHeads)
}

func (o Options) applyRoPE(ctx ml.Context, states, positions ml.Tensor) ml.Tensor {
	return fast.RoPE(ctx, states, positions, o.ropeDim, o.ropeBase, 1./o.ropeScale, rope.WithTypeNeoX())
}

// groupRMSNorm applies RMSNorm independently to nGroups equal slices along dim 0,
// then multiplies by the full-width norm weight.
func groupRMSNorm(ctx ml.Context, x ml.Tensor, norm *nn.RMSNorm, nGroups int, eps float32) ml.Tensor {
	nEmbd, nTokens := x.Dim(0), x.Dim(1)
	cur := x.Reshape(ctx, nEmbd/nGroups, nGroups, nTokens)
	cur = cur.RMSNorm(ctx, nil, eps)
	cur = cur.Reshape(ctx, nEmbd, nTokens)
	if norm != nil && norm.Weight != nil {
		cur = cur.Mul(ctx, norm.Weight)
	}
	return cur
}

func routeExperts(
	ctx ml.Context,
	logits ml.Tensor,
	bias ml.Tensor,
	nExperts, nUsed, gatingFunc int,
	normWeights bool,
	weightScale float32,
	numTokens int,
) (selected, weights ml.Tensor) {
	var probs ml.Tensor
	switch gatingFunc {
	case gatingFuncSoftmax:
		probs = logits.Softmax(ctx)
	default: // gatingFuncSigmoid (and default when unspecified)
		probs = logits.Sigmoid(ctx)
	}

	// Bias affects expert selection only, not the returned routing weights.
	selection := probs
	if bias != nil {
		selection = selection.Add(ctx, bias)
	}

	selected = selection.TopK(ctx, nUsed)
	weights = probs.Reshape(ctx, 1, nExperts, numTokens).Rows(ctx, selected)
	if normWeights {
		weights = weights.Reshape(ctx, nUsed, numTokens)
		denom := weights.SumRows(ctx).Clamp(ctx, 6.103515625e-5, float32(math.Inf(1)))
		weights = weights.Div(ctx, denom)
		weights = weights.Reshape(ctx, 1, nUsed, numTokens)
	}
	if weightScale != 0 && weightScale != 1 {
		weights = weights.Scale(ctx, float64(weightScale))
	}
	return selected, weights
}

type Attention struct {
	Query     *nn.Linear  `gguf:"attn_q"`
	QueryNorm *nn.RMSNorm `gguf:"attn_q_norm"`
	Key       *nn.Linear  `gguf:"attn_k"`
	KeyNorm   *nn.RMSNorm `gguf:"attn_k_norm"`
	Value     *nn.Linear  `gguf:"attn_v"`

	// Optional MoVA (Mixture of Value Attention) routed values.
	ValueGateWeight ml.Tensor       `gguf:"attn_v_gate.weight"`
	ValueGateBias   ml.Tensor       `gguf:"attn_v_gate.bias"`
	ValueExperts    *nn.LinearBatch `gguf:"attn_v_exps"`

	OutputGate *nn.Linear `gguf:"attn_gate"`
	Output     *nn.Linear `gguf:"attn_output"`
}

func (sa *Attention) buildRoutedValue(ctx ml.Context, hiddenStates ml.Tensor, opts *Options) ml.Tensor {
	nEmbd, nTokens := hiddenStates.Dim(0), hiddenStates.Dim(1)
	logits := sa.ValueGateWeight.Mulmat(ctx, hiddenStates)
	selected, weights := routeExperts(
		ctx, logits, sa.ValueGateBias,
		opts.numValueExperts, opts.numValueExpertsUsed, opts.expertGatingFunc,
		opts.expertWeightsNorm, opts.expertWeightsScale, nTokens,
	)
	ctx.Forward(weights)

	values := sa.ValueExperts.Forward(ctx, hiddenStates.Reshape(ctx, nEmbd, 1, nTokens), selected)
	values = values.SILU(ctx).Mul(ctx, weights)

	// Views enter the graph ahead of the adds so ggml-cuda fuses the weighted reduction.
	nEmbdGQA := opts.headDim() * opts.numKVHeads
	views := make([]ml.Tensor, opts.numValueExpertsUsed)
	for i := range views {
		views[i] = values.View(ctx, i*values.Stride(1), nEmbdGQA, values.Stride(2), nTokens)
	}
	ctx.Forward(views...)

	out := views[0]
	for _, v := range views[1:] {
		out = out.Add(ctx, v)
	}
	if opts.numValueExpertsUsed == 1 {
		out = out.Contiguous(ctx)
	}
	return out
}

func (sa *Attention) Forward(ctx ml.Context, hiddenStates, positions ml.Tensor, cache kvcache.Cache, opts *Options) ml.Tensor {
	batchSize := hiddenStates.Dim(1)
	headDim := opts.headDim()

	query := sa.Query.Forward(ctx, hiddenStates)
	key := sa.Key.Forward(ctx, hiddenStates)

	var value ml.Tensor
	if sa.ValueExperts != nil && sa.ValueExperts.Weight != nil {
		value = sa.buildRoutedValue(ctx, hiddenStates, opts)
	} else {
		value = sa.Value.Forward(ctx, hiddenStates)
	}

	query = query.Reshape(ctx, headDim, opts.numHeads, batchSize)
	key = key.Reshape(ctx, headDim, opts.numKVHeads, batchSize)
	value = value.Reshape(ctx, headDim, opts.numKVHeads, batchSize)

	if sa.QueryNorm != nil && sa.QueryNorm.Weight != nil {
		w := sa.QueryNorm.Weight.Reshape(ctx, headDim, opts.numHeads)
		query = query.RMSNorm(ctx, w, opts.eps)
	}
	if sa.KeyNorm != nil && sa.KeyNorm.Weight != nil {
		w := sa.KeyNorm.Weight.Reshape(ctx, headDim, opts.numKVHeads)
		key = key.RMSNorm(ctx, w, opts.eps)
	}

	query = opts.applyRoPE(ctx, query, positions)
	key = opts.applyRoPE(ctx, key, positions)

	attention := nn.Attention(ctx, query, key, value, 1./math.Sqrt(float64(headDim)), cache)
	attention = attention.Reshape(ctx, attention.Dim(0)*attention.Dim(1), batchSize)

	if sa.OutputGate != nil && sa.OutputGate.Weight != nil {
		// softplus with beta = ln(2): log2(1 + 2^x)
		const ln2 = 0.6931471805599453
		const invLn2 = 1.4426950408889634
		gate := sa.OutputGate.Forward(ctx, hiddenStates).Scale(ctx, ln2).Softplus(ctx).Scale(ctx, invLn2)
		attention = attention.Mul(ctx, gate)
	}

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
	logits := mlp.Router.Forward(ctx, hiddenStates)
	selected, weights := routeExperts(
		ctx, logits, mlp.ExpProbsBias,
		opts.numExperts, opts.numExpertsUsed, opts.expertGatingFunc,
		opts.expertWeightsNorm, opts.expertWeightsScale, numTokens,
	)
	ctx.Forward(weights)

	inp := hiddenStates.Reshape(ctx, hiddenStates.Dim(0), 1, numTokens)
	ffn := mlp.Gate.Forward(ctx, inp, selected).SILU(ctx, mlp.Up.Forward(ctx, inp, selected))
	experts := mlp.Down.Forward(ctx, ffn, selected)
	experts = experts.Mul(ctx, weights)

	// Order views ahead of adds for moe-weighted-reduction fusion.
	views := make([]ml.Tensor, opts.numExpertsUsed)
	for i := range views {
		views[i] = experts.View(ctx, i*experts.Stride(1), experts.Dim(0), experts.Stride(2), experts.Dim(2))
	}
	ctx.Forward(views...)

	out := views[0]
	for _, v := range views[1:] {
		out = out.Add(ctx, v)
	}
	if mlp.SharedExpert != nil && mlp.SharedExpert.Gate != nil && mlp.SharedExpert.Gate.Weight != nil {
		out = out.Add(ctx, mlp.SharedExpert.Forward(ctx, hiddenStates, opts))
	}
	return out
}

type Layer struct {
	AttentionNorm *nn.RMSNorm `gguf:"attn_norm"`
	*Attention

	MLPNorm *nn.RMSNorm `gguf:"ffn_norm"`
	MLP
}

func (l *Layer) Forward(ctx ml.Context, hiddenStates, positions, outputs ml.Tensor, cache kvcache.Cache, opts *Options) ml.Tensor {
	residual := hiddenStates
	hiddenStates = groupRMSNorm(ctx, hiddenStates, l.AttentionNorm, opts.numNormGroups, opts.eps)
	hiddenStates = l.Attention.Forward(ctx, hiddenStates, positions, cache, opts)

	if outputs != nil {
		hiddenStates = hiddenStates.Rows(ctx, outputs)
		residual = residual.Rows(ctx, outputs)
	}

	hiddenStates = hiddenStates.Add(ctx, residual)

	residual = hiddenStates
	hiddenStates = groupRMSNorm(ctx, hiddenStates, l.MLPNorm, opts.numNormGroups, opts.eps)
	hiddenStates = l.MLP.Forward(ctx, hiddenStates, opts)
	return hiddenStates.Add(ctx, residual)
}

type Model struct {
	model.Base
	model.BytePairEncoding

	TokenEmbedding *nn.Embedding `gguf:"token_embd"`
	OutputNorm     *nn.RMSNorm   `gguf:"output_norm"`
	Output         *nn.Linear    `gguf:"output,alt:token_embd"`

	Layers []Layer `gguf:"blk"`

	*Options
}

func (m *Model) Forward(ctx ml.Context, batch input.Batch) (ml.Tensor, error) {
	positions := ctx.Input().FromInts(batch.Positions, len(batch.Positions))
	hiddenStates := m.TokenEmbedding.Forward(ctx, batch.Inputs)

	for i, layer := range m.Layers {
		if m.Cache != nil {
			m.Cache.SetLayer(i)
		}

		var outputs ml.Tensor
		if i == len(m.Layers)-1 {
			outputs = batch.Outputs
		}

		hiddenStates = layer.Forward(ctx, hiddenStates, positions, outputs, m.Cache, m.Options)
	}

	hiddenStates = groupRMSNorm(ctx, hiddenStates, m.OutputNorm, m.numNormGroups, m.eps)
	return m.Output.Forward(ctx, hiddenStates), nil
}

func (m *Model) Shift(ctx ml.Context, layer int, key, shift ml.Tensor) (ml.Tensor, error) {
	return m.Options.applyRoPE(ctx, key, shift), nil
}

var _ model.Model = (*Model)(nil)

func New(c fs.Config) (model.Model, error) {
	numLayers := int(c.Uint("block_count"))
	numExperts := int(c.Uint("expert_count"))
	leadingDense := int(c.Uint("leading_dense_block_count"))
	numShared := int(c.Uint("expert_shared_count"))
	gatingFunc := int(c.Uint("expert_gating_func"))
	if gatingFunc == gatingFuncNone {
		gatingFunc = gatingFuncSigmoid
	}
	numNormGroups := int(c.Uint("attention.group_norm_groups"))
	if numNormGroups == 0 {
		numNormGroups = 1
	}

	hiddenSize := int(c.Uint("embedding_length"))
	numHeads := int(c.Uint("attention.head_count"))
	keyLength := int(c.Uint("attention.key_length"))
	valueLength := int(c.Uint("attention.value_length"))
	ropeDim := int(c.Uint("rope.dimension_count"))
	if ropeDim == 0 {
		ropeDim = cmp.Or(keyLength, valueLength, hiddenSize/numHeads)
	}

	layers := make([]Layer, numLayers)
	for i := range layers {
		layers[i].Attention = &Attention{}
		if numExperts > 0 && i >= leadingDense {
			sp := &sparse{}
			if numShared > 0 {
				sp.SharedExpert = &dense{}
			}
			layers[i].MLP = sp
		} else {
			layers[i].MLP = &dense{}
		}
	}

	tokens := c.Strings("tokenizer.ggml.tokens")
	eos := append(
		[]int32{int32(c.Uint("tokenizer.ggml.eos_token_id"))},
		c.Ints("tokenizer.ggml.eos_token_ids")...,
	)
	for i, tok := range tokens {
		if tok == "<|ifm|im_end|>" && !slices.Contains(eos, int32(i)) {
			eos = append(eos, int32(i))
		}
	}

	m := Model{
		BytePairEncoding: model.NewBytePairEncoding(
			&model.Vocabulary{
				Values: tokens,
				Types:  c.Ints("tokenizer.ggml.token_type"),
				Merges: c.Strings("tokenizer.ggml.merges"),
				// The k2-horizon renderer writes <|ifm|begin_of_text|> itself.
				AddBOS: false,
				BOS:    []int32{int32(c.Uint("tokenizer.ggml.bos_token_id"))},
				AddEOS: c.Bool("tokenizer.ggml.add_eos_token", false),
				EOS:    eos,
			},
			k2HorizonPreTokenizer,
		),
		Layers: layers,
		Options: &Options{
			hiddenSize:          hiddenSize,
			numHeads:            numHeads,
			numKVHeads:          int(c.Uint("attention.head_count_kv")),
			keyLength:           keyLength,
			valueLength:         valueLength,
			ropeDim:             ropeDim,
			numNormGroups:       numNormGroups,
			eps:                 c.Float("attention.layer_norm_rms_epsilon"),
			ropeBase:            c.Float("rope.freq_base"),
			ropeScale:           c.Float("rope.scaling.factor", 1),
			numExperts:          numExperts,
			numExpertsUsed:      int(c.Uint("expert_used_count")),
			leadingDenseBlocks:  leadingDense,
			numSharedExperts:    numShared,
			expertGatingFunc:    gatingFunc,
			expertWeightsNorm:   c.Bool("expert_weights_norm", false),
			expertWeightsScale:  c.Float("expert_weights_scale", 1),
			numValueExperts:     int(c.Uint("attention.value_expert_count")),
			numValueExpertsUsed: int(c.Uint("attention.value_expert_used_count")),
		},
	}

	m.Cache = kvcache.NewCausalCache(m.Shift)
	return &m, nil
}

func init() {
	model.Register("k2-horizon", New)
}

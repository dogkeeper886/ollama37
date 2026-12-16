// Package inkling2 implements Thinking Machines' Inkling 2, a mixture-of-experts model whose
// middle layers run more than once.
//
// Ported from llama.cpp v1.1.1 (src/models/inkling2.cpp and inkling2-loop.cpp), text only. Each
// layer attends with a learned relative-position bias in place of RoPE, gates its attention
// output, and runs short causal convolutions over K, V and both sublayer outputs, whose last
// inputs the recurrent cache keeps. Layer inputs mix the earlier block outputs with learned
// queries (block attention residuals). The layers from loop.start to loop.end run loop.count
// times; each pass after the first starts again from the prelude's output and mixes in a message
// from the pass before. Each run of a layer keeps its own cache layer.
package inkling2

import (
	"fmt"
	"math"
	"slices"
	"strings"

	"github.com/ollama/ollama/envconfig"
	"github.com/ollama/ollama/fs"
	"github.com/ollama/ollama/kvcache"
	"github.com/ollama/ollama/ml"
	"github.com/ollama/ollama/ml/nn"
	"github.com/ollama/ollama/model"
	"github.com/ollama/ollama/model/input"
)

// normEps is the epsilon llama.cpp uses for the unweighted RMS norms of the block mixes and the
// loop controllers.
const normEps = 1e-6

type Options struct {
	hiddenSize, numHeads, numKVHeads, headDim int
	numExperts, numExpertsUsed                int
	numRelative                               int
	relativeExtent, slidingWindow             int32
	blockSize, convLength                     int
	vocabSize                                 int

	eps, qkClip, relativeClip    float32
	logScaleFloor, logScaleAlpha float32
	situBeta, situLinearBeta     float32
	expertWeightsScale           float32
	finalLogitSoftcap            float32

	// slidingWindowPattern holds llama.cpp's sliding_window_pattern, per physical layer.
	slidingWindowPattern []bool

	loopStart, loopEnd, loopCount int
}

// physical returns the layer whose weights the cache layer slot runs.
func (o *Options) physical(slot int) int {
	numLayers := len(o.slidingWindowPattern)
	if slot < numLayers {
		return slot
	}
	return o.loopStart + (slot-numLayers)%(o.loopEnd-o.loopStart)
}

// clip scales each row of t down to an L2 norm of at most threshold, after the optional
// per-channel scale: t*min(1, threshold/|t|).
func clip(ctx ml.Context, t, scale ml.Tensor, threshold float32) ml.Tensor {
	if scale != nil {
		t = t.Mul(ctx, scale)
	}
	return t.L2Norm(ctx, threshold).Scale(ctx, float64(threshold))
}

// invSqrt is llama.cpp's 1.0f/sqrtf(n).
func invSqrt(n int) float64 {
	return float64(1 / float32(math.Sqrt(float64(n))))
}

type controller struct {
	Down   *nn.Linear `gguf:"ctrl_down"`
	Gain   *nn.Linear `gguf:"ctrl_gain"`
	Forget *nn.Linear `gguf:"ctrl_forget"`
}

// Loop holds a looped layer's message queries and the controllers that mix a message into its
// Q, K, V and FFN inputs.
type Loop struct {
	MessageQuery ml.Tensor   `gguf:"loop_msg_query.weight"`
	Q            *controller `gguf:",pre:loop_q_"`
	K            *controller `gguf:",pre:loop_k_"`
	V            *controller `gguf:",pre:loop_v_"`
	FFN          *controller `gguf:",pre:loop_ffn_"`
}

type sparse struct {
	Router       *nn.Linear      `gguf:"ffn_gate_inp"`
	ExpProbsBias ml.Tensor       `gguf:"exp_probs_b.bias,alt:exp_probs_b"`
	GateUp       *nn.LinearBatch `gguf:"ffn_gate_up_exps"`
	Down         *nn.LinearBatch `gguf:"ffn_down_exps"`
}

func (mlp *sparse) Forward(ctx ml.Context, hiddenStates ml.Tensor, opts *Options) ml.Tensor {
	numTokens := hiddenStates.Dim(1)

	// llama.cpp's build_moe_ffn with sigmoid gating and normalized weights: the bias moves the
	// choice of experts but not their weights.
	scores := mlp.Router.Forward(ctx, hiddenStates).Sigmoid(ctx)
	selection := scores
	if mlp.ExpProbsBias != nil {
		selection = selection.Add(ctx, mlp.ExpProbsBias)
	}
	selectedExperts := selection.TopK(ctx, opts.numExpertsUsed)
	routingWeights := scores.Reshape(ctx, 1, opts.numExperts, numTokens).Rows(ctx, selectedExperts)
	routingWeights = routingWeights.Reshape(ctx, opts.numExpertsUsed, numTokens)
	routingWeights = routingWeights.Div(ctx, routingWeights.SumRows(ctx))
	routingWeights = routingWeights.Reshape(ctx, 1, opts.numExpertsUsed, numTokens)
	if opts.expertWeightsScale != 1 {
		routingWeights = routingWeights.Scale(ctx, float64(opts.expertWeightsScale))
	}
	// The routing ops enter the graph before the experts, in the order ggml fuses into one top-k MoE launch (#628).
	ctx.Forward(routingWeights)

	gateUp := mlp.GateUp.Forward(ctx, hiddenStates.Reshape(ctx, hiddenStates.Dim(0), 1, numTokens), selectedExperts)
	ff := gateUp.Dim(0) / 2
	gate := gateUp.View(ctx, 0, ff, gateUp.Stride(1), gateUp.Dim(1), gateUp.Stride(2), gateUp.Dim(2)).Contiguous(ctx)
	up := gateUp.View(ctx, ff*gateUp.Stride(0), ff, gateUp.Stride(1), gateUp.Dim(1), gateUp.Stride(2), gateUp.Dim(2)).Contiguous(ctx)

	// SiTU: beta*tanh(gate/beta)*sigmoid(gate) * lb*tanh(up/lb).
	// Use out-of-place SigmoidOut so gate stays immutable and CUDA fuses the whole SiTU chain (#686).
	beta, lb := opts.situBeta, opts.situLinearBeta
	experts := gate.Scale(ctx, float64(1/beta)).Tanh(ctx).Scale(ctx, float64(beta)).Mul(ctx, gate.SigmoidOut(ctx))
	if lb > 0 {
		up = up.Scale(ctx, float64(1/lb)).Tanh(ctx).Scale(ctx, float64(lb))
	}
	experts = mlp.Down.Forward(ctx, experts.Mul(ctx, up), selectedExperts)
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
	return moeOut
}

type Layer struct {
	// AttentionNorm normalizes a sliding-window layer's attention input; a full-attention layer
	// has one norm each for its Q, K and V inputs.
	AttentionNorm  *nn.RMSNorm `gguf:"attn_norm"`
	QueryInputNorm *nn.RMSNorm `gguf:"attn_q_inp_norm"`
	KeyInputNorm   *nn.RMSNorm `gguf:"attn_k_inp_norm"`
	ValueInputNorm *nn.RMSNorm `gguf:"attn_v_inp_norm"`

	Query     *nn.Linear `gguf:"attn_q"`
	Key       *nn.Linear `gguf:"attn_k"`
	Value     *nn.Linear `gguf:"attn_v"`
	Output    *nn.Linear `gguf:"attn_output"`
	Gate      *nn.Linear `gguf:"attn_gate"`
	SinkProj  *nn.Linear `gguf:"attn_sink_proj"`
	QueryClip ml.Tensor  `gguf:"attn_q_clip.weight"`

	Relative     *nn.Linear `gguf:"attn_rel"`
	RelativeBias ml.Tensor  `gguf:"attn_rel_bias.weight"`
	RelativeClip ml.Tensor  `gguf:"attn_rel_clip.weight"`

	KeyConv           ml.Tensor  `gguf:"attn_k_conv.weight"`
	ValueConv         ml.Tensor  `gguf:"attn_v_conv.weight"`
	AttentionPostConv ml.Tensor  `gguf:"attn_post_conv.weight"`
	FFNPostConv       ml.Tensor  `gguf:"ffn_post_conv.weight"`
	KeyConvProj       *nn.Linear `gguf:"attn_k_conv_proj"`
	ValueConvProj     *nn.Linear `gguf:"attn_v_conv_proj"`

	AttentionResQuery ml.Tensor `gguf:"attn_res_query.weight"`
	FFNResQuery       ml.Tensor `gguf:"ffn_res_query.weight"`

	MLPNorm *nn.RMSNorm `gguf:"ffn_norm"`
	MLP     *sparse

	Loop *Loop
}

type Model struct {
	model.Base
	model.BytePairEncoding

	TokenEmbedding *nn.Embedding `gguf:"token_embd"`
	TokenNorm      *nn.RMSNorm   `gguf:"token_embd_norm"`
	Layers         []Layer       `gguf:"blk"`
	OutputResQuery ml.Tensor     `gguf:"output_res_query.weight"`
	OutputNorm     *nn.RMSNorm   `gguf:"output_norm"`
	Output         *nn.Linear    `gguf:"output"`

	*Options
}

// forward holds what the layers of one forward pass share.
type forward struct {
	*Model
	ctx   ml.Context
	cache *cache

	numTokens int
	// tau scales the full-attention layers' queries and relative queries by the log of the position.
	tau ml.Tensor
	// relative holds the cache's relative positions, per extent and kind of layer: the
	// sliding-window layers read their own cache.
	relative map[relativeKey]ml.Tensor
	// windowEdge is 0 at every distance and -inf at the window, which masks a sliding-window
	// layer's keys at the window or further back.
	windowEdge ml.Tensor
	// windowStart counts the cells at the start of the cache's view that no token of the batch sees
	// within the sliding window, which the sliding-window layers skip.
	windowStart int
	zeroSinks   ml.Tensor
	// normed holds each block output's unweighted RMS norm, so a block is normalized once.
	normed map[ml.Tensor]ml.Tensor
	// stacks memoizes [norm(b_n-1), ..., norm(b_0)] per prefix of blocks so each block is
	// concatenated once and depth_mix sees a single CONCAT(stack, norm(cur)) (#686).
	stacks map[stackKey]ml.Tensor
}

type stackKey struct {
	prev ml.Tensor
	last ml.Tensor
}

func (f *forward) norm(t ml.Tensor) ml.Tensor {
	if n, ok := f.normed[t]; ok {
		return n
	}
	n := t.Reshape(f.ctx, f.hiddenSize, 1, f.numTokens).RMSNorm(f.ctx, nil, normEps)
	f.normed[t] = n
	return n
}

func (f *forward) mixStack(blocks []ml.Tensor) ml.Tensor {
	if len(blocks) == 1 {
		n := f.norm(blocks[0])
		f.ctx.Forward(n)
		return n
	}
	prev := f.mixStack(blocks[:len(blocks)-1])
	last := blocks[len(blocks)-1]
	key := stackKey{prev: prev, last: last}
	if s, ok := f.stacks[key]; ok {
		return s
	}
	s := f.norm(last).Concat(f.ctx, prev, 1)
	f.ctx.Forward(s)
	f.stacks[key] = s
	return s
}

// mix attends over the depth: it mixes the normalized earlier block outputs and cur with the
// learned queries, returning [numQueries, hiddenSize, numTokens].
func (f *forward) mix(blocks []ml.Tensor, cur, query ml.Tensor) ml.Tensor {
	ctx := f.ctx

	// [norm(b_n-1), ..., norm(b_0), norm(cur)]
	var stack ml.Tensor
	if len(blocks) > 0 {
		stack = f.mixStack(blocks)
	}
	states := f.norm(cur)
	if stack != nil {
		states = stack.Concat(ctx, states, 1)
	}

	// One token needs no copy of the queries.
	queries := query
	if f.numTokens > 1 {
		queries = query.Repeat4D(ctx, f.hiddenSize, query.Dim(1), f.numTokens, 1)
	}

	scores := states.Mulmat(ctx, queries).Scale(ctx, invSqrt(f.hiddenSize)).Softmax(ctx)
	return scores.Mulmat(ctx, states.Permute(ctx, 1, 0, 2, 3).Contiguous(ctx))
}

// pick returns query i of a mix, as [hiddenSize, numTokens].
func (f *forward) pick(mixed ml.Tensor, i int) ml.Tensor {
	if mixed.Dim(0) == 1 {
		return mixed.Reshape(f.ctx, f.hiddenSize, f.numTokens)
	}
	return mixed.View(f.ctx, i*mixed.Stride(0), 1, mixed.Stride(1), f.hiddenSize, mixed.Stride(2), f.numTokens).
		Contiguous(f.ctx, f.hiddenSize, f.numTokens)
}

// control mixes a message from the previous pass into a looped layer's input:
// (1 - forget)*cur + gain*message, both gated on cur and the message.
func (f *forward) control(cur, message ml.Tensor, c *controller) ml.Tensor {
	ctx := f.ctx
	gate := cur.Reshape(ctx, f.hiddenSize, 1, f.numTokens).Concat(ctx, message.Reshape(ctx, f.hiddenSize, 1, f.numTokens), 1)
	gate = gate.RMSNorm(ctx, nil, normEps).Reshape(ctx, 2*f.hiddenSize, f.numTokens)
	gate = c.Down.Forward(ctx, gate)

	gain := c.Gain.Forward(ctx, gate).Tanh(ctx)
	forget := c.Forget.Forward(ctx, gate).Tanh(ctx)
	return cur.Sub(ctx, forget.Mul(ctx, cur)).Add(ctx, gain.Mul(ctx, message))
}

// convolve runs a causal short convolution with a residual over cur [channels, numTokens], whose
// last convLength-1 inputs per sequence the history keeps at channel offset. dynamic, when set,
// adds input-dependent taps per head. When contiguous sequence slots allow direct slice updates,
// the state is written immediately so CUDA fuses the full conv chain; otherwise it returns next.
func (f *forward) convolve(slot int, cur, weight, dynamic, history ml.Tensor, offset int) (ml.Tensor, ml.Tensor) {
	ctx := f.ctx
	nConv := f.convLength
	channels := cur.Dim(0)
	seqTokens, numSeqs := f.cache.SeqTokens(), f.cache.NumSeqs()

	// Emit dynamic taps ahead of the conv so the conv ops stay consecutive for backend fusion (#686).
	if dynamic != nil {
		ctx.Forward(dynamic)
	}

	past := history.View(ctx, offset*history.Stride(1), nConv-1, history.Stride(1), channels, history.Stride(2), numSeqs)
	x := cur.Reshape(ctx, channels, seqTokens, numSeqs).Permute(ctx, 1, 0, 2, 3)
	x = past.Concat(ctx, x, 0)

	next := x.View(ctx, seqTokens*x.Stride(0), nConv-1, x.Stride(1), channels, x.Stride(2), numSeqs)
	if f.cache.CanUpdateConvStateSlice() {
		f.cache.UpdateConvStateSlice(ctx, slot, offset, next)
		next = nil
	}

	out := x.SSMConv(ctx, weight).Reshape(ctx, channels, f.numTokens)

	taps := 1
	if dynamic != nil {
		taps = 2
		heads := dynamic.Dim(0) / nConv
		dynamic = dynamic.Reshape(ctx, nConv, heads, f.numTokens)
		for lag := range nConv {
			tap := dynamic.View(ctx, lag*dynamic.Stride(0), 1, dynamic.Stride(1), heads, dynamic.Stride(2), f.numTokens)
			window := x.View(ctx, (nConv-1-lag)*x.Stride(0), seqTokens, x.Stride(1), channels, x.Stride(2), numSeqs)
			window = window.Permute(ctx, 1, 0, 2, 3).Contiguous(ctx, channels/heads, heads, f.numTokens)
			out = out.Add(ctx, window.Mul(ctx, tap).Reshape(ctx, channels, f.numTokens))
		}
	}

	out = cur.Add(ctx, out).Scale(ctx, invSqrt(taps*nConv+1))
	ctx.Forward(out)
	return out, next
}

type relativeKey struct {
	extent   int32
	windowed bool
}

// relativePositions returns the current layer's cache's relative positions for an extent, built
// once per pass and kind of layer.
func (f *forward) relativePositions(extent int32, windowed bool) ml.Tensor {
	key := relativeKey{extent, windowed}
	if t, ok := f.relative[key]; ok {
		return t
	}
	t := f.cache.RelativePositions(f.ctx, extent)
	f.relative[key] = t
	return t
}

// attention runs attention over the cache with a relative-position bias per head and query,
// bias [extent+1, numHeads, numTokens], whose last row applies past the extent. A sliding-window
// layer skips the first cells of its cache's view, which every token of the batch masks.
func (f *forward) attention(query, key, value, bias ml.Tensor, extent int32, windowed bool) ml.Tensor {
	ctx := f.ctx
	skip := 0
	if windowed {
		skip = f.windowStart
	}
	f.cache.Put(ctx, key, value)
	key, value, mask := f.cache.GetSkip(ctx, skip)
	positions := f.relativePositions(extent, windowed)
	if skip > 0 {
		positions = positions.View(ctx, skip*positions.Stride(0), mask.Dim(0), positions.Stride(1), positions.Dim(1))
	}
	table := bias.Permute(ctx, 1, 0, 2, 3).Contiguous(ctx)
	numKV := mask.Dim(0)

	// The bias for a chunk of queries is dense, numKV x rows x numHeads, so the queries run in
	// chunks by the backend's rule for attention scores: 64k keys would make one bias of the
	// whole batch larger than a CUDA copy takes.
	chunk := f.numTokens
	if budget := int64(envconfig.AttnChunkMiB()) << 20; budget > 0 {
		chunk = min(max(int(budget/int64(4*numKV*f.numHeads))/32*32, 32), f.numTokens)
	}

	var out ml.Tensor
	for q0 := 0; q0 < f.numTokens; q0 += chunk {
		n := min(chunk, f.numTokens-q0)
		// The last chunk takes the mask's padding rows too.
		rows := n
		if q0+n == f.numTokens {
			rows = mask.Dim(1) - q0
		}

		// The bias of each query for each cached key: [numKV, n, numHeads].
		dense := table.View(ctx, q0*table.Stride(2), table.Dim(0), table.Stride(1), table.Dim(1), table.Stride(2), n).
			Rows(ctx, positions.View(ctx, q0*positions.Stride(1), positions.Dim(0), positions.Stride(1), n))
		dense = dense.Permute(ctx, 2, 0, 1, 3).Contiguous(ctx)
		if pad := rows - n; pad > 0 {
			dense = dense.Pad(ctx, 0, pad, 0, 0)
		}
		if mask.DType() != dense.DType() {
			dense = dense.Cast(ctx, mask.DType())
		}
		dense = dense.Add(ctx, mask.View(ctx, q0*mask.Stride(1), numKV, mask.Stride(1), rows))

		q := query.View(ctx, q0*query.Stride(2), query.Dim(0), query.Stride(1), query.Dim(1), query.Stride(2), n)
		part := q.(ml.ScaledDotProductAttention).ScaledDotProductAttention(ctx, key, value, dense, f.zeroSinks, invSqrt(f.headDim))
		if out == nil {
			out = part
		} else {
			out = out.Concat(ctx, part, 2)
		}
	}
	return out
}

// layer runs physical layer phys on cache layer slot. messages and loop are set on the passes of
// a looped layer after the first.
func (f *forward) layer(slot, phys int, cur ml.Tensor, blocks *[]ml.Tensor, messages ml.Tensor, loop *Loop) (ml.Tensor, error) {
	ctx := f.ctx
	l := &f.Layers[phys]
	isSWA := f.slidingWindowPattern[phys]
	kvDim := f.headDim * f.numKVHeads

	f.cache.SetLayer(slot)
	history, err := f.cache.ConvState(ctx, slot)
	if err != nil {
		return nil, err
	}

	inpSA := cur

	// Attention inputs: a sliding-window layer mixes one, a full-attention layer one each for Q, K and V.
	inputs := [3]ml.Tensor{cur, cur, cur}
	if l.AttentionResQuery != nil {
		mixed := f.mix(*blocks, cur, l.AttentionResQuery)
		for j := range inputs {
			if isSWA {
				inputs[j] = f.pick(mixed, 0)
			} else {
				inputs[j] = f.pick(mixed, j)
			}
		}
	}

	if messages != nil {
		// The messages make the Q, K and V inputs of a sliding-window layer differ.
		for j, c := range []*controller{loop.Q, loop.K, loop.V} {
			inputs[j] = f.control(inputs[j], f.pick(messages, j), c)
		}
	}

	switch {
	case isSWA && messages != nil:
		for j := range inputs {
			inputs[j] = l.AttentionNorm.Forward(ctx, inputs[j], f.eps)
		}
	case isSWA:
		inputs[0] = l.AttentionNorm.Forward(ctx, inputs[0], f.eps)
		inputs[1], inputs[2] = inputs[0], inputs[0]
	default:
		inputs[0] = l.QueryInputNorm.Forward(ctx, inputs[0], f.eps)
		inputs[1] = l.KeyInputNorm.Forward(ctx, inputs[1], f.eps)
		inputs[2] = l.ValueInputNorm.Forward(ctx, inputs[2], f.eps)
	}

	var keyTaps, valueTaps ml.Tensor
	if !isSWA {
		keyTaps = l.KeyConvProj.Forward(ctx, inputs[1])
		valueTaps = l.ValueConvProj.Forward(ctx, inputs[2])
	}

	query := l.Query.Forward(ctx, inputs[0])
	key, keyHistory := f.convolve(slot, l.Key.Forward(ctx, inputs[1]), l.KeyConv, keyTaps, history, 0)
	value, valueHistory := f.convolve(slot, l.Value.Forward(ctx, inputs[2]), l.ValueConv, valueTaps, history, kvDim)
	relative := l.Relative.Forward(ctx, inputs[0])

	query = clip(ctx, query.Reshape(ctx, f.headDim, f.numHeads, f.numTokens), l.QueryClip, f.qkClip)
	key = clip(ctx, key.Reshape(ctx, f.headDim, f.numKVHeads, f.numTokens), nil, f.qkClip)
	value = value.Reshape(ctx, f.headDim, f.numKVHeads, f.numTokens).RMSNorm(ctx, nil, f.eps)
	relative = clip(ctx, relative.Reshape(ctx, f.numRelative, f.numHeads, f.numTokens), l.RelativeClip, f.relativeClip)

	extent := f.relativeExtent
	if isSWA {
		extent = f.slidingWindow
	} else {
		query = query.Mul(ctx, f.tau)
		relative = relative.Mul(ctx, f.tau)
	}

	// The sink logit t is per query: exp(s - t)/(1 + sum(exp(s - t))) = exp(s)/(exp(t) + sum(exp(s))),
	// with a zero sink.
	sinks := l.SinkProj.Forward(ctx, inputs[0])
	bias := l.RelativeBias.Pad(ctx, 0, 1, 0, 0).Mulmat(ctx, relative)
	bias = bias.Sub(ctx, sinks.Reshape(ctx, 1, f.numHeads, f.numTokens))
	if isSWA {
		bias = bias.Add(ctx, f.windowEdge)
	}

	attention := f.attention(query, key, value, bias, extent, isSWA)
	attention = attention.Reshape(ctx, f.headDim*f.numHeads, f.numTokens)
	attention = attention.Mul(ctx, l.Gate.Forward(ctx, inputs[0]).Sigmoid(ctx))
	cur, attentionHistory := f.convolve(slot, l.Output.Forward(ctx, attention), l.AttentionPostConv, nil, history, 2*kvDim)

	// The first layer of each block starts a new residual stream; the earlier one joins the mixed blocks.
	if phys%f.blockSize == 0 {
		*blocks = append(*blocks, inpSA)
	} else {
		cur = inpSA.Add(ctx, cur)
		// Emit immediately after the output conv so CUDA fuses the residual add into short_conv (#686).
		ctx.Forward(cur)
	}

	ffnInput := cur
	hiddenStates := f.pick(f.mix(*blocks, cur, l.FFNResQuery), 0)
	if messages != nil {
		hiddenStates = f.control(hiddenStates, f.pick(messages, 3), loop.FFN)
	}
	hiddenStates = l.MLPNorm.Forward(ctx, hiddenStates, f.eps)
	hiddenStates = l.MLP.Forward(ctx, hiddenStates, f.Options)
	hiddenStates, ffnHistory := f.convolve(slot, hiddenStates, l.FFNPostConv, nil, history, 2*kvDim+f.hiddenSize)

	cur = ffnInput.Add(ctx, hiddenStates)
	ctx.Forward(cur)
	if keyHistory != nil {
		next := keyHistory.Concat(ctx, valueHistory, 1).Concat(ctx, attentionHistory, 1).Concat(ctx, ffnHistory, 1)
		f.cache.UpdateConvState(ctx, slot, next)
	} else {
		f.cache.CaptureConvCheckpoint(ctx, slot)
	}

	return cur, nil
}

func (m *Model) Forward(ctx ml.Context, batch input.Batch) (ml.Tensor, error) {
	numTokens := len(batch.Positions)

	// tau = 1 + alpha*log(max(1, (pos + 1)/floor)), as llama.cpp computes it in float32.
	tau := make([]float32, numTokens)
	for i, pos := range batch.Positions {
		v := max((float32(pos)+1)*(1/m.logScaleFloor), 1)
		tau[i] = float32(math.Log(float64(v)))*m.logScaleAlpha + 1
	}

	windowEdge := make([]float32, m.slidingWindow+1)
	windowEdge[m.slidingWindow] = float32(math.Inf(-1))

	f := &forward{
		Model:      m,
		ctx:        ctx,
		cache:      m.Cache.(*cache),
		numTokens:  numTokens,
		tau:        ctx.Input().FromFloats(tau, 1, 1, numTokens),
		relative:   make(map[relativeKey]ml.Tensor),
		windowEdge: ctx.Input().FromFloats(windowEdge, len(windowEdge)),
		zeroSinks:  ctx.Input().FromFloats(make([]float32, m.numHeads), m.numHeads),
		normed:     make(map[ml.Tensor]ml.Tensor),
		stacks:     make(map[stackKey]ml.Tensor),
	}
	f.windowStart = f.cache.WindowStart(m.slidingWindow)

	hiddenStates := m.TokenEmbedding.Forward(ctx, batch.Inputs)
	hiddenStates = m.TokenNorm.Forward(ctx, hiddenStates, m.eps)

	numLayers := len(m.Layers)
	start, end := m.loopStart, m.loopEnd
	var blocks []ml.Tensor
	var err error
	for i := range start {
		if hiddenStates, err = f.layer(i, i, hiddenStates, &blocks, nil, nil); err != nil {
			return nil, err
		}
	}

	// Every pass starts from the prelude's output.
	prelude, preludeBlocks := hiddenStates, slices.Clone(blocks)
	for pass := range m.loopCount {
		// The bank of the previous pass: its blocks after the first core block, and its output.
		var bank []ml.Tensor
		var bankOut ml.Tensor
		if pass > 0 {
			bank = slices.Clone(blocks[len(preludeBlocks)+1:])
			bankOut = hiddenStates
			hiddenStates = prelude
			blocks = slices.Clone(preludeBlocks)
		}
		for i := start; i < end; i++ {
			slot := i
			var messages ml.Tensor
			var loop *Loop
			if pass > 0 {
				slot = numLayers + (pass-1)*(end-start) + i - start
				loop = m.Layers[i].Loop
				messages = f.mix(bank, bankOut, loop.MessageQuery)
			}
			if hiddenStates, err = f.layer(slot, i, hiddenStates, &blocks, messages, loop); err != nil {
				return nil, err
			}
		}
	}

	for i := end; i < numLayers; i++ {
		if hiddenStates, err = f.layer(i, i, hiddenStates, &blocks, nil, nil); err != nil {
			return nil, err
		}
	}

	hiddenStates = f.pick(f.mix(blocks, hiddenStates, m.OutputResQuery), 0)
	hiddenStates = m.OutputNorm.Forward(ctx, hiddenStates, m.eps)
	hiddenStates = hiddenStates.Rows(ctx, batch.Outputs)

	logits := m.Output.Weight.MulmatFullPrec(ctx, hiddenStates)
	if cap := m.finalLogitSoftcap; cap != 0 {
		logits = logits.Scale(ctx, float64(1/cap)).Tanh(ctx).Scale(ctx, float64(cap))
	}

	// Drop the embedding's padding past the vocabulary.
	return logits.View(ctx, 0, m.vocabSize, logits.Stride(1), logits.Dim(1)).Contiguous(ctx), nil
}

// Shift keeps the keys as they are: positions enter only through the relative-position bias and
// tau, which the cache's positions give.
func (m *Model) Shift(ctx ml.Context, layer int, key, shift ml.Tensor) (ml.Tensor, error) {
	return key, nil
}

// cache is the shared recurrent cache, which keeps each cache layer's KV and the last inputs of
// its convolutions.
type cache struct {
	*kvcache.Recurrent
}

var _ kvcache.WindowCache = (*cache)(nil)

// ResumeWindow and Continues make the cache a kvcache.WindowCache, for its sliding-window layers.
func (c *cache) ResumeWindow(seq int, pos, end int32) int32 {
	return c.Recurrent.WindowResume(seq, pos, end)
}

func (c *cache) Continues(seq int, pos int32) bool {
	return c.Recurrent.WindowContinues(seq, pos)
}

// Remove refuses to cut tokens out of the middle of a sequence: the keys and the convolution
// history mix in the tokens before them, so they cannot follow the cut.
func (c *cache) Remove(seq int, beginIndex, endIndex int32) error {
	if beginIndex > 0 && endIndex != math.MaxInt32 {
		return kvcache.ErrNotSupported
	}
	return c.Recurrent.Remove(seq, beginIndex, endIndex)
}

func New(c fs.Config) (model.Model, error) {
	numLayers := int(c.Uint("block_count"))
	// The GGUF lists the head counts per layer, and the port needs every layer alike.
	headCounts, kvHeadCounts := c.Ints("attention.head_count"), c.Ints("attention.head_count_kv")
	if len(headCounts) != numLayers || len(kvHeadCounts) != numLayers || numLayers == 0 ||
		slices.Min(headCounts) != slices.Max(headCounts) || slices.Min(kvHeadCounts) != slices.Max(kvHeadCounts) {
		return nil, fmt.Errorf("inkling2: head counts %v and %v differ across %d layers", headCounts, kvHeadCounts, numLayers)
	}
	opts := &Options{
		hiddenSize:           int(c.Uint("embedding_length")),
		numHeads:             int(headCounts[0]),
		numKVHeads:           int(kvHeadCounts[0]),
		headDim:              int(c.Uint("attention.key_length")),
		numExperts:           int(c.Uint("expert_count")),
		numExpertsUsed:       int(c.Uint("expert_used_count")),
		numRelative:          int(c.Uint("attention.relative_length")),
		relativeExtent:       int32(c.Uint("attention.relative_extent")),
		slidingWindow:        int32(c.Uint("attention.sliding_window")),
		blockSize:            int(c.Uint("attn_res.block_size")),
		convLength:           int(c.Uint("shortconv.l_cache")),
		vocabSize:            int(c.Uint("vocab_size_unpadded")),
		eps:                  c.Float("attention.layer_norm_rms_epsilon"),
		qkClip:               c.Float("attention.qk_clip"),
		relativeClip:         c.Float("attention.relative_clip"),
		logScaleFloor:        float32(c.Uint("attention.log_scale_floor")),
		logScaleAlpha:        c.Float("attention.log_scale_alpha"),
		situBeta:             c.Float("activation.situ_beta"),
		situLinearBeta:       c.Float("activation.situ_linear_beta"),
		expertWeightsScale:   c.Float("expert_weights_scale", 1),
		finalLogitSoftcap:    c.Float("final_logit_softcapping"),
		slidingWindowPattern: c.Bools("attention.sliding_window_pattern"),
		loopStart:            int(c.Uint("loop.start")),
		loopEnd:              int(c.Uint("loop.end")),
		loopCount:            int(c.Uint("loop.count", 1)),
	}

	if len(opts.slidingWindowPattern) != numLayers || opts.blockSize == 0 || opts.convLength < 2 ||
		opts.loopStart == 0 || opts.loopStart >= opts.loopEnd || opts.loopEnd > numLayers ||
		opts.loopStart%opts.blockSize != 0 || opts.loopEnd%opts.blockSize != 0 || opts.loopCount < 1 {
		return nil, fmt.Errorf("inkling2: invalid layer pattern, block size %d, convolution %d or loop [%d, %d) x %d for %d layers",
			opts.blockSize, opts.convLength, opts.loopStart, opts.loopEnd, opts.loopCount, numLayers)
	}

	tokens := c.Strings("tokenizer.ggml.tokens")
	if len(tokens) != opts.vocabSize {
		return nil, fmt.Errorf("inkling2: %d tokens, but vocab_size_unpadded is %d", len(tokens), opts.vocabSize)
	}

	m := Model{
		BytePairEncoding: model.NewBytePairEncoding(
			&model.Vocabulary{
				Values: tokens,
				Types:  c.Ints("tokenizer.ggml.token_type"),
				Merges: c.Strings("tokenizer.ggml.merges"),
				AddBOS: c.Bool("tokenizer.ggml.add_bos_token", false),
				AddEOS: c.Bool("tokenizer.ggml.add_eos_token", false),
				EOS: []int32{
					int32(c.Uint("tokenizer.ggml.eos_token_id")),
					int32(c.Uint("tokenizer.ggml.eot_token_id")),
				},
			},
			// llama.cpp's LLAMA_VOCAB_PRE_TYPE_GPT4O.
			strings.Join([]string{
				`[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]*[\p{Ll}\p{Lm}\p{Lo}\p{M}]+(?i:'s|'t|'re|'ve|'m|'ll|'d)?`,
				`[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]+[\p{Ll}\p{Lm}\p{Lo}\p{M}]*(?i:'s|'t|'re|'ve|'m|'ll|'d)?`,
				`\p{N}{1,3}`,
				` ?[^\s\p{L}\p{N}]+[\r\n/]*`,
				`\s*[\r\n]+`,
				`\s+(?!\S)`,
				`\s+`,
			}, "|"),
		),
		Layers:  make([]Layer, numLayers),
		Options: opts,
	}

	m.Cache = &cache{Recurrent: kvcache.NewRecurrentCache(kvcache.RecurrentConfig{
		Shift:               m.Shift,
		ConvDim:             opts.convLength - 1,
		ConvChannels:        2*opts.headDim*opts.numKVHeads + 2*opts.hiddenSize,
		CheckpointLogPrefix: "inkling2",
		DeviceLayer:         opts.physical,
		// The sliding-window layers keep their own cache. A token sees the window-1 positions
		// before it, as the window edge's bias leaves, and the cache holds as many positions per
		// sequence as flint's, so a chat can resume a turn back.
		SlidingWindow:       opts.slidingWindow - 1,
		SlidingWindowMemory: 4096,
		Windowed:            func(slot int) bool { return opts.slidingWindowPattern[opts.physical(slot)] },
	})}
	return &m, nil
}

func init() {
	model.Register("inkling2_loop", New)
}

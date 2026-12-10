package qwen35

import (
	"cmp"
	"fmt"
	"math"
	"slices"

	"github.com/ollama/ollama/fs"
	"github.com/ollama/ollama/kvcache"
	"github.com/ollama/ollama/ml"
	"github.com/ollama/ollama/ml/nn"
	"github.com/ollama/ollama/model"
	"github.com/ollama/ollama/model/input"
)

// Model4 is Qwen4's text model (GGUF architecture qwen4exp), ported from llama.cpp v1.1.1's qwen4exp.cpp.
// It keeps qwen3.5's DeltaNet and MoE layers, with a sigmoid gate on the DeltaNet output norm, and adds:
//   - hyper-connections: hc residual streams, which a low-rank mixer folds into each sublayer's input
//     and which take the sublayer's output back, each by its own weight;
//   - QSA: full attention over the cells of the blocks an indexer scores highest, plus the token's
//     incomplete block;
//   - PLE: a hashed n-gram embedding, which one layer gates into the streams through a causal conv.
type Model4 struct {
	model.Base
	model.BytePairEncoding

	TokenEmbedding *nn.Embedding `gguf:"token_embd"`
	PLETable       *nn.Embedding `gguf:"per_layer_token_embd"`
	HCHead         *hcMixer      `gguf:",pre:output_hc_"` // also the output norm
	Output         *nn.Linear    `gguf:"output,alt:token_embd"`

	Layers []qwen4Layer `gguf:"blk"`

	*Options
	cfg qwen4Config

	// pending is the last graph's PLE input, which SetTokens fills
	pending struct {
		inputs, rows ml.Tensor
		positions    []int32
		sequences    []int
	}
}

type qwen4Config struct {
	hc       int   // residual streams
	compress []int // each layer's QSA block size, 0 for dense attention
	kpool    int   // the QSA block size, shared by the layers
	idxHeads int
	idxDim   int
	idxTopK  int // cells a token keeps, in whole blocks, besides its tail

	pleLayer     int // -1 without PLE
	pleNGram     int
	plePerGram   int
	pleHeads     int
	pleKernel    int
	pleEOS       int32
	pleMults     []uint64
	pleOffsets   []uint64
	pleVocabs    []uint64
	pleChunks    int // cache layers that hold the PLE conv history
	pleChunkSize int
}

type qwen4Layer struct {
	HCAttn   *hcMixer  `gguf:",pre:hc_attn_"`
	HCFFN    *hcMixer  `gguf:",pre:hc_ffn_"`
	PLE      *pleBlock `gguf:",pre:ple_"`
	Operator any       // *GatedDeltaNet or *qsaAttention
	MLP      *sparse
}

// hcMixer folds the residual streams into one sublayer input.
type hcMixer struct {
	Norm       *nn.RMSNorm `gguf:"norm"` // a gamma set per stream, folded to 1+w
	Down       *nn.Linear  `gguf:"down"`
	DownInject *nn.Linear  `gguf:"down_inject"` // [down | inject] in one matmul
	Up         *nn.Linear  `gguf:"up"`
}

// mix returns the sublayer input [n_embd, tokens] from the streams x [n_embd, hc, tokens], and the
// weights [hc, tokens], before their sigmoid, that hcCombine scatters the sublayer output with.
func (h *hcMixer) mix(ctx ml.Context, x ml.Tensor, eps float32) (ml.Tensor, ml.Tensor) {
	n, hc, numTokens := x.Dim(0), x.Dim(1), x.Dim(2)
	// The graph takes the weight's reshape before the norm, so the norm and its multiply sit next to
	// each other, and the CUDA backend fuses them.
	weight := h.Norm.Weight.Reshape(ctx, n, hc)
	ctx.Forward(weight)
	xn := x.RMSNorm(ctx, nil, eps).Mul(ctx, weight).Reshape(ctx, n*hc, numTokens)

	var lo, inject ml.Tensor
	if h.DownInject != nil {
		li := h.DownInject.Forward(ctx, xn).Scale(ctx, 1/float64(hc))
		numLo := li.Dim(0) - hc
		lo = li.View(ctx, 0, numLo, li.Stride(1), numTokens).Contiguous(ctx)
		inject = li.View(ctx, numLo*li.Stride(0), hc, li.Stride(1), numTokens).Contiguous(ctx)
		// The graph takes both copies right after the scale, so the CUDA backend on the K80 fuses the scale, the
		// copies and the SiLU that follows into one launch.
		ctx.Forward(lo, inject)
	} else {
		lo = h.Down.Forward(ctx, xn).Scale(ctx, 1/float64(hc))
	}

	gate := h.Up.Forward(ctx, lo.SILU(ctx))
	gated := xn.Mul(ctx, gate.SigmoidOut(ctx)).Reshape(ctx, n, hc, numTokens)

	// The streams' mean. The graph takes the streams' views first, so the adds sit next to each other,
	// and the CUDA backend fuses them.
	streams := make([]ml.Tensor, hc)
	for s := range streams {
		streams[s] = gated.View(ctx, s*gated.Stride(1), n, gated.Stride(2), numTokens)
	}
	ctx.Forward(streams...)
	mixed := streams[0]
	for _, s := range streams[1:] {
		mixed = mixed.Add(ctx, s)
	}
	// The graph takes the mean right after the views, so the K80 fuses the gate, the sum and the scale into one launch.
	mean := mixed.Scale(ctx, 1/float64(hc))
	ctx.Forward(mean)
	return mean, inject
}

// hcCombine adds the sublayer output out [n_embd, tokens] to each stream of residual
// [n_embd, hc, tokens], weighted 2*sigmoid(inject), so a zero inject is a plain residual add.
func hcCombine(ctx ml.Context, residual, out, inject ml.Tensor) ml.Tensor {
	n, hc, numTokens := residual.Dim(0), residual.Dim(1), residual.Dim(2)
	// The inputs enter the graph first, so the repeat, sigmoid, scale, multiply and add sit next to each other,
	// and the CUDA backend runs them as one launch on the K80 (#662).
	b := out.Reshape(ctx, n, 1, numTokens)
	ctx.Forward(inject, b)
	w := inject.SigmoidOut(ctx).Scale(ctx, 2).Reshape(ctx, 1, hc, numTokens)
	sum := residual.Add(ctx, b.Repeat4D(ctx, n, hc, numTokens, 1).Mul(ctx, w))
	ctx.Forward(sum)
	return sum
}

// pleBlock gates the n-gram embedding into the streams.
type pleBlock struct {
	Key       *nn.Linear  `gguf:"key"`
	Value     *nn.Linear  `gguf:"value"`
	NormKey   *nn.RMSNorm `gguf:"norm_key"`
	NormQuery *nn.RMSNorm `gguf:"norm_query"`
	NormConv  *nn.RMSNorm `gguf:"norm_conv"`
	Conv      *convKernel `gguf:"conv1d"`
}

func (p *pleBlock) forward(ctx ml.Context, emb, hidden ml.Tensor, cache *qwen4Cache, m *Model4) ml.Tensor {
	n, hc, numTokens := hidden.Dim(0), hidden.Dim(1), hidden.Dim(2)
	hcDim := n * hc
	eps := m.eps

	// both norms group by stream, with a gamma set per stream
	groupedNorm := func(x ml.Tensor, w *nn.RMSNorm) ml.Tensor {
		return x.Reshape(ctx, n, hc, numTokens).RMSNorm(ctx, nil, eps).Mul(ctx, w.Weight.Reshape(ctx, n, hc))
	}

	key := groupedNorm(p.Key.Forward(ctx, emb), p.NormKey)
	query := groupedNorm(hidden, p.NormQuery)

	// each stream's dot product, signed square root, sigmoid
	s := key.Mul(ctx, query).SumRows(ctx).Scale(ctx, 1/math.Sqrt(float64(n)))
	mag := s.Abs(ctx).Clamp(ctx, 1e-6, float32(math.Inf(1))).Sqrt(ctx)
	gate := s.Sgn(ctx).Mul(ctx, mag).SigmoidOut(ctx) // [1, hc, tokens]

	value := p.Value.Forward(ctx, emb).Reshape(ctx, n, 1, numTokens).Repeat4D(ctx, n, hc, numTokens, 1)
	gated := value.Mul(ctx, gate)

	normalized := groupedNorm(gated.Reshape(ctx, hcDim, numTokens), p.NormConv)

	// a depthwise causal conv dilated by the n-gram size, over the history the earlier batches left
	nSeqTokens, nSeqs := numTokens, 1
	if cache.IsSupportedForBatch() && cache.seqTokens() > 0 && cache.numSeqs() > 0 {
		nSeqTokens, nSeqs = cache.seqTokens(), cache.numSeqs()
	}
	kernel, dilation := m.cfg.pleKernel, m.cfg.pleNGram
	hist := (kernel - 1) * dilation

	var state ml.Tensor
	for c := range m.cfg.pleChunks {
		part, err := cache.ConvState(ctx, cache.pleLayer(c))
		if err != nil {
			part = ctx.Input().Zeros(ml.DTypeF32, m.cfg.pleChunkSize, nSeqs)
		}
		part = part.Reshape(ctx, m.cfg.pleChunkSize, nSeqs)
		if state == nil {
			state = part
		} else {
			state = state.Concat(ctx, part, 0)
		}
	}
	x := normalized.Reshape(ctx, hcDim, nSeqTokens, nSeqs).Permute(ctx, 1, 0, 2, 3)
	padded := state.Reshape(ctx, hist, hcDim, nSeqs).Concat(ctx, x, 0) // [hist+tokens, hcDim, seqs]

	last := padded.Slice(ctx, 0, nSeqTokens, nSeqTokens+hist, 1).Contiguous(ctx).Reshape(ctx, hist*hcDim, nSeqs)
	for c := range m.cfg.pleChunks {
		size := m.cfg.pleChunkSize
		cache.UpdateConvState(ctx, cache.pleLayer(c), last.View(ctx, c*size*last.Stride(0), size, last.Stride(1), nSeqs).Contiguous(ctx))
	}

	w := p.Conv.Weight
	if w.DType() == ml.DTypeF16 {
		// llama.cpp's conv is a matmul with this f16 weight, which rounds its input to f16
		padded = padded.Cast(ctx, ml.DTypeF16)
	}
	padded = padded.Cast(ctx, ml.DTypeF32)
	w = w.Cast(ctx, ml.DTypeF32) // [kernel, hcDim]

	var y ml.Tensor
	for k := range kernel {
		xk := padded.View(ctx, k*dilation*padded.Stride(0), nSeqTokens, padded.Stride(1), hcDim, padded.Stride(2), nSeqs)
		term := xk.Mul(ctx, w.View(ctx, k*w.Stride(0), 1, w.Stride(1), hcDim))
		if y == nil {
			y = term
		} else {
			y = y.Add(ctx, term)
		}
	}
	conv := y.Permute(ctx, 1, 0, 2, 3).Contiguous(ctx).SILU(ctx).Reshape(ctx, n, hc, numTokens)

	return hidden.Add(ctx, gated.Add(ctx, conv))
}

// pleRows writes the PLE table rows of the token whose window is tokens: the token, then its predecessors.
// An n-gram's hash XORs each of its tokens times that token's multiplier, mod 2^64; each of its heads
// takes a row in its own range of the table.
func (c *qwen4Config) pleRows(window []int64, rows []int32) {
	for n := 2; n <= c.pleNGram; n++ {
		mixed := uint64(window[0]) * c.pleMults[0]
		for j := 1; j < n; j++ {
			mixed ^= uint64(window[j]) * c.pleMults[j]
		}
		for g := range c.plePerGram {
			h := (n-2)*c.plePerGram + g
			rows[h] = int32(mixed%c.pleVocabs[h] + c.pleOffsets[h])
		}
	}
}

// SetTokens records the batch's tokens and fills the PLE rows of the graph Forward built last.
func (m *Model4) SetTokens(inputs ml.Tensor, tokens []int32) {
	p := m.pending
	if p.rows == nil || p.inputs != inputs {
		return
	}
	m.pending.rows = nil

	cache := m.Cache.(*qwen4Cache)
	cache.mu.Lock()
	defer cache.mu.Unlock()
	for i, t := range tokens {
		cache.setToken(p.sequences[i], p.positions[i], t)
	}

	rows := make([]int32, m.cfg.pleHeads*len(tokens))
	window := make([]int64, m.cfg.pleNGram)
	for i, t := range tokens {
		// An EOS before the token, or a missing predecessor, ends its context: that position and
		// the ones before it read as EOS. The token's own EOS does not end its context.
		window[0] = int64(t)
		cut := false
		for s := 1; s < m.cfg.pleNGram; s++ {
			prev := int32(-1)
			if !cut {
				prev = cache.token(p.sequences[i], p.positions[i]-int32(s))
			}
			cut = cut || prev < 0 || prev == m.cfg.pleEOS
			if cut {
				prev = m.cfg.pleEOS
			}
			window[s] = int64(prev)
		}
		m.cfg.pleRows(window, rows[i*m.cfg.pleHeads:])
	}
	p.rows.FromInts(rows)
}

func (m *Model4) positions(ctx ml.Context, batch input.Batch) ml.Tensor {
	// M-RoPE [time, height, width, extra]; text sets the first three to the position
	n := len(batch.Positions)
	p := make([]int32, 4*n)
	for i, pos := range batch.Positions {
		p[i], p[n+i], p[2*n+i] = pos, pos, pos
	}
	return ctx.Input().FromInts(p, len(p))
}

func (m *Model4) Forward(ctx ml.Context, batch input.Batch) (ml.Tensor, error) {
	cache := m.Cache.(*qwen4Cache)
	numTokens := len(batch.Positions)
	positions := m.positions(ctx, batch)

	// the PLE rows hash the batch's tokens, which SetTokens receives before the graph computes
	var ple ml.Tensor
	if m.PLETable != nil {
		rows := ctx.Input().Empty(ml.DTypeI32, m.cfg.pleHeads*numTokens)
		m.pending.inputs, m.pending.rows = batch.Inputs, rows
		m.pending.positions, m.pending.sequences = batch.Positions, batch.Sequences
		ple = m.PLETable.Forward(ctx, rows).Reshape(ctx, m.PLETable.Weight.Dim(0)*m.cfg.pleHeads, numTokens)
	}

	hidden := m.TokenEmbedding.Forward(ctx, batch.Inputs)

	var qsa *qsaInputs
	if m.cfg.kpool > 0 {
		qsa = cache.qsaInputs(ctx, batch, m.cfg.kpool, m.cfg.idxTopK)
	}

	n, hc := m.hiddenSize, m.cfg.hc
	res := hidden.Reshape(ctx, n, 1, numTokens).Repeat4D(ctx, n, hc, numTokens, 1)

	m.Options.masks = nil
	for i, layer := range m.Layers {
		cache.SetLayer(i)

		if layer.PLE != nil {
			res = layer.PLE.forward(ctx, ple, res, cache, m)
		}

		cur, inject := layer.HCAttn.mix(ctx, res, m.eps)
		switch op := layer.Operator.(type) {
		case *GatedDeltaNet:
			var err error
			if cur, err = op.Forward(ctx, cur, nil, cache.HybridCache, m.Options); err != nil {
				return nil, err
			}
		case *qsaAttention:
			cur = op.forward(ctx, i, cur, positions, cache, qsa, m)
		}

		if i == len(m.Layers)-1 && batch.Outputs != nil {
			// what follows is per token, so keep the rows that produce output
			cur = cur.Rows(ctx, batch.Outputs)
			inject = inject.Rows(ctx, batch.Outputs)
			res = res.Reshape(ctx, n*hc, numTokens).Rows(ctx, batch.Outputs).Reshape(ctx, n, hc, batch.Outputs.Dim(0))
		}
		res = hcCombine(ctx, res, cur, inject)

		cur, inject = layer.HCFFN.mix(ctx, res, m.eps)
		res = hcCombine(ctx, res, layer.MLP.Forward(ctx, cur, m.Options), inject)
	}

	cur, _ := m.HCHead.mix(ctx, res, m.eps)
	return m.Output.Forward(ctx, cur), nil
}

func (m *Model4) Shift(ctx ml.Context, layer int, key, shift ml.Tensor) (ml.Tensor, error) {
	if layer >= len(m.Layers) {
		// the indexer keys are cached raw: their rotation follows pooling
		return key, nil
	}
	return m.applyRotaryPositionEmbeddings(ctx, key, shift.Repeat(ctx, 1, 4).Reshape(ctx, -1)), nil
}

// qwen4Pretokenizer is llama.cpp's qwen35 pre-tokenizer, which qwen4 uses: unlike qwen35's
// here, it keeps combining marks in their word.
const qwen4Pretokenizer = `(?:'[sS]|'[tT]|'[rR][eE]|'[vV][eE]|'[mM]|'[lL][lL]|'[dD])|[^\r\n\p{L}\p{N}]?[\p{L}\p{M}]+|\p{N}| ?[^\s\p{L}\p{M}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+`

func New4(c fs.Config) (model.Model, error) {
	numLayers := int(c.Uint("block_count")) - int(c.Uint("nextn_predict_layers"))

	isRecurrent := c.Bools("attention.recurrent_layers")
	if len(isRecurrent) < numLayers {
		interval := int(cmp.Or(c.Uint("full_attention_interval"), 4))
		isRecurrent = make([]bool, numLayers)
		for i := range isRecurrent {
			isRecurrent[i] = (i+1)%interval != 0
		}
	}
	isRecurrent = isRecurrent[:numLayers]

	cfg := qwen4Config{
		hc:       int(c.Uint("hyper_connection.count")),
		idxHeads: int(c.Uint("attention.indexer.head_count")),
		idxDim:   int(c.Uint("attention.indexer.key_length")),
		idxTopK:  int(c.Uint("attention.indexer.top_k")),
		compress: make([]int, numLayers),
		pleLayer: -1,
	}
	if cfg.hc < 2 {
		return nil, fmt.Errorf("qwen4: hyper_connection.count must be at least 2, got %d", cfg.hc)
	}
	for i, r := range c.Ints("attention.compress_ratios") {
		if r == 0 || i >= numLayers {
			continue
		}
		if cfg.kpool != 0 && int(r) != cfg.kpool {
			return nil, fmt.Errorf("qwen4: QSA layers must share one compress ratio, got %d and %d", cfg.kpool, r)
		}
		cfg.kpool, cfg.compress[i] = int(r), int(r)
	}
	if cfg.kpool == 1 || (cfg.kpool > 0 && (cfg.idxTopK == 0 || cfg.idxTopK%cfg.kpool != 0)) {
		return nil, fmt.Errorf("qwen4: QSA needs a compress ratio above 1 that divides top_k, got %d and %d", cfg.kpool, cfg.idxTopK)
	}

	layers := make([]qwen4Layer, numLayers)
	for i := range layers {
		if isRecurrent[i] {
			layers[i].Operator = &GatedDeltaNet{Layer: i}
		} else {
			layers[i].Operator = &qsaAttention{}
		}
	}

	opts := &Options{
		hiddenSize:       int(c.Uint("embedding_length")),
		numHeads:         int(c.Uint("attention.head_count")),
		numKVHeads:       int(c.Uint("attention.head_count_kv")),
		keyLength:        int(c.Uint("attention.key_length")),
		valueLength:      int(c.Uint("attention.value_length")),
		ropeDim:          int(c.Uint("rope.dimension_count")),
		eps:              c.Float("attention.layer_norm_rms_epsilon"),
		ropeBase:         c.Float("rope.freq_base"),
		ropeScale:        c.Float("rope.scaling.factor", 1),
		attentionScale:   float64(c.Float("attention.scale")),
		numExperts:       int(c.Uint("expert_count")),
		numExpertsUsed:   int(c.Uint("expert_used_count")),
		normTopKProb:     c.Bool("norm_top_k_prob", true),
		ssmDInner:        int(c.Uint("ssm.inner_size")),
		ssmDState:        int(c.Uint("ssm.state_size")),
		ssmNGroup:        int(c.Uint("ssm.group_count")),
		ssmDtRank:        int(c.Uint("ssm.time_step_rank")),
		convKernelSize:   int(c.Uint("ssm.conv_kernel")),
		vHeadReordered:   c.Bool("ssm.v_head_reordered", true),
		isRecurrent:      isRecurrent,
		mropeInterleaved: true,
		sigmoidNormGate:  true,
	}
	for _, s := range c.Ints("rope.dimension_sections") {
		if len(opts.mropeSections) < 4 {
			opts.mropeSections = append(opts.mropeSections, int(s))
		}
	}
	if opts.numExperts == 0 || opts.ssmDtRank == 0 || opts.ssmDState == 0 {
		return nil, fmt.Errorf("qwen4: missing MoE or SSM config")
	}

	convDim := opts.convKernelSize - 1
	convChannels := opts.ssmDInner + 2*opts.ssmNGroup*opts.ssmDState
	headVDim := opts.ssmDInner / opts.ssmDtRank
	if headVDim != opts.ssmDState {
		return nil, fmt.Errorf("qwen4: headKDim (%d) != headVDim (%d) not supported", opts.ssmDState, headVDim)
	}

	if pleLayers := c.Ints("ple.layers"); len(pleLayers) > 0 {
		if len(pleLayers) > 1 {
			return nil, fmt.Errorf("qwen4: only one PLE layer is supported, got %d", len(pleLayers))
		}
		cfg.pleLayer = int(pleLayers[0])
		if cfg.pleLayer >= numLayers || !isRecurrent[cfg.pleLayer] {
			return nil, fmt.Errorf("qwen4: PLE layer %d is not a linear attention layer", cfg.pleLayer)
		}
		cfg.pleNGram = int(c.Uint("ple.ngram_size"))
		cfg.plePerGram = int(c.Uint("ple.heads_per_ngram"))
		cfg.pleHeads = (cfg.pleNGram - 1) * cfg.plePerGram
		cfg.pleKernel = int(c.Uint("ple.conv_kernel"))
		cfg.pleEOS = int32(c.Uint("ple.eos_token_id"))

		u64, ok := c.(interface {
			Uint64s(string, ...[]uint64) []uint64
		})
		if !ok {
			return nil, fmt.Errorf("qwen4: config %T reads no uint64 arrays", c)
		}
		cfg.pleMults = u64.Uint64s("ple.layer_multipliers")
		cfg.pleOffsets = u64.Uint64s("ple.head_offsets")
		cfg.pleVocabs = u64.Uint64s("ple.head_vocab_sizes")
		if cfg.pleNGram < 2 || cfg.pleKernel < 1 || len(cfg.pleMults) < cfg.pleNGram ||
			len(cfg.pleOffsets) < cfg.pleHeads || len(cfg.pleVocabs) < cfg.pleHeads || slices.Contains(cfg.pleVocabs[:cfg.pleHeads], 0) {
			return nil, fmt.Errorf("qwen4: invalid PLE config")
		}

		// the conv history takes whole cache layers of conv state
		history := (cfg.pleKernel - 1) * cfg.pleNGram * cfg.hc * opts.hiddenSize
		cfg.pleChunkSize = convDim * convChannels
		if cfg.pleChunkSize == 0 || history%cfg.pleChunkSize != 0 {
			return nil, fmt.Errorf("qwen4: PLE conv history (%d) does not fill whole conv states (%d)", history, cfg.pleChunkSize)
		}
		cfg.pleChunks = history / cfg.pleChunkSize
	}

	m := &Model4{
		BytePairEncoding: model.NewBytePairEncoding(
			&model.Vocabulary{
				Values: c.Strings("tokenizer.ggml.tokens"),
				Types:  c.Ints("tokenizer.ggml.token_type"),
				Merges: c.Strings("tokenizer.ggml.merges"),
				AddBOS: c.Bool("tokenizer.ggml.add_bos_token", false),
				BOS:    []int32{int32(c.Uint("tokenizer.ggml.bos_token_id"))},
				AddEOS: c.Bool("tokenizer.ggml.add_eos_token", false),
				EOS: append(
					[]int32{int32(c.Uint("tokenizer.ggml.eos_token_id"))},
					c.Ints("tokenizer.ggml.eos_token_ids")...,
				),
			},
			qwen4Pretokenizer,
		),
		Layers:  layers,
		Options: opts,
		cfg:     cfg,
	}

	pleLayer := max(cfg.pleLayer, 0)
	pooledBase := 2*numLayers + cfg.pleChunks
	m.Cache = &qwen4Cache{
		HybridCache: &HybridCache{Recurrent: kvcache.NewRecurrentCache(kvcache.RecurrentConfig{
			Shift:               m.Shift,
			ConvDim:             convDim,
			ConvChannels:        convChannels,
			RecurrentStateSize:  headVDim * headVDim * opts.ssmDtRank,
			CheckpointLogPrefix: "qwen4",
			// the indexer and block keys and the PLE history sit on their layer's device
			DeviceLayer: func(layer int) int {
				switch {
				case layer < numLayers:
					return layer
				case layer < 2*numLayers:
					return layer - numLayers
				case layer >= pooledBase:
					return layer - pooledBase
				default:
					return pleLayer
				}
			},
		})},
		numLayers:  numLayers,
		pooledBase: pooledBase,
		tokens:     make(map[int][]int32),
		pooled:     make(map[int]int),
	}
	return m, nil
}

var (
	_ model.Model       = (*Model4)(nil)
	_ model.TokenInputs = (*Model4)(nil)
)

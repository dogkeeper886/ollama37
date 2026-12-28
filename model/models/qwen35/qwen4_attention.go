package qwen35

import (
	"math"

	"github.com/ollama/ollama/ml"
	"github.com/ollama/ollama/ml/nn"
)

// indexer scores the blocks of cached cells for QSA.
type indexer struct {
	KProj *nn.Linear  `gguf:"k_proj"`
	KNorm *nn.RMSNorm `gguf:"k_norm"`
	QProj *nn.Linear  `gguf:"q_proj"`
	QNorm *nn.RMSNorm `gguf:"q_norm"`
}

// qsaAttention is qwen3.5's gated full attention, over the cells the indexer keeps.
type qsaAttention struct {
	Query     *nn.Linear  `gguf:"attn_q"` // [query | gate] per head
	QueryNorm *nn.RMSNorm `gguf:"attn_q_norm"`
	Key       *nn.Linear  `gguf:"attn_k"`
	KeyNorm   *nn.RMSNorm `gguf:"attn_k_norm"`
	Value     *nn.Linear  `gguf:"attn_v"`
	Output    *nn.Linear  `gguf:"attn_output"`
	Indexer   *indexer    `gguf:"indexer"`
}

func (a *qsaAttention) forward(ctx ml.Context, layer int, hidden, positions ml.Tensor, cache *qwen4Cache, qsa *qsaInputs, m *Model4) ml.Tensor {
	opts := m.Options
	numTokens := hidden.Dim(1)

	// the indexer reads the same input as the query, key and value
	var selIdx, selMask ml.Tensor
	if a.Indexer != nil && m.cfg.compress[layer] > 0 {
		selIdx, selMask = a.Indexer.selection(ctx, layer, hidden, positions, cache, qsa, m)
	}

	headDim := opts.headDim()
	qFull := a.Query.Forward(ctx, hidden).Reshape(ctx, headDim*2, opts.numHeads, numTokens)
	query := qFull.Slice(ctx, 0, 0, headDim, 1).Contiguous(ctx, headDim, opts.numHeads, numTokens)
	gate := qFull.Slice(ctx, 0, headDim, headDim*2, 1).Contiguous(ctx, headDim*opts.numHeads, numTokens)

	key := a.Key.Forward(ctx, hidden)
	key = key.Reshape(ctx, headDim, key.Dim(0)/headDim, numTokens)
	value := a.Value.Forward(ctx, hidden).Reshape(ctx, headDim, key.Dim(1), numTokens)

	query = opts.applyRotaryPositionEmbeddings(ctx, a.QueryNorm.Forward(ctx, query, opts.eps), positions)
	key = opts.applyRotaryPositionEmbeddings(ctx, a.KeyNorm.Forward(ctx, key, opts.eps), positions)

	ctx.Forward(query, key, value)
	cache.SetLayer(layer)
	cache.Put(ctx, key, value)
	key, value, mask := cache.Get(ctx)

	scale := opts.attentionScale
	if scale == 0 {
		scale = 1 / math.Sqrt(float64(headDim))
	}

	var out ml.Tensor
	if selIdx != nil {
		// Decode sparse indexed attention (#744): reads only the selected K/V rows directly.
		out = query.(ml.QSAOps).QSAAttn(ctx, key, value, selIdx, scale, cache.PermutedV())
	} else {
		if selMask != nil {
			if pad := mask.Dim(0) - selMask.Dim(0); pad > 0 {
				selMask = selMask.Pad(ctx, pad, 0, 0, 0)
			}
			if selMask.DType() != mask.DType() {
				selMask = selMask.Cast(ctx, mask.DType())
			}
			mask = selMask
		}
		out = query.(ml.ScaledDotProductAttention).ScaledDotProductAttention(ctx, key, value, mask, nil, scale)
	}
	out = out.Reshape(ctx, headDim*opts.numHeads, numTokens).Mul(ctx, gate.SigmoidOut(ctx))
	return a.Output.Forward(ctx, out)
}

// selection stores the batch's indexer keys and returns either the selected cell indices
// [kpool*numTop+kpool-1, 1] (decode) or an F16 attention mask [length, tokens] (prefill),
// or (nil, nil) when the cache's causal mask is the selection.
func (ix *indexer) selection(ctx ml.Context, layer int, hidden, positions ml.Tensor, cache *qwen4Cache, qsa *qsaInputs, m *Model4) (ml.Tensor, ml.Tensor) {
	opts := m.Options
	dim, heads, kpool := m.cfg.idxDim, m.cfg.idxHeads, m.cfg.kpool
	numTokens := hidden.Dim(1)

	// the keys are cached raw, since pooling comes before the norm and the rotation.
	// The value slot holds one element a token: the indexer reads only keys.
	key := ix.KProj.Forward(ctx, hidden).Reshape(ctx, dim, 1, numTokens)
	cache.SetLayer(cache.indexerLayer(layer))
	cache.Put(ctx, key, key.View(ctx, 0, 1, key.Stride(1), 1, key.Stride(2), numTokens))
	if qsa == nil {
		return nil, nil
	}
	keys, _, _ := cache.Get(ctx)
	keys = keys.Reshape(ctx, dim, keys.Dim(2))

	// a block's key is the mean of its cells' keys, normed and rotated to its first position. The pass
	// computes the keys of the blocks qsa names fresh; the cache holds every block's key, at its type as
	// llama.cpp's does, in the block's last cell of another layer.
	numFresh := qsa.numFresh
	rows := keys.Rows(ctx, qsa.freshMembers).Reshape(ctx, dim, kpool, numFresh)
	fresh := rows.View(ctx, 0, dim, rows.Stride(2), numFresh).Contiguous(ctx)
	for i := 1; i < kpool; i++ {
		fresh = fresh.Add(ctx, rows.View(ctx, i*rows.Stride(1), dim, rows.Stride(2), numFresh))
	}
	fresh = ix.KNorm.Forward(ctx, fresh.Scale(ctx, 1/float64(kpool)), opts.eps)
	fresh = opts.applyRotaryPositionEmbeddings(ctx, fresh.Reshape(ctx, dim, 1, numFresh), qsa.freshPositions)

	// Put places the layer and fills the batch's cells, which SetRows then overwrites where a block ends
	cache.SetLayer(cache.pooledLayer(layer))
	cache.Put(ctx, key, key.View(ctx, 0, 1, key.Stride(1), 1, key.Stride(2), numTokens))
	held, _, _ := cache.Get(ctx)
	held = held.Reshape(ctx, dim, held.Dim(2)).SetRows(ctx, fresh.Reshape(ctx, dim, numFresh), qsa.freshSlots)

	q := ix.QProj.Forward(ctx, hidden).Reshape(ctx, dim, heads, numTokens)
	q = opts.applyRotaryPositionEmbeddings(ctx, ix.QNorm.Forward(ctx, q, opts.eps), positions)

	// Fused indexer score (#744): reads held[:, slots[p]] directly, applies ReLU head sum, 1/sqrt(dim) scale, and mask.
	score := held.(ml.QSAOps).QSAIndexScore(ctx, qsa.slots, q, qsa.mask)
	top := score.TopK(ctx, qsa.numTop)

	if numTokens == 1 {
		return top.(ml.QSAOps).QSASelect(ctx, score, qsa.cells, qsa.tail, 0), nil
	}
	return nil, top.(ml.QSAOps).QSASelect(ctx, score, qsa.cells, qsa.tail, qsa.length)
}

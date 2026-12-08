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
	var sel ml.Tensor
	if a.Indexer != nil && m.cfg.compress[layer] > 0 {
		sel = a.Indexer.selection(ctx, layer, hidden, positions, cache, qsa, m)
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
	if sel != nil {
		if pad := mask.Dim(1) - sel.Dim(1); pad > 0 {
			sel = sel.Pad(ctx, 0, pad, 0, 0)
		}
		if sel.DType() != mask.DType() {
			sel = sel.Cast(ctx, mask.DType())
		}
		mask = sel
	}

	scale := opts.attentionScale
	if scale == 0 {
		scale = 1 / math.Sqrt(float64(headDim))
	}
	out := query.(ml.ScaledDotProductAttention).ScaledDotProductAttention(ctx, key, value, mask, nil, scale)
	out = out.Reshape(ctx, headDim*opts.numHeads, numTokens).Mul(ctx, gate.SigmoidOut(ctx))
	return a.Output.Forward(ctx, out)
}

// selection stores the batch's indexer keys and returns the attention mask [cells, tokens] that keeps
// each token's top blocks and tail, or nil when the cache's causal mask is the selection.
func (ix *indexer) selection(ctx ml.Context, layer int, hidden, positions ml.Tensor, cache *qwen4Cache, qsa *qsaInputs, m *Model4) ml.Tensor {
	opts := m.Options
	dim, heads, kpool := m.cfg.idxDim, m.cfg.idxHeads, m.cfg.kpool
	numTokens := hidden.Dim(1)

	// the keys are cached raw, since pooling comes before the norm and the rotation.
	// The value slot holds one element a token: the indexer reads only keys.
	key := ix.KProj.Forward(ctx, hidden).Reshape(ctx, dim, 1, numTokens)
	cache.SetLayer(cache.indexerLayer(layer))
	cache.Put(ctx, key, key.View(ctx, 0, 1, key.Stride(1), 1, key.Stride(2), numTokens))
	if qsa == nil {
		return nil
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
	pooled := held.Rows(ctx, qsa.slots) // [dim, numPools]

	q := ix.QProj.Forward(ctx, hidden).Reshape(ctx, dim, heads, numTokens)
	q = opts.applyRotaryPositionEmbeddings(ctx, ix.QNorm.Forward(ctx, q, opts.eps), positions)

	// a block scores the rectified dot products of its key with the token's heads, summed, over sqrt(dim)
	scores := pooled.Mulmat(ctx, q.Reshape(ctx, dim, heads*numTokens)).RELU(ctx).Reshape(ctx, qsa.numPools, heads, numTokens)
	score := scores.View(ctx, 0, qsa.numPools, scores.Stride(2), numTokens).Contiguous(ctx)
	for h := 1; h < heads; h++ {
		score = score.Add(ctx, scores.View(ctx, h*scores.Stride(1), qsa.numPools, scores.Stride(2), numTokens))
	}
	score = score.Scale(ctx, 1/math.Sqrt(float64(dim))).Add(ctx, qsa.mask)

	top := score.TopK(ctx, qsa.numTop) // [numTop, tokens]
	picked := qsa.cells.Rows(ctx, top.Contiguous(ctx, qsa.numTop*numTokens)).Reshape(ctx, kpool*qsa.numTop, numTokens)

	// A token that sees fewer blocks than numTop picks unseen ones, which score -inf where a seen one scores
	// at least 0. Their cells go to the dump row past the view, which the scatter then drops.
	live := score.Reshape(ctx, 1, qsa.numPools, numTokens).Rows(ctx, top).Add(ctx, qsa.one).Clamp(ctx, 0, 1)
	live = live.Repeat4D(ctx, kpool, qsa.numTop, numTokens, 1).Reshape(ctx, kpool*qsa.numTop, numTokens)
	picked = picked.Sub(ctx, qsa.dump).Mul(ctx, live).Add(ctx, qsa.dump)

	idx := picked.Concat(ctx, qsa.tail, 0).Cast(ctx, ml.DTypeI32) // [kpool*numTop+kpool-1, tokens]
	sel := qsa.unseen.Repeat4D(ctx, 1, qsa.length+1, numTokens, 1).SetRows(ctx, qsa.zeros, idx)
	return sel.View(ctx, 0, qsa.length, sel.Stride(2), numTokens).Contiguous(ctx)
}

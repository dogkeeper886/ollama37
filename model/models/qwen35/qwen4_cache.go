package qwen35

import (
	"cmp"
	"fmt"
	"maps"
	"math"
	"slices"
	"sync"

	"github.com/ollama/ollama/kvcache"
	"github.com/ollama/ollama/ml"
	"github.com/ollama/ollama/model/input"
)

// qwen4Cache is the hybrid cache plus what qwen4 keeps besides keys, values and DeltaNet states:
// each QSA layer's indexer keys, its block keys and the PLE conv history, in cache layers past
// the model's, and each sequence's tokens, which the PLE n-gram hash reads back.
type qwen4Cache struct {
	*HybridCache

	// numLayers is the trunk's layer count: layer i's indexer keys sit in cache layer
	// numLayers+i, the PLE conv history in the layers from 2*numLayers on, and layer i's
	// block keys in cache layer pooledBase+i, past the history.
	numLayers  int
	pooledBase int
	reserve    bool

	mu     sync.Mutex
	tokens map[int][]int32 // each sequence's token at each position, -1 where unknown
	pooled map[int]int     // each sequence's leading blocks whose keys the cache holds
}

func (c *qwen4Cache) indexerLayer(layer int) int { return c.numLayers + layer }

func (c *qwen4Cache) pleLayer(chunk int) int { return 2*c.numLayers + chunk }

func (c *qwen4Cache) pooledLayer(layer int) int { return c.pooledBase + layer }

func (c *qwen4Cache) StartForward(ctx ml.Context, batch input.Batch, reserve bool) error {
	c.reserve = reserve
	return c.HybridCache.StartForward(ctx, batch, reserve)
}

func (c *qwen4Cache) Remove(seq int, beginIndex, endIndex int32) error {
	if err := c.HybridCache.Remove(seq, beginIndex, endIndex); err != nil {
		return err
	}

	c.mu.Lock()
	defer c.mu.Unlock()
	delete(c.pooled, seq)
	// the positions past the removed ones move down, as the attention cache shifts them
	if t := c.tokens[seq]; int(beginIndex) < len(t) {
		c.tokens[seq] = append(t[:beginIndex], t[min(int(endIndex), len(t)):]...)
	}
	return nil
}

func (c *qwen4Cache) CopyPrefix(srcSeq, dstSeq int, prefixLen int32) {
	c.HybridCache.CopyPrefix(srcSeq, dstSeq, prefixLen)

	c.mu.Lock()
	defer c.mu.Unlock()
	delete(c.pooled, dstSeq)
	src := c.tokens[srcSeq]
	c.tokens[dstSeq] = slices.Clone(src[:min(int(prefixLen), len(src))])
}

// qwen4Snapshot carries a sequence's tokens along with its cache.
type qwen4Snapshot struct {
	kvcache.Snapshot
	tokens []int32
}

func (c *qwen4Cache) Snapshot(seq int) (kvcache.Snapshot, error) {
	s, err := c.HybridCache.Snapshot(seq)
	if err != nil {
		return nil, err
	}

	c.mu.Lock()
	defer c.mu.Unlock()
	t := c.tokens[seq]
	return &qwen4Snapshot{Snapshot: s, tokens: slices.Clone(t[:min(int(s.Len()), len(t))])}, nil
}

func (c *qwen4Cache) RestoreSnapshot(seq int, snap kvcache.Snapshot) error {
	s, ok := snap.(*qwen4Snapshot)
	if !ok {
		return fmt.Errorf("%w: snapshot %T", kvcache.ErrNotSupported, snap)
	}
	if err := c.HybridCache.RestoreSnapshot(seq, s.Snapshot); err != nil {
		return err
	}

	c.mu.Lock()
	defer c.mu.Unlock()
	delete(c.pooled, seq)
	c.tokens[seq] = slices.Clone(s.tokens)
	return nil
}

// setToken and token need c.mu held.
func (c *qwen4Cache) setToken(seq int, pos, token int32) {
	t := c.tokens[seq]
	for int32(len(t)) <= pos {
		t = append(t, -1)
	}
	t[pos] = token
	c.tokens[seq] = t
}

func (c *qwen4Cache) token(seq int, pos int32) int32 {
	if t := c.tokens[seq]; pos >= 0 && int(pos) < len(t) {
		return t[pos]
	}
	return -1
}

// qsaInputs holds what each QSA layer of a forward pass reads. Each sequence's cells, by position, form
// blocks of kpool from its first cell. A token sees the blocks wholly at or before it, and keeps the cells
// of its own incomplete block, the tail. Its attention keeps the cells of the topK/kpool blocks it sees
// that score highest, and its tail.
type qsaInputs struct {
	length   int // cells in the view the cache's Get returns; the scatter drops slots into a row past them
	numPools int
	numTop   int

	cells ml.Tensor // F32 [kpool, numPools]: each block's cells, for the selection arithmetic
	slots ml.Tensor // I32 [numPools]: each block's last cell, where the cache holds its key
	mask  ml.Tensor // F32 [numPools, tokens]: 0 where the token sees the block, -inf elsewhere
	tail  ml.Tensor // F32 [kpool-1, tokens]: the cells of the token's tail, length where it has fewer

	// the blocks whose keys the pass computes: new ones, ones the batch writes to, and all of a
	// sequence's after the cache lost track of them
	numFresh       int
	freshMembers   ml.Tensor // I32 [kpool*numFresh]: their cells
	freshPositions ml.Tensor // I32 [4*numFresh]: their first positions, for M-RoPE
	freshSlots     ml.Tensor // I32 [numFresh]: their last cells

	one, dump ml.Tensor // F32 scalars: 1, and length
	unseen    ml.Tensor // F32 [1, length+1, 1] of -inf: the mask before the kept cells are cleared
	zeros     ml.Tensor // F32 [1, kpool*numTop+kpool-1, tokens]: what the kept cells are set to
}

// qsaInputs returns nil when no sequence has more than topK/kpool blocks: every token then keeps every
// block it sees and its tail, all the cells before it, so the cache's causal mask is the selection.
func (c *qwen4Cache) qsaInputs(ctx ml.Context, batch input.Batch, kpool, topK int) *qsaInputs {
	var length int
	var members, first, slots []int32
	var fresh []int                      // the blocks whose keys the pass computes
	held := make(map[int]int)            // each sequence's blocks once the pass ran
	start := make(map[int]int)           // each sequence's first block
	orders := make(map[int][]int32)      // each sequence's cells by position
	ranks := make(map[int]map[int32]int) // each sequence's positions' ranks in that order
	for _, seq := range batch.Sequences {
		if _, ok := orders[seq]; ok {
			continue
		}

		pos := c.CellPositions(seq)
		length = len(pos)
		var order []int32
		for j, p := range pos {
			if p >= 0 {
				order = append(order, int32(j))
			}
		}
		slices.SortFunc(order, func(a, b int32) int { return cmp.Compare(pos[a], pos[b]) })

		rank := make(map[int32]int, len(order))
		for r, j := range order {
			rank[pos[j]] = r
		}

		// the batch writes the ranks from low on, so the blocks that reach low change
		low := len(order)
		for i, s := range batch.Sequences {
			if r, ok := rank[batch.Positions[i]]; ok && s == seq {
				low = min(low, r)
			}
		}

		c.mu.Lock()
		valid := c.pooled[seq]
		c.mu.Unlock()
		start[seq] = len(first)
		for b := 0; b+kpool <= len(order); b += kpool {
			if b/kpool >= valid || b+kpool > low {
				fresh = append(fresh, len(first))
			}
			members = append(members, order[b:b+kpool]...)
			first = append(first, pos[order[b]])
			slots = append(slots, order[b+kpool-1])
		}
		held[seq] = len(first) - start[seq]
		orders[seq], ranks[seq] = order, rank
	}

	if c.reserve {
		// size the graph for a full cache, computing every block's key
		members = make([]int32, length/kpool*kpool)
		first = make([]int32, length/kpool)
		slots = make([]int32, length/kpool)
		fresh = make([]int, length/kpool)
		for b := range fresh {
			fresh[b] = b
		}
	}

	numPools, numTokens := len(first), len(batch.Positions)
	if numPools <= topK/kpool {
		return nil
	}
	if len(fresh) == 0 {
		// recompute the last block, so the graph keeps its shape between the passes that add one
		fresh = []int{numPools - 1}
	}
	if !c.reserve {
		c.mu.Lock()
		maps.Copy(c.pooled, held)
		c.mu.Unlock()
	}

	cells := make([]float32, len(members))
	for i, j := range members {
		cells[i] = float32(j)
	}

	numFresh := len(fresh)
	freshMembers := make([]int32, 0, kpool*numFresh)
	freshPositions := make([]int32, 4*numFresh)
	freshSlots := make([]int32, numFresh)
	for i, b := range fresh {
		freshMembers = append(freshMembers, members[b*kpool:(b+1)*kpool]...)
		p := first[b]
		freshPositions[i], freshPositions[numFresh+i], freshPositions[2*numFresh+i] = p, p, p
		freshSlots[i] = slots[b]
	}

	negInf := float32(math.Inf(-1))
	mask := make([]float32, numPools*numTokens)
	for i := range mask {
		mask[i] = negInf
	}
	tail := make([]float32, (kpool-1)*numTokens)
	for i := range tail {
		tail[i] = float32(length)
	}
	for i, seq := range batch.Sequences {
		r, ok := ranks[seq][batch.Positions[i]]
		if !ok {
			continue
		}
		for b := range (r + 1) / kpool {
			mask[i*numPools+start[seq]+b] = 0
		}
		for k := range (r + 1) % kpool {
			tail[i*(kpool-1)+k] = float32(orders[seq][r-k])
		}
	}

	unseen := make([]float32, length+1)
	for i := range unseen {
		unseen[i] = negInf
	}

	numTop := topK / kpool
	in := ctx.Input()
	return &qsaInputs{
		length:   length,
		numPools: numPools,
		numTop:   numTop,
		cells:    in.FromFloats(cells, kpool, numPools),
		slots:    in.FromInts(slots, numPools),
		mask:     in.FromFloats(mask, numPools, numTokens),

		numFresh:       numFresh,
		freshMembers:   in.FromInts(freshMembers, len(freshMembers)),
		freshPositions: in.FromInts(freshPositions, len(freshPositions)),
		freshSlots:     in.FromInts(freshSlots, numFresh),

		tail:   in.FromFloats(tail, kpool-1, numTokens),
		one:    in.FromFloats([]float32{1}, 1),
		dump:   in.FromFloats([]float32{float32(length)}, 1),
		unseen: in.FromFloats(unseen, 1, length+1, 1),
		zeros:  in.Zeros(ml.DTypeF32, 1, kpool*numTop+kpool-1, numTokens),
	}
}

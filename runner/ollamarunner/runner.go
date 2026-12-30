package ollamarunner

import (
	"bytes"
	"context"
	"encoding/json"
	"errors"
	"flag"
	"fmt"
	"hash/maphash"
	"image"
	"log"
	"log/slog"
	"math"
	"net"
	"net/http"
	"os"
	"reflect"
	"regexp"
	"runtime"
	"strconv"
	"strings"
	"sync"
	"time"
	"unicode/utf8"

	"golang.org/x/image/bmp"
	"golang.org/x/sync/semaphore"

	"github.com/ollama/ollama/api"
	"github.com/ollama/ollama/envconfig"
	"github.com/ollama/ollama/fs/ggml"
	"github.com/ollama/ollama/kvcache"
	"github.com/ollama/ollama/llm"
	"github.com/ollama/ollama/logutil"
	"github.com/ollama/ollama/ml"
	"github.com/ollama/ollama/ml/nn/pooling"
	"github.com/ollama/ollama/model"
	"github.com/ollama/ollama/model/input"
	"github.com/ollama/ollama/runner/common"
	"github.com/ollama/ollama/sample"

	_ "github.com/ollama/ollama/model/models"
)

type Sequence struct {
	// ctxs are used for allocating tensors that last the lifetime of the sequence, such as
	// multimodal embeddings
	ctxs []ml.Context

	// mmStore holds multimodal embeddings to mange memory and enable splitting across batches
	mmStore multimodalStore

	// batch index
	iBatch int

	// prompt inputs left to evaluate
	inputs []*input.Input

	// inputs that have been added to a batch but not yet submitted to Forward
	pendingInputs []*input.Input

	// tokens that have been generated but not returned yet (e.g. for stop sequences)
	pendingResponses []string

	// input cache being used by this sequence
	cache *InputCacheSlot

	// channel to send responses over
	responses chan string

	// channel to stop decoding (such as if the remote connection is closed)
	quit chan bool

	// number of tokens to predict
	numPredict int

	// sampler with transforms to run on generated logits
	sampler sample.Sampler

	// channel to send back the embedding if embedding only
	embedding chan []float32

	// stop sequences
	stop []string

	// number of inputs to keep at the beginning when shifting context window
	numKeep int32

	// true if an embedding are to be returned instead of text generation
	embeddingOnly bool

	// shift if context window is exceeded
	shift bool

	doneReason llm.DoneReason

	// Metrics
	startedAt, lastUpdatedAt time.Time
	processingDuration       time.Duration
	samplingDuration         time.Duration
	numPredicted             int
	numPromptInputs          int
	numCached                int

	// numPrefilled counts prompt tokens this sequence actually pushed through a
	// batch. It is not numPromptInputs, which is the whole prompt as it arrived —
	// a prefix served from the cache costs no compute, so counting it would report
	// a prefill rate the hardware never achieved.
	numPrefilled int

	// progress emits the prefill/decode progress lines to the log
	progress common.Progress

	// MTP drafting (#461): the drafts queued after the next input, the batch output where that input's
	// logits start, and the drafts this sequence proposed and the target accepted
	specDrafts                   []int32
	specFirst                    int
	draftProposed, draftAccepted int
}

// drafter is a model that drafts tokens with an MTP head (#461).
type drafter interface {
	DraftReady() bool
	LastHidden() ml.Tensor
	DraftStep(ctx ml.Context, seq int, token, pos int32, h []float32) (logits, hNext ml.Tensor, err error)
}

type NewSequenceParams struct {
	numPredict int
	stop       []string
	numKeep    int32
	sampler    sample.Sampler
	embedding  bool
	shift      bool
	truncate   bool
}

var errorInputTooLong = errors.New("the input length exceeds the context length")

func (s *Server) NewSequence(prompt string, images []llm.ImageData, params NewSequenceParams) (*Sequence, error) {
	s.ready.Wait()

	inputs, ctxs, mmStore, err := s.inputs(prompt, images)
	if err != nil {
		return nil, fmt.Errorf("failed to process inputs: %w", err)
	} else if len(inputs) == 0 {
		return nil, errors.New("no input provided")
	}

	if params.numKeep < 0 {
		params.numKeep = int32(len(inputs))
	}

	// Ensure that at least 1 input can be discarded during shift
	params.numKeep = min(params.numKeep, s.cache.numCtx-1)

	if int32(len(inputs)) > s.cache.numCtx {
		discard := int32(len(inputs)) - s.cache.numCtx

		if !params.truncate {
			return nil, errorInputTooLong
		}

		promptStart := params.numKeep + discard

		// If we need to truncate in the middle of a unbreakable batch, remove the entire batch
		sameBatch := 0
		for i, inp := range inputs {
			if sameBatch > 0 {
				sameBatch--

				if promptStart == int32(i) {
					promptStart++
				}
			} else if promptStart == int32(i) {
				break
			}

			if inp.SameBatch != 0 {
				if int32(i) < params.numKeep {
					return nil, fmt.Errorf("SameBatch may not be specified within numKeep (index: %v numKeep: %v SameBatch: %v)", i, params.numKeep, inp.SameBatch)
				}

				sameBatch = inp.SameBatch
			}
		}

		if promptStart >= int32(len(inputs)) {
			return nil, errors.New("entire prompt removed by truncation")
		}

		newInputs := inputs[:params.numKeep]
		newInputs = append(newInputs, inputs[promptStart:]...)

		slog.Warn("truncating input prompt", "limit", s.cache.numCtx, "prompt", len(inputs), "keep", params.numKeep, "new", len(newInputs))
		inputs = newInputs
	}

	// TODO(jessegross): Ingest cached history for grammar

	return &Sequence{
		ctxs:             ctxs,
		mmStore:          mmStore,
		inputs:           inputs,
		numPromptInputs:  len(inputs),
		numPredict:       params.numPredict,
		pendingResponses: make([]string, 0),
		responses:        make(chan string, 100),
		quit:             make(chan bool, 1),
		embedding:        make(chan []float32, 1),
		sampler:          params.sampler,
		embeddingOnly:    params.embedding,
		stop:             params.stop,
		numKeep:          params.numKeep,
		shift:            params.shift,
	}, nil
}

// inputs processes the prompt and images into a list of inputs
// by splitting the prompt on [img-<n>] tags, tokenizing text and
// decoding images
func (s *Server) inputs(prompt string, images []llm.ImageData) ([]*input.Input, []ml.Context, multimodalStore, error) {
	var inputs []*input.Input
	var ctxs []ml.Context
	var mmStore multimodalStore

	var parts []string
	var matches [][]string

	multimodalProcessor, visionModel := s.model.(model.MultimodalProcessor)

	if visionModel {
		re := regexp.MustCompile(`\[img-(\d+)\]`)
		parts = re.Split(prompt, -1)
		matches = re.FindAllStringSubmatch(prompt, -1)
		mmStore = newMultimodalStore()
	} else {
		parts = []string{prompt}
	}

	for i, part := range parts {
		// text - tokenize
		tokens, err := s.model.(model.TextProcessor).Encode(part, i == 0)
		if err != nil {
			return nil, nil, nil, err
		}

		for _, t := range tokens {
			inputs = append(inputs, &input.Input{Token: t})
		}

		// image - decode and store
		if i < len(matches) {
			n, _ := strconv.Atoi(matches[i][1])

			imageIndex := -1
			for j := range images {
				if images[j].ID == n {
					imageIndex = j
					break
				}
			}

			if imageIndex < 0 {
				return nil, nil, nil, fmt.Errorf("invalid image index: %d", n)
			}

			ctx := s.model.Backend().NewContext()
			runtime.SetFinalizer(ctx, func(c ml.Context) { c.Close() })
			ctxs = append(ctxs, ctx)
			imageEmbeddings, err := multimodalProcessor.EncodeMultimodal(ctx, images[imageIndex].Data)
			if err != nil {
				return nil, nil, nil, err
			}

			s.multimodalHash.Reset()
			_, _ = s.multimodalHash.Write(images[imageIndex].Data)
			imageHash := s.multimodalHash.Sum64()

			mmStore.addMultimodal(imageEmbeddings)

			inputs = append(inputs, &input.Input{Multimodal: imageEmbeddings, MultimodalHash: imageHash})
		}
	}

	if visionModel {
		var err error
		inputs, err = multimodalProcessor.PostTokenize(inputs)
		if err != nil {
			return nil, nil, nil, err
		}
	}

	return inputs, ctxs, mmStore, nil
}

type batchState struct {
	// id provides a counter for trace logging batches
	id int

	// ctx holds the backend context used for this batch
	ctx ml.Context

	// modelOutput holds the outputs from this batch
	modelOutput ml.Tensor

	// hidden holds the final-norm hidden states of the outputs, which MTP drafting starts from (#461)
	hidden ml.Tensor

	// batchInputs holds the input token pointers which may start as
	// placeholders later filled in before calling ctx.Compute
	batchInputs []*input.Input

	// batch contains the inputs for a model forward pass
	batch input.Batch

	// full set of seqs at the time this batch was initiated
	seqs []*Sequence

	// Signaled when this batches inputs are ready and compute can proceed
	inputsReadyCh chan struct{}

	// Signaling when Compute is about to begin on this batch, and
	// seqs have been updated to prepare for the next batch
	computeStartedCh chan struct{}

	// Signaled when this batches outputs are complete and the next batch can proceed
	outputsReadyCh chan struct{}
}

type Server struct {
	// modelPath is the location of the model to be loaded
	modelPath string

	// loadMu prevents more than one load attempt from occurring at a time
	loadMu sync.Mutex

	// lastLoad is the load request from the previous load attempt. Used to
	// detect if we can reuse an existing memory allocation.
	lastLoad llm.LoadRequest

	// is the server ready to process requests?
	// protects access to model and image
	ready sync.WaitGroup

	// loaded model
	model model.Model

	// status for external health reporting - loading, ready to serve, etc.
	status llm.ServerStatus

	// current progress on loading the model
	progress float32

	// telemetry tracks live in-flight progress and runner cache/MTP counters
	telemetry common.Telemetry

	// number of simultaneous requests to handle
	parallel int

	// maximum number of elements in a batch (per sequence)
	// TODO (jmorganca): make this n_batch
	batchSize int

	// drafts is how many MTP drafts each decode step checks (#461, OLLAMA_DRAFTS); 0 drafts nothing
	drafts int

	// whether flash attention is enabled for this model
	flashAttention bool

	// Simple counter used only for trace logging batches
	batchID int

	// protects access to everything below this line
	// this is context state needed for decoding
	mu sync.Mutex

	// indicates that data is ready for processing
	cond *sync.Cond

	// the list of simultaneous sequences being evaluated
	seqs []*Sequence

	// seqs can have a maximum of parallel entries, which
	// is enfoced by seqSem
	seqsSem *semaphore.Weighted

	// KV cache
	cache *InputCache

	// next sequence for prompt processing to avoid starvation
	nextSeq int

	// multimodalHash generates hashes for comparing equality
	// of non-text data
	multimodalHash maphash.Hash
}

func (s *Server) allNil() bool {
	for _, item := range s.seqs {
		if item != nil {
			return false
		}
	}
	return true
}

func flushPending(seq *Sequence) bool {
	joined := strings.Join(seq.pendingResponses, "")
	seq.pendingResponses = []string{}

	// Check if there are any partial UTF-8 characters remaining.
	// We already check and queue as we are generating but some may
	// still make it here:
	// - Sequence is ending, e.g. generation limit has been hit
	// - Invalid characters in the middle of a string
	// This is a stricter check to ensure we never output invalid Unicode.
	for !utf8.ValidString(joined) {
		joined = joined[:len(joined)-1]
	}

	if len(joined) == 0 {
		return true
	}

	select {
	case seq.responses <- joined:
		return true
	case <-seq.quit:
		return false
	}
}

func (s *Server) removeSequence(seqIndex int, reason llm.DoneReason) {
	seq := s.seqs[seqIndex]

	flushPending(seq)

	// Every termination lands here, so this is also the summary for a request whose
	// client hung up mid-generation. Embeddings have no decode phase to report, and a
	// sequence removed before it computed anything has nothing to say.
	if !seq.embeddingOnly && (seq.numPrefilled > 0 || seq.numPredicted > 0) {
		// Unlike the llama.cpp engine, neither duration accumulates as it goes here:
		// processingDuration and lastUpdatedAt are both written only when the first
		// token lands. Test lastUpdatedAt, not numPredicted — numPredicted is raised
		// in computeBatch's first loop, before the lock is dropped for Compute, and
		// forwardBatch can remove the sequence in that window (a num_predict limit,
		// or the context limit with shift off). Gating on numPredicted would then
		// subtract from the zero time and log decode_elapsed=-2562047h47m16.854s.
		prefillElapsed := seq.processingDuration
		var decodeElapsed time.Duration

		switch {
		case !seq.lastUpdatedAt.IsZero():
			decodeElapsed = seq.lastUpdatedAt.Sub(seq.startedAt) - seq.samplingDuration
		case !seq.startedAt.IsZero():
			prefillElapsed = time.Since(seq.startedAt)
		}

		common.SummaryWithCache(seqIndex, reason.String(), seq.numPromptInputs, seq.numCached, seq.numPrefilled, prefillElapsed,
			seq.numPredicted, decodeElapsed)
		if s.drafts > 0 {
			s.telemetry.RecordMTPDrafts(seq.draftProposed, seq.draftAccepted)
			slog.Info("mtp: drafts", "seq", seqIndex, "per_step", s.drafts, "proposed", seq.draftProposed, "accepted", seq.draftAccepted)
		}
	}
	s.telemetry.SeqDone(seqIndex)

	seq.doneReason = reason
	close(seq.responses)
	close(seq.embedding)
	seq.cache.InUse = false
	s.seqs[seqIndex] = nil
	s.seqsSem.Release(1)
}

// promptTail is how many inputs before a prompt's end a recurrent cache also
// takes a checkpoint, as llama-server does, for a request that prefills at
// least promptTailMinPrefill inputs. 960 skips the short speech-rewrite
// throughput prompt (879-891 tokens across recurrent models) while catching
// tool-calling prompts (~980+ tokens) whose next user turn strips earlier
// thinking (#734).
const (
	promptTail           = 4
	promptTailMinPrefill = 960
)

// keepFinishedInputs records on seq's slot the inputs this batch processes for
// it after seq finished: the token that ended a reply goes through the cache in
// the batch built while it was sampled. The next prompt that repeats them then
// resumes after them (#608). A slot another prompt took, or one whose inputs a
// stop sequence cut, is left alone.
func keepFinishedInputs(batch input.Batch, seq *Sequence) {
	slot := seq.cache
	if slot == nil || slot.InUse || len(seq.pendingInputs) == 0 {
		return
	}
	for i, id := range batch.Sequences {
		if id == slot.Id {
			if batch.Positions[i] == int32(len(slot.Inputs)) {
				slot.Inputs = append(slot.Inputs, seq.pendingInputs...)
			}
			break
		}
	}
	seq.pendingInputs = nil
}

// track batch state between forwardBatch, computeBatch and predictForwardBatch

func (s *Server) run(ctx context.Context) {
	s.ready.Wait()

	// MTP drafting sizes the next batch from this one's samples, so it computes in step (#461)
	supportsAsync := pooling.Type(s.model.Backend().Config().Uint("pooling_type")) == pooling.TypeNone && s.drafts == 0

	var previousBatch batchState
	for {
		select {
		case <-ctx.Done():
			return
		default:
			var err error
			nextBatch, err := s.forwardBatch(previousBatch)
			if err != nil {
				panic(err)
			}

			if supportsAsync {
				go s.computeBatch(nextBatch)
			} else {
				s.computeBatch(nextBatch)
			}

			previousBatch = nextBatch
		}
	}
}

// forwardBatch will calculate a batch.
func (s *Server) forwardBatch(pendingBatch batchState) (nextBatch batchState, err error) {
	// If we have a pending batch still processing, wait until Compute has started
	// before setting up the next batch so the seqs inputs are ready to receive their
	// token values and we get the correct input pointers for the batchInputs
	if pendingBatch.ctx != nil {
		logutil.Trace("forwardBatch waiting for compute to start", "pendingBatch.id", pendingBatch.id)
		<-pendingBatch.computeStartedCh
		logutil.Trace("forwardBatch compute started, setting up next batch", "pendingBatch.id", pendingBatch.id, "id", s.batchID)
		nextBatch.inputsReadyCh = pendingBatch.outputsReadyCh // Chain the ouputs from the pending batch to the next inputs batch
	} else {
		logutil.Trace("forwardBatch no pending batch detected", "batchID", s.batchID)
		// No pendingBatch, so the inputs will be ready in the seqs immediately
		nextBatch.inputsReadyCh = make(chan struct{}, 1)
		nextBatch.inputsReadyCh <- struct{}{}
	}

	s.mu.Lock()
	for s.allNil() {
		s.cond.Wait() // Wait until an item is added
	}
	defer s.mu.Unlock()

	nextBatch.ctx = s.model.Backend().NewContext()
	defer func() {
		if err != nil {
			nextBatch.ctx.Close()
			nextBatch.ctx = nil
		}
	}()
	nextBatch.id = s.batchID
	nextBatch.seqs = append([]*Sequence{}, s.seqs...)
	nextBatch.computeStartedCh = make(chan struct{}, 1)
	nextBatch.outputsReadyCh = make(chan struct{}, 1)

	// Prepare the seqs and batch, but defer the input token values as we may not be ready yet
	var batchInputs []*input.Input
	var batchOutputs []int32
	var batch input.Batch
	// promptEnds are the cache slots that take a checkpoint after this batch:
	// their prompt ends in it, or ends promptTail inputs after it (#608).
	var promptEnds []int
	_, recurrent := s.cache.cache.(kvcache.CheckpointCache)

	resumeSeq := -1
	seqIdx := s.nextSeq - 1
	for range s.seqs {
		seqIdx = (seqIdx + 1) % len(s.seqs)
		seq := s.seqs[seqIdx]
		if seq == nil {
			continue
		}

		if !s.cache.enabled {
			seq.inputs = append(seq.cache.Inputs, seq.inputs...)
			seq.cache.Inputs = []*input.Input{}
		}

		batchSize := s.batchSize

		for i, inp := range seq.inputs {
			// If we are required to put following inputs into a single batch then extend the
			// batch size. Since we are only extending the size the minimum amount possible, this
			// will cause a break if we have existing inputs.
			minBatch := 1 + inp.SameBatch
			if minBatch > batchSize {
				batchSize = minBatch
			}

			// Stop if the required batch would put us over the total batch size (including tokens
			// added by other sequences). If we haven't been able to add anything yet then pick up
			// here again for the next batch to avoid starvation, though we can opportunistically
			// check if other sequences can still squeeze something in.
			if len(batchInputs)+minBatch > batchSize {
				if len(seq.pendingInputs) == 0 && resumeSeq == -1 {
					resumeSeq = seqIdx
				}
				break
			}

			// If the sum of our working set (already processed tokens, tokens we added to this
			// batch, required following tokens) exceeds the context size, then trigger a shift
			// now so we don't have to do one later when we can't break the batch.
			if int32(len(seq.cache.Inputs)+len(seq.pendingInputs)+minBatch) > s.cache.numCtx {
				if len(seq.pendingInputs) != 0 {
					break
				}

				if !seq.shift {
					s.removeSequence(seqIdx, llm.DoneReasonLength)
					nextBatch.seqs[seqIdx] = nil
					break
				}

				err = s.cache.ShiftCacheSlot(seq.cache, seq.numKeep)
				if err != nil {
					var reprocess *ErrReprocessInputs
					if errors.As(err, &reprocess) {
						// Prepend these inputs to the sequence's inputs queue for reprocessing
						seq.inputs = append(reprocess.Inputs, seq.inputs...)
						// Skip this sequence but continue processing the rest
						nextBatch.seqs[seqIdx] = nil // clear this sequence for this batch
						err = nil
						continue
					} else {
						return
					}
				}
			}

			// A later turn often renders the end of this prompt, its generation
			// prompt, differently: end the batch promptTail inputs early, so a
			// checkpoint sits just ahead of it. A short prefill skips it: the
			// extra forward costs more than reading it again.
			if recurrent && seq.numPredicted == 0 && i > 0 && i == len(seq.inputs)-promptTail && inp.SameBatch == 0 &&
				seq.numPrefilled+len(seq.inputs) >= promptTailMinPrefill {
				promptEnds = append(promptEnds, seq.cache.Id)
				break
			}

			batchInputs = append(batchInputs, seq.inputs[i])
			if inp.Multimodal != nil {
				var mm []input.Multimodal
				mm, err = seq.mmStore.getMultimodal(s.model.Backend(), nextBatch.ctx, inp.Multimodal, false)
				if err != nil {
					return
				}
				batch.Multimodal = append(batch.Multimodal, input.MultimodalIndex{Index: len(batchInputs) - 1, Multimodal: mm})
			}

			batch.Positions = append(batch.Positions, int32(len(seq.cache.Inputs)+len(seq.pendingInputs)))
			batch.Sequences = append(batch.Sequences, seq.cache.Id)

			seq.iBatch = len(batchOutputs)
			if i == 0 && len(seq.specDrafts) > 0 {
				seq.specFirst = len(batchOutputs)
			}
			// an MTP step checks every draft, so each of its inputs keeps its logits (#461)
			if i+1 == len(seq.inputs) || seq.embeddingOnly || len(seq.specDrafts) > 0 {
				batchOutputs = append(batchOutputs, int32(len(batchInputs)-1))
			}
			if i+1 == len(seq.inputs) && seq.numPredicted == 0 {
				promptEnds = append(promptEnds, seq.cache.Id)
			}
			logutil.Trace("forwardBatch iBatch", "batchID", s.batchID, "seqIdx", seqIdx, "seq.iBatch", seq.iBatch, "i+1", i+1, "len(seq.inputs)", len(seq.inputs))
			seq.pendingInputs = append(seq.pendingInputs, inp)
		}

		seq.inputs = seq.inputs[len(seq.pendingInputs):]

		// A recurrent cache takes only equal-length sequences in a batch: the others
		// take the next ones (#620).
		if recurrent && len(batchInputs) > 0 {
			break
		}
	}

	startedAt := time.Now()
	for i := range nextBatch.seqs {
		if nextBatch.seqs[i] != nil && nextBatch.seqs[i].startedAt.IsZero() {
			nextBatch.seqs[i].startedAt = startedAt
		}
	}

	if resumeSeq != -1 {
		s.nextSeq = resumeSeq
	} else {
		s.nextSeq = seqIdx + 1
	}

	if len(batchInputs) == 0 {
		logutil.Trace("forwardBatch no batchInputs, going idle", "batchID", s.batchID)
		nextBatch.ctx.Close()
		nextBatch.ctx = nil
		return
	}
	s.batchID++

	// Actual batchInputs values will be injected into the batch.Inputs tensor before calling Compute
	batch.Inputs = nextBatch.ctx.Input().Empty(ml.DTypeI32, len(batchInputs))
	batch.Outputs = nextBatch.ctx.Input().FromInts(batchOutputs, len(batchOutputs))
	batch.OutputIndices = batchOutputs
	nextBatch.ctx.SetBatchSize(len(batchInputs))
	// The next request on a slot most likely diverges after this prompt; a
	// checkpoint at its end lets that request resume there.
	if cc, ok := s.cache.cache.(kvcache.CheckpointCache); ok {
		for _, id := range promptEnds {
			cc.CheckpointNext(id)
		}
	}
	nextBatch.modelOutput, err = model.Forward(nextBatch.ctx, s.model, batch)
	if err != nil {
		err = fmt.Errorf("failed to build graph: %w", err)
		return
	}
	if s.drafts > 0 {
		nextBatch.hidden = s.model.(drafter).LastHidden()
	}
	nextBatch.batchInputs = batchInputs
	nextBatch.batch = batch

	return
}

// Async processing of the next batch
func (s *Server) computeBatch(activeBatch batchState) {
	if activeBatch.ctx == nil {
		// Nothing to compute
		return
	}
	defer activeBatch.ctx.Close()

	// Wait until inputs are ready
	logutil.Trace("computeBatch: waiting for inputs to be ready", "batchID", activeBatch.id)
	<-activeBatch.inputsReadyCh
	logutil.Trace("computeBatch: inputs are ready", "batchID", activeBatch.id)

	// Once we complete, signal the next batch of inputs are ready
	// This will unblock the next computeBatch, or forwardBatch if new seqs come in
	defer func() {
		logutil.Trace("computeBatch: outputs are ready", "batchID", activeBatch.id)
		activeBatch.outputsReadyCh <- struct{}{}
	}()

	s.mu.Lock()

	// Gather the actual input token values now that they're ready
	batchInputs := make([]int32, len(activeBatch.batchInputs))
	for i := range batchInputs {
		batchInputs[i] = activeBatch.batchInputs[i].Token
	}

	// Now we run part of the decoding algorithm to adjust the seq.inputs with placeholder tokens
	// so that forwardBatch can build a batchInputs set which will eventually contain the actual
	// decoded tokens.
	nextBatchTokens := make([]*input.Input, len(s.seqs))
	iBatches := make([]int, len(s.seqs)) // Record the iBatch values before releasing the lock
	specDrafts := make([][]int32, len(s.seqs))
	specFirst := make([]int, len(s.seqs))
	for i, seq := range s.seqs {
		iBatches[i] = -1
		if old := activeBatch.seqs[i]; old != nil && old != seq {
			keepFinishedInputs(activeBatch.batch, old)
		}
		if seq == nil {
			continue
		}
		// Skip over any newly added or skipped sequences
		if activeBatch.seqs[i] == nil {
			continue
		}

		// Detect if the sequence we're processing has already been completed and replaced
		// with a new sequence
		if seq != activeBatch.seqs[i] {
			logutil.Trace("computeBatch: sequence replaced, discarding its results", "batchID", activeBatch.id, "seqIdx", i)
			continue
		}

		// Pending inputs will actually be in the cache after we call Compute.
		// However, we have already resolved any placeholder tokens.
		//
		// It's possible for incoming sequences to look at the values that we've
		// added to the cache here and start relying on them before we've done
		// the computation. This is OK as long as we ensure that this batch's
		// computation happens before any future batch's and we never fail
		// (unless we take down the whole runner).
		numPending := len(seq.pendingInputs)
		if numPending > 0 {
			seq.cache.Inputs = append(seq.cache.Inputs, seq.pendingInputs...)
			seq.pendingInputs = []*input.Input{}
		}

		// don't sample prompt processing
		if len(seq.inputs) != 0 {
			if !s.cache.enabled {
				panic("caching disabled but unable to fit entire input in a batch")
			}

			// Only the initial prompt is prefill. A cache shift that cannot shift
			// (ErrReprocessInputs, cache.go) refills seq.inputs mid-generation and
			// brings us back here — but by then processingDuration is frozen at
			// time-to-first-token and startedAt has been reset to it, so counting
			// those tokens would divide a growing count by a fixed duration and
			// report a rate the hardware never reached. Skip the phase entirely
			// rather than mislabel generation as prefill; the decode lines carry on.
			// The matching guard is on the branch below, so the two agree.
			if seq.numPredicted == 0 && numPending > 0 {
				// Report before counting this batch: unlike the llama.cpp engine, this
				// runs *before* Compute for these tokens, so numPrefilled is the count
				// that is genuinely through the GPU and the pending batch is still
				// outstanding. That makes the very first pass zero — nothing has been
				// computed yet — and a sequence queued behind another batch for longer
				// than the report floor would otherwise open with tokens=0 tps=0.
				if seq.numPrefilled > 0 {
					elapsed := time.Since(seq.startedAt)
					seq.progress.Prefill(i, seq.numPrefilled, len(seq.inputs)+numPending, elapsed)
					s.telemetry.PrefillUpdate(i, seq.numPrefilled, len(seq.inputs)+numPending, elapsed)
				}
				seq.numPrefilled += numPending
			}
			continue
		}

		// The batch that emptied seq.inputs finished the prompt — but every decode
		// step also lands here, with the placeholder next-token as its one pending
		// input. Only count while no token has been predicted yet, or prefill_tokens
		// grows by one per generated token and reports a rate never achieved.
		if seq.numPredicted == 0 {
			seq.numPrefilled += numPending
		}

		seq.numPredicted++
		nextToken := &input.Input{Token: 0} // placeholder we'll fill in after Compute/Floats
		seq.inputs = []*input.Input{nextToken}
		nextBatchTokens[i] = nextToken
		iBatches[i] = seq.iBatch
		specDrafts[i], specFirst[i] = seq.specDrafts, seq.specFirst
		seq.specDrafts = nil
	}

	// At this point the seqs are ready for forwardBatch to move forward so unblock
	s.mu.Unlock()

	computeOutputs := []ml.Tensor{activeBatch.modelOutput}
	if activeBatch.hidden != nil {
		computeOutputs = append(computeOutputs, activeBatch.hidden)
	}
	activeBatch.batch.Inputs.FromInts(batchInputs)
	if ti, ok := s.model.(model.TokenInputs); ok {
		ti.SetTokens(activeBatch.batch.Inputs, batchInputs)
	}
	activeBatch.ctx.ComputeWithNotify(
		func() {
			logutil.Trace("computeBatch: signaling computeStartedCh", "batchID", activeBatch.id)
			activeBatch.computeStartedCh <- struct{}{}
		},
		computeOutputs...)

	outputs := activeBatch.modelOutput.Floats()
	var hidden []float32
	if activeBatch.hidden != nil {
		hidden = activeBatch.hidden.Floats()
	}
	t := time.Now()

	logutil.Trace("computeBatch: logits ready", "batchID", activeBatch.id)

	s.mu.Lock()
	defer s.mu.Unlock()

	logutil.Trace("computeBatch: decoding", "batchID", activeBatch.id)
	for i, seq := range s.seqs {
		if seq == nil || nextBatchTokens[i] == nil {
			continue
		}

		seq.lastUpdatedAt = t
		if seq.numPredicted == 1 {
			seq.processingDuration = seq.lastUpdatedAt.Sub(seq.startedAt)
			seq.startedAt = seq.lastUpdatedAt
			// This engine measures prefill as time-to-first-token, so it includes
			// waiting for a batch slot, not just compute.
			seq.progress.PrefillDone(i, seq.numPrefilled, seq.processingDuration)
			s.telemetry.PrefillDone(i)
		}

		// if done processing the prompt, generate an embedding and return
		if seq.embeddingOnly {
			seq.embedding <- outputs
			s.removeSequence(i, llm.DoneReasonStop)
			continue
		}

		// sample a token
		vocabSize := len(outputs) / activeBatch.batch.Outputs.Dim(0)
		logutil.Trace("computeBatch: vocab details", "batchID", activeBatch.id, "seqIdx", i, "len(logits)", len(outputs), "len(activeBatch.batch.Outputs)", activeBatch.batch.Outputs.Dim(0), "vocabSize", vocabSize, "iBatches", iBatches)
		if s.drafts > 0 {
			s.specDecode(i, seq, outputs, vocabSize, hidden, activeBatch.batch.Outputs.Dim(0), iBatches[i], specDrafts[i], specFirst[i], nextBatchTokens[i])
			continue
		}
		token, err := seq.sampler.Sample(outputs[iBatches[i]*vocabSize : (iBatches[i]+1)*vocabSize])
		if err != nil {
			panic("failed to sample token")
		}

		nextBatchTokens[i].Token = token
		if s.emitToken(i, seq, token) {
			s.endAtLimit(i, seq)
		}
	}

	samplingDuration := time.Since(t)
	for i, seq := range s.seqs {
		if seq != nil && nextBatchTokens[i] != nil {
			s.seqs[i].samplingDuration += samplingDuration
			// Reported here rather than in the loop above so samplingDuration is the
			// current one — this is the same expression the API reports as EvalDuration.
			decodeElapsed := seq.lastUpdatedAt.Sub(seq.startedAt) - seq.samplingDuration
			seq.progress.Decode(i, seq.numPredicted, decodeElapsed)
			s.telemetry.DecodeUpdate(i, seq.numPredicted, decodeElapsed)
		}
	}
}

// endAtLimit ends the sequence once it has returned num_predict tokens, and reports whether it did. A token
// counts when its batch starts to compute, and the next batch forms meanwhile, so the end waits for the
// token's return here: ending at the count dropped the last token.
func (s *Server) endAtLimit(i int, seq *Sequence) bool {
	if seq.numPredict > 0 && seq.numPredicted >= seq.numPredict {
		s.removeSequence(i, llm.DoneReasonLength)
		return true
	}
	return false
}

// emitToken returns a sampled token to the sequence, and reports whether the sequence goes on. The cache
// holds the inputs before token, not token itself.
func (s *Server) emitToken(i int, seq *Sequence, token int32) bool {
	// if it's an end of sequence token, break
	if s.model.(model.TextProcessor).Is(token, model.SpecialEOS) {
		// TODO (jmorganca): we should send this back
		// as it's important for the /api/generate context
		// seq.responses <- piece
		logutil.Trace("computeBatch: EOS", "seqIdx", i)
		s.removeSequence(i, llm.DoneReasonStop)
		return false
	}

	piece, err := s.model.(model.TextProcessor).Decode([]int32{token})
	if err != nil {
		panic("failed to decode token")
	}

	seq.pendingResponses = append(seq.pendingResponses, piece)
	sequence := strings.Join(seq.pendingResponses, "")

	if ok, stop := common.FindStop(sequence, seq.stop); ok {
		slog.Debug("hit stop token", "pending", seq.pendingResponses, "stop", stop)

		var tokenTruncated bool
		origLen := len(seq.pendingResponses)
		seq.pendingResponses, tokenTruncated = common.TruncateStop(seq.pendingResponses, stop)
		newLen := len(seq.pendingResponses)

		// Update the cache based on the tokens that will be returned:
		// - We have 1 token more than is currently in the cache because
		// the last one generated wasn't submitted to Decode
		// - Remove any stop sequences that we stripped out
		// - If truncateStop removed a portion of a token, drop that
		// - As defense-in-depth, if truncatedToken didn't find a stop token
		// remove the extra one that we added to the cache len
		tokenLen := len(seq.cache.Inputs) + 1
		tokenLen -= origLen - newLen
		if tokenTruncated || origLen == newLen {
			tokenLen--
		}

		seq.cache.Inputs = seq.cache.Inputs[:tokenLen]

		s.removeSequence(i, llm.DoneReasonStop)
		return false
	}

	if common.ContainsStopSuffix(sequence, seq.stop) {
		return true
	}

	if common.IncompleteUnicode(sequence) {
		return true
	}

	if !flushPending(seq) {
		s.removeSequence(i, llm.DoneReasonConnectionClosed)
		return false
	}
	return true
}

// specDecode checks the drafts this batch carried for seq and drafts the next ones (#461). It samples the
// target at each drafted position and keeps a draft only while it equals that sample, so every token returned
// is the target's own sample: drafting changes the speed, not the tokens. The first sample that differs from
// its draft is returned too, and becomes the next input. Rejected drafts leave the cache.
func (s *Server) specDecode(i int, seq *Sequence, logits []float32, vocab int, hidden []float32, nOut, iBatch int,
	drafts []int32, first int, next *input.Input) {
	start := iBatch
	if len(drafts) > 0 {
		start = first
	}
	var emitted []int32
	for j := 0; ; j++ {
		o := start + j
		token, err := seq.sampler.Sample(logits[o*vocab : (o+1)*vocab])
		if err != nil {
			panic("failed to sample token")
		}
		emitted = append(emitted, token)
		if j < len(drafts) && token == drafts[j] {
			continue
		}
		break
	}
	accepted := len(emitted) - 1
	seq.draftProposed += len(drafts)
	seq.draftAccepted += accepted

	if rejected := len(drafts) - accepted; rejected > 0 {
		keep := len(seq.cache.Inputs) - rejected
		if err := s.cache.cache.Remove(seq.cache.Id, int32(keep), math.MaxInt32); err != nil {
			panic(fmt.Errorf("mtp: removing rejected drafts: %w", err))
		}
		seq.cache.Inputs = seq.cache.Inputs[:keep]
	}

	// the accepted drafts are the cache's last inputs; each is returned with the cache ending just before it.
	// The first token was counted before the compute, the others count as they are returned.
	full := seq.cache.Inputs
	base := len(full) - accepted
	for m, token := range emitted {
		if m > 0 {
			seq.numPredicted++
		}
		seq.cache.Inputs = full[:base+m]
		if !s.emitToken(i, seq, token) {
			return
		}
	}
	seq.cache.Inputs = full
	if s.endAtLimit(i, seq) {
		return
	}

	token := emitted[len(emitted)-1]
	next.Token = token
	// the next step returns up to one token more than it drafts: stay within num_predict
	n := s.drafts
	if seq.numPredict > 0 {
		n = min(n, seq.numPredict-seq.numPredicted-1)
	}
	width := len(hidden) / nOut
	h := hidden[(start+accepted)*width : (start+accepted+1)*width]
	newDrafts := s.draft(seq, token, h, int32(len(seq.cache.Inputs)), n)
	if len(newDrafts) == 0 {
		return
	}
	next.SameBatch = len(newDrafts)
	seq.inputs = []*input.Input{next}
	for _, d := range newDrafts {
		seq.inputs = append(seq.inputs, &input.Input{Token: d})
	}
	seq.specDrafts = newDrafts
}

// draft runs the drafter n steps from token at pos, after the target's hidden state h (#461). Each step takes
// the drafter's most likely token; drafting stops after an end-of-sequence token.
func (s *Server) draft(seq *Sequence, token int32, h []float32, pos int32, n int) []int32 {
	d := s.model.(drafter)
	var drafts []int32
	for range n {
		ctx := s.model.Backend().NewContext()
		logits, hNext, err := d.DraftStep(ctx, seq.cache.Id, token, pos, h)
		if err != nil {
			ctx.Close()
			slog.Warn("mtp: draft step failed", "error", err)
			return drafts
		}
		ctx.Forward(logits, hNext).Compute(logits, hNext)
		scores := logits.Floats()
		h = hNext.Floats()
		ctx.Close()

		best := 0
		for v := range scores {
			if scores[v] > scores[best] {
				best = v
			}
		}
		token = int32(best)
		drafts = append(drafts, token)
		pos++
		if s.model.(model.TextProcessor).Is(token, model.SpecialEOS) {
			break
		}
	}
	return drafts
}

func (s *Server) completion(w http.ResponseWriter, r *http.Request) {
	var req llm.CompletionRequest
	if err := json.NewDecoder(r.Body).Decode(&req); err != nil {
		http.Error(w, "Bad request", http.StatusBadRequest)
		return
	}

	if req.Options == nil {
		opts := api.DefaultOptions()
		req.Options = &opts
	}

	// Set the headers to indicate streaming
	w.Header().Set("Content-Type", "application/json")
	w.Header().Set("Transfer-Encoding", "chunked")

	flusher, ok := w.(http.Flusher)
	if !ok {
		http.Error(w, "Streaming not supported", http.StatusInternalServerError)
		return
	}

	var grammar *sample.GrammarSampler
	var err error
	if req.Grammar != "" {
		grammar, err = sample.NewGrammarSampler(s.model.(model.TextProcessor), req.Grammar)
		if err != nil {
			http.Error(w, "failed to load model vocabulary required for format", http.StatusInternalServerError)
			return
		}
		defer grammar.Free()
	}

	sampler := sample.NewSampler(
		req.Options.Temperature,
		req.Options.TopK,
		req.Options.TopP,
		req.Options.MinP,
		req.Options.Seed,
		grammar,
	)

	seq, err := s.NewSequence(req.Prompt, req.Images, NewSequenceParams{
		numPredict: req.Options.NumPredict,
		stop:       req.Options.Stop,
		numKeep:    int32(req.Options.NumKeep),
		sampler:    sampler,
		embedding:  false,
		shift:      req.Shift,
		truncate:   req.Truncate,
	})
	if err != nil {
		if errors.Is(err, errorInputTooLong) {
			http.Error(w, err.Error(), http.StatusBadRequest)
			return
		}
		http.Error(w, fmt.Sprintf("Failed to create new sequence: %v", err), http.StatusInternalServerError)
		return
	}

	// Ensure there is a place to put the sequence, released when removed from s.seqs
	if err := s.seqsSem.Acquire(r.Context(), 1); err != nil {
		if errors.Is(err, context.Canceled) {
			slog.Info("aborting completion request due to client closing the connection")
		} else {
			http.Error(w, fmt.Sprintf("Failed to acquire semaphore: %v", err), http.StatusInternalServerError)
		}
		return
	}

	s.mu.Lock()
	found := false
	for i, sq := range s.seqs {
		if sq == nil {
			seq.cache, seq.inputs, err = s.cache.LoadCacheSlot(seq.inputs, true)
			if err != nil {
				s.mu.Unlock()
				s.seqsSem.Release(1)
				http.Error(w, fmt.Sprintf("Failed to load cache: %v", err), http.StatusInternalServerError)
				return
			}
			seq.numCached = max(0, seq.numPromptInputs-len(seq.inputs))

			s.seqs[i] = seq
			s.cond.Signal()
			found = true
			break
		}
	}
	s.mu.Unlock()

	if !found {
		s.seqsSem.Release(1)
		http.Error(w, "could not find an available sequence", http.StatusInternalServerError)
		return
	}

	for {
		select {
		case <-r.Context().Done():
			close(seq.quit)
			return
		case content, ok := <-seq.responses:
			if ok {
				if err := json.NewEncoder(w).Encode(&llm.CompletionResponse{
					Content: content,
				}); err != nil {
					http.Error(w, fmt.Sprintf("failed to encode response: %v", err), http.StatusInternalServerError)
					close(seq.quit)
					return
				}

				flusher.Flush()
			} else {
				cached := seq.numCached
				slotID := 0
				if seq.cache != nil {
					slotID = seq.cache.Id
				}
				if err := json.NewEncoder(w).Encode(&llm.CompletionResponse{
					Done:                  true,
					DoneReason:            seq.doneReason,
					PromptEvalCount:       seq.numPromptInputs,
					PromptEvalCachedCount: &cached,
					PromptPrefillCount:    seq.numPrefilled,
					PromptEvalDuration:    seq.processingDuration,
					EvalCount:             seq.numPredicted,
					EvalDuration:          seq.lastUpdatedAt.Sub(seq.startedAt) - seq.samplingDuration,
					CacheSlot:             slotID,
				}); err != nil {
					http.Error(w, fmt.Sprintf("failed to encode final response: %v", err), http.StatusInternalServerError)
				}

				return
			}
		}
	}
}

func (s *Server) embeddings(w http.ResponseWriter, r *http.Request) {
	if pooling.Type(s.model.Backend().Config().Uint("pooling_type")) == pooling.TypeNone {
		http.Error(w, "this model does not support embeddings", http.StatusNotImplemented)
		return
	}

	var req llm.EmbeddingRequest
	if err := json.NewDecoder(r.Body).Decode(&req); err != nil {
		http.Error(w, fmt.Sprintf("bad request: %s", err), http.StatusBadRequest)
		return
	}

	w.Header().Set("Content-Type", "application/json")
	seq, err := s.NewSequence(req.Content, nil, NewSequenceParams{
		embedding: true,

		// TODO (jmorganca): this should be provided by the server via the
		// request options and truncated here in the runner, instead of relying on
		// the server's truncate logic
		truncate: true,
	})
	if err != nil {
		http.Error(w, fmt.Sprintf("failed to create new sequence: %v", err), http.StatusInternalServerError)
		return
	}

	if err := s.seqsSem.Acquire(r.Context(), 1); err != nil {
		if errors.Is(err, context.Canceled) {
			slog.Info("aborting embedding request due to client closing the connection")
		} else {
			http.Error(w, fmt.Sprintf("failed to acquire semaphore: %v", err), http.StatusInternalServerError)
		}
		return
	}

	s.mu.Lock()
	found := false
	for i, sq := range s.seqs {
		if sq == nil {
			seq.cache, seq.inputs, err = s.cache.LoadCacheSlot(seq.inputs, false)
			if err != nil {
				s.mu.Unlock()
				s.seqsSem.Release(1)
				http.Error(w, fmt.Sprintf("failed to load cache: %v", err), http.StatusInternalServerError)
				return
			}

			s.seqs[i] = seq
			s.cond.Signal()
			found = true
			break
		}
	}
	s.mu.Unlock()

	if !found {
		s.seqsSem.Release(1)
		http.Error(w, "could not find an available sequence", http.StatusInternalServerError)
		return
	}

	if err := json.NewEncoder(w).Encode(&llm.EmbeddingResponse{
		Embedding: <-seq.embedding,
	}); err != nil {
		http.Error(w, fmt.Sprintf("failed to encode response: %v", err), http.StatusInternalServerError)
	}
}

func (s *Server) health(w http.ResponseWriter, r *http.Request) {
	w.Header().Set("Content-Type", "application/json")
	if err := json.NewEncoder(w).Encode(&llm.ServerStatusResponse{
		Status:   s.status,
		Progress: s.progress,
	}); err != nil {
		http.Error(w, fmt.Sprintf("failed to encode response: %v", err), http.StatusInternalServerError)
	}
}

func (s *Server) metrics(w http.ResponseWriter, r *http.Request) {
	w.Header().Set("Content-Type", "application/json")
	if err := json.NewEncoder(w).Encode(s.telemetry.Snapshot()); err != nil {
		http.Error(w, fmt.Sprintf("failed to encode metrics: %v", err), http.StatusInternalServerError)
	}
}

func (s *Server) reserveWorstCaseGraph(prompt bool) error {
	// Update progress to show we're initializing GPU
	// This is displayed to the user during model loading
	s.progress = 0.5

	ctx := s.model.Backend().NewContext()
	defer ctx.Close()

	var err error
	batchSize := 1
	if prompt {
		batchSize = s.batchSize
	}

	inputs := make([]*input.Input, batchSize)
	for i := range inputs {
		inputs[i] = &input.Input{}
	}
	mmStore := newMultimodalStore()

	// Multimodal strategy:
	// - Encode a 2048x2048 image. This assumes that a single image of this
	//   size is sufficient to trigger the worst case. This is currently true
	//   because for existing models, only a single image fits in a batch.
	// - Add the embedding to a full batch of tokens - this is necessary because
	//   the model may be looking for non-image data, such as <image> tags.
	// - Run PostTokenize to execute any transformations between generated
	//   embeddings and what the forward pass expects.
	// - The result may now be larger than a batch (images may not fit in a
	//   single batch), so trim based on what will fit and must be grouped together.
	// - Fill out the rest of the space with text tokens.
	if multimodalProcessor, ok := s.model.(model.MultimodalProcessor); prompt && ok {
		mmCtx := s.model.Backend().NewContext()
		defer mmCtx.Close()

		// Determine max image size for vision reservation.
		//
		// Vision-tower attention always runs the manual matmul path in this
		// codebase: every model/models/*/model_vision.go calls nn.Attention
		// with cache=nil, and the SDPA fast-path in ml/nn/attention.go:84
		// requires cache!=nil. So the server-level s.flashAttention flag —
		// which gates the *text-side* SDPA — does not change anything in the
		// vision encoder. The reservation cap below must be the non-FA value
		// regardless of s.flashAttention; otherwise the FA-on default
		// reserves at 2048px while the actual graph still materializes the
		// full [patches × patches × heads] attention matrix.
		//
		// Without FA, 2048×2048 on K80 trips two limits:
		//   1. VRAM — ~12k patches × heads ≈ 8.7 GiB per layer (#63,
		//      50cba688 originally introduced the 512px fallback for this).
		//   2. The batched-cublas kernel launch limit — k_compute_batched_ptrs
		//      packs ne12*ne13 into a single block and K80 (CC 3.7) caps at
		//      1024 threads/block (see docs/traces/qwen3vl-batched-cublas-launch.md
		//      for the trace surfaced via #138).
		// 512px keeps both budgets safe across current vision models.
		// Users with larger inference inputs can raise via OLLAMA_VISION_MAX_PIXELS.
		maxPixels := int(envconfig.VisionMaxPixels())
		if maxPixels == 0 {
			maxPixels = 512
		}
		img := image.NewGray(image.Rect(0, 0, maxPixels, maxPixels))
		var buf bytes.Buffer
		bmp.Encode(&buf, img)

		if inputs[0].Multimodal, err = multimodalProcessor.EncodeMultimodal(mmCtx, buf.Bytes()); err == nil {
			mmStore.addMultimodal(inputs[0].Multimodal)

			inputs, err = multimodalProcessor.PostTokenize(inputs)
			if err != nil {
				return err
			}

			for i, inp := range inputs {
				minBatch := 1 + inp.SameBatch
				if minBatch > s.batchSize {
					inputs = inputs[i:min(i+minBatch, len(inputs))]
					break
				} else if i+minBatch > s.batchSize {
					inputs = inputs[:i]
					break
				}
			}

			if len(inputs) < batchSize {
				newInputs := make([]*input.Input, batchSize)
				copy(newInputs, inputs)
				for i := len(inputs); i < batchSize; i++ {
					newInputs[i] = &input.Input{}
				}
				inputs = newInputs
			}
		}
	}

	var batch input.Batch

	batchInputs := make([]int32, len(inputs))
	batch.Positions = make([]int32, len(inputs))
	batch.Sequences = make([]int, len(inputs))
	for i, inp := range inputs {
		batchInputs[i] = inp.Token
		if inp.Multimodal != nil {
			mm, err := mmStore.getMultimodal(s.model.Backend(), ctx, inp.Multimodal, true)
			if err != nil {
				return err
			}
			batch.Multimodal = append(batch.Multimodal, input.MultimodalIndex{Index: i, Multimodal: mm})
		}

		batch.Positions[i] = int32(i)
	}

	batch.Inputs = ctx.Input().FromInts(batchInputs, len(batchInputs))
	batch.Outputs = ctx.Input().Empty(ml.DTypeI32, s.parallel)

	cache := s.model.Config().Cache
	if cache != nil {
		err := cache.StartForward(ctx, batch, true)
		if err != nil {
			return err
		}
	}

	t, err := s.model.Forward(ctx, batch)
	if err != nil {
		return err
	}

	ctx.SetBatchSize(batchSize)
	ctx.Forward(t).Reserve()

	// Update progress to show GPU initialization complete
	s.progress = 0.9

	return nil
}

// allocModel pre-allocates the maximum needed memory for a model
// based on the given parameters
func (s *Server) allocModel(
	mpath string,
	params ml.BackendParams,
	loraPath []string,
	parallel int,
	kvCacheType string,
	kvSize int,
	multiUserCache bool,
) (panicErr error) {
	allocStart := time.Now()
	slog.Info("allocModel: starting", "model_path", mpath, "alloc_memory", params.AllocMemory, "gpu_layers", len(params.GPULayers))

	// Convert memory allocation panics to errors
	defer func() {
		if r := recover(); r != nil {
			if err, ok := r.(error); ok {
				var noMem ml.ErrNoMem
				if errors.As(err, &noMem) {
					panicErr = noMem
				} else {
					panic(r)
				}
			} else {
				panic(r)
			}
		}
	}()

	var err error
	modelNewStart := time.Now()
	slog.Info("allocModel: calling model.New() to read GGUF file")
	s.model, err = model.New(mpath, params)
	slog.Info("allocModel: model.New() completed", "duration_sec", time.Since(modelNewStart).Seconds())
	if err != nil {
		return err
	}

	// TODO(jessegross): LoRA loading
	if len(loraPath) > 0 {
		return errors.New("loras are not yet implemented")
	}

	cacheStart := time.Now()
	s.cache, err = NewInputCache(s.model, kvCacheType, int32(kvSize), parallel, s.batchSize, multiUserCache)
	if err != nil {
		return err
	}
	s.cache.telemetry = &s.telemetry
	slog.Info("allocModel: input cache created", "duration_sec", time.Since(cacheStart).Seconds())

	if !s.cache.enabled && parallel > 1 {
		parallel = 1
		slog.Warn("model does not support caching, disabling parallel processing")
	}

	s.parallel = parallel
	s.seqs = make([]*Sequence, s.parallel)
	s.seqsSem = semaphore.NewWeighted(int64(s.parallel))

	graphStart := time.Now()

	// Inform user about GPU initialization process
	// For older GPUs (e.g., Tesla K80 with compute 3.7), this can take 1-3 minutes
	// on first model load due to CUDA kernel compilation (PTX JIT).
	slog.Info("initializing GPU compute kernels (may take 1-3 minutes on first load)")
	slog.Info("allocModel: reserving compute graphs (this tests GPU compatibility and measures memory)")

	err = s.reserveWorstCaseGraph(true)
	if err != nil {
		return nil
	}

	err = s.reserveWorstCaseGraph(false)
	slog.Info("GPU initialization complete")
	slog.Info("allocModel: compute graphs reserved", "duration_sec", time.Since(graphStart).Seconds())
	slog.Info("allocModel: COMPLETE", "total_duration_sec", time.Since(allocStart).Seconds())
	return err
}

// closeModel frees all memory associated with a model
func (s *Server) closeModel() {
	s.cache.Close()
	s.cache = nil
	if s.model != nil {
		s.model.Backend().Close()
		s.model = nil
	}
}

// loadModel loads the weights for a model. The memory must already
// have been allocated with allocModel
func (s *Server) loadModel() {
	err := s.model.Backend().Load(context.TODO(),
		func(progress float32) {
			s.progress = progress
		})
	if err != nil {
		panic(fmt.Errorf("failed to load model: %v", err))
	}

	// MTP drafting (#461, #762) runs when DraftNumPredict is above 0 (from OLLAMA_DRAFTS or,
	// on non-Kepler GPUs, the model's draft_num_predict parameter), the model type has drafter
	// code, and either the model file or a bundled draft layer carries the drafter.
	drafts := s.lastLoad.DraftNumPredict
	if drafts == 0 {
		drafts = int(envconfig.Drafts())
	}
	if drafts > 0 {
		if d, ok := s.model.(drafter); ok && d.DraftReady() {
			s.drafts = drafts
			slog.Info("mtp: drafting", "drafts", drafts)
		} else if envconfig.Drafts() > 0 {
			slog.Warn("mtp: OLLAMA_DRAFTS is set, but the model carries no drafter")
		}
	}

	s.status = llm.ServerStatusReady
	s.ready.Done()
}

// load is the handler called by the Ollama server to process different
// load operations
func (s *Server) load(w http.ResponseWriter, r *http.Request) {
	s.loadMu.Lock()
	defer s.loadMu.Unlock()

	w.Header().Set("Content-Type", "application/json")

	if s.status != llm.ServerStatusLaunched {
		http.Error(w, "model already loaded", http.StatusInternalServerError)
		return
	}

	var req llm.LoadRequest
	if err := json.NewDecoder(r.Body).Decode(&req); err != nil {
		http.Error(w, "bad request", http.StatusBadRequest)
		return
	}

	slog.Info("load", "request", req)

	if req.Operation == llm.LoadOperationClose {
		s.closeModel()
		if err := json.NewEncoder(w).Encode(&llm.LoadResponse{}); err != nil {
			http.Error(w, fmt.Sprintf("failed to encode response: %v", err), http.StatusInternalServerError)
		}
		return
	}

	s.lastLoad.Operation = req.Operation
	loadModel := s.model == nil || !reflect.DeepEqual(req, s.lastLoad)

	s.lastLoad = req

	if loadModel {
		s.closeModel()

		params := ml.BackendParams{
			AllocMemory:      req.Operation != llm.LoadOperationFit,
			NumThreads:       req.NumThreads,
			GPULayers:        req.GPULayers,
			FlashAttention:   req.FlashAttention,
			ProjectorPath:    req.ProjectorPath,
			DraftPath:        req.DraftPath,
			HostExpertLayers: req.HostExpertLayers,
			ExpertCache:      req.ExpertCache,
		}

		s.batchSize = req.BatchSize
		s.flashAttention = req.FlashAttention

		err := s.allocModel(s.modelPath, params, req.LoraPath, req.Parallel, req.KvCacheType, req.KvSize, req.MultiUserCache)
		if err != nil {
			s.closeModel()

			var noMem ml.ErrNoMem
			if errors.As(err, &noMem) {
				resp := llm.LoadResponse{Success: false, Memory: noMem.BackendMemory}
				if err := json.NewEncoder(w).Encode(&resp); err != nil {
					http.Error(w, fmt.Sprintf("failed to encode response: %v", err), http.StatusInternalServerError)
				}

				return
			}

			http.Error(w, fmt.Sprintf("failed to initialize model: %v", err), http.StatusInternalServerError)
			return
		}
	}

	mem := s.model.Backend().BackendMemory()

	switch req.Operation {
	case llm.LoadOperationFit:
		// LoadOperationFit can't be used for anything else, so just close it
		s.closeModel()

	// LoadOperationAlloc should stay open for future operations

	case llm.LoadOperationCommit:
		s.status = llm.ServerStatusLoadingModel
		go s.loadModel()
	}

	resp := llm.LoadResponse{Success: true, Memory: mem}
	if err := json.NewEncoder(w).Encode(&resp); err != nil {
		http.Error(w, fmt.Sprintf("failed to encode response: %v", err), http.StatusInternalServerError)
		return
	}
}

// info is the handler called by the Ollama server to report information
// about the GPU devices in use by this runner
func (s *Server) info(w http.ResponseWriter, r *http.Request) {
	s.loadMu.Lock()
	defer s.loadMu.Unlock()

	w.Header().Set("Content-Type", "application/json")

	m := s.model

	if m == nil {
		startLoad := time.Now()

		// Dummy load to get the backend wired up
		f, err := os.CreateTemp("", "*.bin")
		if err != nil {
			http.Error(w, fmt.Sprintf("failed to initialize baackend: %v", err), http.StatusInternalServerError)
			return
		}
		defer f.Close()
		defer os.Remove(f.Name())

		if err := ggml.WriteGGUF(f, ggml.KV{
			"general.architecture": "llama",
			"tokenizer.ggml.model": "gpt2",
		}, nil); err != nil {
			http.Error(w, fmt.Sprintf("failed to initialize baackend: %v", err), http.StatusInternalServerError)
			return
		}

		m, err = model.New(f.Name(), ml.BackendParams{NumThreads: runtime.NumCPU(), AllocMemory: false, GPULayers: ml.GPULayersList{{}}})
		if err != nil {
			http.Error(w, fmt.Sprintf("failed to initialize baackend: %v", err), http.StatusInternalServerError)
			return
		}
		slog.Debug("dummy model load took", "duration", time.Since(startLoad))
	}

	startDevices := time.Now()
	infos := m.Backend().BackendDevices()
	slog.Debug("gathering device infos took", "duration", time.Since(startDevices))
	if err := json.NewEncoder(w).Encode(&infos); err != nil {
		http.Error(w, fmt.Sprintf("failed to encode response: %v", err), http.StatusInternalServerError)
	}
}

func Execute(args []string) error {
	fs := flag.NewFlagSet("runner", flag.ExitOnError)
	mpath := fs.String("model", "", "Path to model binary file")
	port := fs.Int("port", 8080, "Port to expose the server on")
	_ = fs.Bool("verbose", false, "verbose output (default: disabled)")

	fs.Usage = func() {
		fmt.Fprintf(fs.Output(), "Runner usage\n")
		fs.PrintDefaults()
	}
	if err := fs.Parse(args); err != nil {
		return err
	}
	slog.SetDefault(logutil.NewLogger(os.Stderr, envconfig.LogLevel()))
	slog.Info("starting ollama engine")

	ctx, cancel := context.WithCancel(context.Background())
	defer cancel()

	server := &Server{
		modelPath: *mpath,
		status:    llm.ServerStatusLaunched,
	}

	server.cond = sync.NewCond(&server.mu)
	server.ready.Add(1)

	go server.run(ctx)

	addr := "127.0.0.1:" + strconv.Itoa(*port)
	listener, err := net.Listen("tcp", addr)
	if err != nil {
		slog.Error("listen error", "error", err)
		return err
	}
	defer listener.Close()

	mux := http.NewServeMux()
	// TODO: support embeddings
	mux.HandleFunc("GET /info", server.info)
	mux.HandleFunc("POST /load", server.load)
	mux.HandleFunc("POST /embedding", server.embeddings)
	mux.HandleFunc("POST /completion", server.completion)
	mux.HandleFunc("GET /health", server.health)
	mux.HandleFunc("GET /metrics", server.metrics)

	httpServer := http.Server{
		Handler: mux,
	}

	slog.Info("Server listening on", "addr", addr)
	if err := httpServer.Serve(listener); err != nil {
		log.Fatal("server error:", err)
		return err
	}

	return nil
}

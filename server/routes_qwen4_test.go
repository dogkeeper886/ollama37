package server

import (
	"bytes"
	"net/http"
	"strings"
	"testing"
	"time"

	"github.com/gin-gonic/gin"

	"github.com/ollama/ollama/api"
	"github.com/ollama/ollama/fs/ggml"
	"github.com/ollama/ollama/llm"
	"github.com/ollama/ollama/ml"
)

// Qwen 4 takes a reasoning effort level as the think value, on /api/chat and /api/generate.
func TestQwen4EffortLevels(t *testing.T) {
	gin.SetMode(gin.TestMode)

	mock := mockRunner{
		CompletionResponse: llm.CompletionResponse{
			Done:               true,
			DoneReason:         llm.DoneReasonStop,
			PromptEvalCount:    1,
			PromptEvalDuration: 1,
			EvalCount:          1,
			EvalDuration:       1,
		},
	}

	s := Server{
		sched: &Scheduler{
			pendingReqCh:    make(chan *LlmRequest, 1),
			finishedReqCh:   make(chan *LlmRequest, 1),
			expiredCh:       make(chan *runnerRef, 1),
			unloadedCh:      make(chan any, 1),
			loaded:          make(map[string]*runnerRef),
			newServerFn:     newMockServer(&mock),
			getGpuFn:        getGpuFn,
			getSystemInfoFn: getSystemInfoFn,
			waitForRecovery: 250 * time.Millisecond,
			loadFn: func(req *LlmRequest, _ *ggml.GGML, _ ml.SystemInfo, _ []ml.DeviceInfo, _ bool) bool {
				time.Sleep(time.Millisecond)
				req.successCh <- &runnerRef{
					llama: &mock,
				}
				return false
			},
		},
	}

	go s.sched.Run(t.Context())

	_, digest := createBinFile(t, ggml.KV{
		"general.architecture":          "qwen3",
		"qwen3.block_count":             uint32(1),
		"qwen3.context_length":          uint32(8192),
		"qwen3.embedding_length":        uint32(4096),
		"qwen3.attention.head_count":    uint32(32),
		"qwen3.attention.head_count_kv": uint32(8),
		"tokenizer.ggml.tokens":         []string{""},
		"tokenizer.ggml.scores":         []float32{0},
		"tokenizer.ggml.token_type":     []int32{0},
	}, []*ggml.Tensor{
		{Name: "token_embd.weight", Shape: []uint64{1}, WriterTo: bytes.NewReader(make([]byte, 4))},
		{Name: "blk.0.attn_norm.weight", Shape: []uint64{1}, WriterTo: bytes.NewReader(make([]byte, 4))},
		{Name: "blk.0.ffn_down.weight", Shape: []uint64{1}, WriterTo: bytes.NewReader(make([]byte, 4))},
		{Name: "blk.0.ffn_gate.weight", Shape: []uint64{1}, WriterTo: bytes.NewReader(make([]byte, 4))},
		{Name: "blk.0.ffn_up.weight", Shape: []uint64{1}, WriterTo: bytes.NewReader(make([]byte, 4))},
		{Name: "blk.0.ffn_norm.weight", Shape: []uint64{1}, WriterTo: bytes.NewReader(make([]byte, 4))},
		{Name: "blk.0.attn_k.weight", Shape: []uint64{1}, WriterTo: bytes.NewReader(make([]byte, 4))},
		{Name: "blk.0.attn_output.weight", Shape: []uint64{1}, WriterTo: bytes.NewReader(make([]byte, 4))},
		{Name: "blk.0.attn_q.weight", Shape: []uint64{1}, WriterTo: bytes.NewReader(make([]byte, 4))},
		{Name: "blk.0.attn_v.weight", Shape: []uint64{1}, WriterTo: bytes.NewReader(make([]byte, 4))},
		{Name: "output.weight", Shape: []uint64{1}, WriterTo: bytes.NewReader(make([]byte, 4))},
	})

	w := createRequest(t, s.CreateHandler, api.CreateRequest{
		Model:    "test-qwen4",
		Files:    map[string]string{"file.gguf": digest},
		Renderer: "qwen4",
		Parser:   "qwen4",
		Stream:   &stream,
	})
	if w.Code != http.StatusOK {
		t.Fatalf("create: status %d, %s", w.Code, w.Body.String())
	}

	w = createRequest(t, s.ChatHandler, api.ChatRequest{
		Model:    "test-qwen4",
		Messages: []api.Message{{Role: "user", Content: "Hello"}},
		Think:    &api.ThinkValue{Value: "low"},
		Stream:   &stream,
	})
	if w.Code != http.StatusOK {
		t.Fatalf("chat: status %d, %s", w.Code, w.Body.String())
	}
	if want := "<|im_start|>system\nReasoning effort is set to low."; !strings.HasPrefix(mock.CompletionRequest.Prompt, want) {
		t.Errorf("chat prompt = %q, want it to start with %q", mock.CompletionRequest.Prompt, want)
	}

	w = createRequest(t, s.GenerateHandler, api.GenerateRequest{
		Model:  "test-qwen4",
		Prompt: "Hello",
		Think:  &api.ThinkValue{Value: "high"},
		Stream: &stream,
	})
	if w.Code != http.StatusOK {
		t.Fatalf("generate: status %d, %s", w.Code, w.Body.String())
	}
	if want := "<|im_start|>system\nReasoning effort is set to high."; !strings.HasPrefix(mock.CompletionRequest.Prompt, want) {
		t.Errorf("generate prompt = %q, want it to start with %q", mock.CompletionRequest.Prompt, want)
	}
}

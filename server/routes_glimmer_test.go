package server

import (
	"bytes"
	"encoding/json"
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

// Muse Glimmer 1.5 takes string reasoning effort levels on /api/chat and /api/generate
// and drops unfinished tool calls when cut off by DoneReasonLength.
func TestGlimmer15EffortAndCutOff(t *testing.T) {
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

	stream := false
	w := createRequest(t, s.CreateHandler, api.CreateRequest{
		Model:    "test-glimmer15",
		Files:    map[string]string{"file.gguf": digest},
		Renderer: "glimmer-1.5",
		Parser:   "glimmer",
		Stream:   &stream,
	})
	if w.Code != http.StatusOK {
		t.Fatalf("create: status %d, %s", w.Code, w.Body.String())
	}

	w = createRequest(t, s.ChatHandler, api.ChatRequest{
		Model:    "test-glimmer15",
		Messages: []api.Message{{Role: "user", Content: "Hello"}},
		Think:    &api.ThinkValue{Value: "low"},
		Stream:   &stream,
	})
	if w.Code != http.StatusOK {
		t.Fatalf("chat low: status %d, %s", w.Code, w.Body.String())
	}
	if want := "\n\nReasoning strength: 8.\n"; !strings.Contains(mock.CompletionRequest.Prompt, want) {
		t.Fatalf("chat prompt = %q, want %q", mock.CompletionRequest.Prompt, want)
	}

	w = createRequest(t, s.GenerateHandler, api.GenerateRequest{
		Model:  "test-glimmer15",
		Prompt: "Hello",
		Think:  &api.ThinkValue{Value: "high"},
		Stream: &stream,
	})
	if w.Code != http.StatusOK {
		t.Fatalf("generate high: status %d, %s", w.Code, w.Body.String())
	}

	// Unfinished tool call cut off by token limit should not error out.
	mock.CompletionResponse.Content = ` to=read<|message|><atem:function_calls><atem:invoke name="read"><atem:parameter name="path">a`
	mock.CompletionResponse.DoneReason = llm.DoneReasonLength
	w = createRequest(t, s.ChatHandler, api.ChatRequest{
		Model:    "test-glimmer15",
		Messages: []api.Message{{Role: "user", Content: "Read a"}},
		Tools:    []api.Tool{{Type: "function", Function: api.ToolFunction{Name: "read"}}},
		Stream:   &stream,
	})
	if w.Code != http.StatusOK {
		t.Fatalf("chat cutoff: status %d, %s", w.Code, w.Body.String())
	}
	var resp api.ChatResponse
	if err := json.Unmarshal(w.Body.Bytes(), &resp); err != nil {
		t.Fatalf("unmarshal cutoff response: %v", err)
	}
	if len(resp.Message.ToolCalls) != 0 {
		t.Fatalf("cutoff tool_calls = %v, want none", resp.Message.ToolCalls)
	}
}

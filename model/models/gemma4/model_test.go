package gemma4

import (
	"fmt"
	"os"
	"testing"

	fsggml "github.com/ollama/ollama/fs/ggml"
	"github.com/ollama/ollama/kvcache"
	"github.com/ollama/ollama/ml"
	"github.com/ollama/ollama/model"
)

// Gemma 4 ends a tool call with <|tool_response>, so it stops generation
// alongside <turn|> (#600).
func TestToolResponseStopsGeneration(t *testing.T) {
	tokens := make([]string, 107)
	for i := range tokens {
		tokens[i] = fmt.Sprintf("<unused%d>", i)
	}
	tokens[1], tokens[2] = "<eos>", "<bos>"
	tokens[49], tokens[50] = "<tool_call|>", "<|tool_response>"
	tokens[106] = "<turn|>"

	f, err := os.CreateTemp(t.TempDir(), "*.gguf")
	if err != nil {
		t.Fatal(err)
	}
	defer f.Close()

	if err := fsggml.WriteGGUF(f, fsggml.KV{
		"general.architecture":        "gemma4",
		"tokenizer.ggml.tokens":       tokens,
		"tokenizer.ggml.scores":       make([]float32, len(tokens)),
		"tokenizer.ggml.token_type":   make([]int32, len(tokens)),
		"tokenizer.ggml.bos_token_id": uint32(2),
		"tokenizer.ggml.eos_token_id": uint32(106),
	}, nil); err != nil {
		t.Fatal(err)
	}

	if _, err := f.Seek(0, 0); err != nil {
		t.Fatal(err)
	}
	meta, err := fsggml.Decode(f, -1)
	if err != nil {
		t.Fatal(err)
	}

	m, err := New(meta.KV())
	if err != nil {
		t.Fatal(err)
	}
	tp := m.(model.TextProcessor)

	for _, id := range []int32{50, 106} {
		if !tp.Is(id, model.SpecialEOS) {
			t.Errorf("token %d (%s) should stop generation", id, tokens[id])
		}
	}
	if tp.Is(49, model.SpecialEOS) {
		t.Errorf("token 49 (%s) should not stop generation", tokens[49])
	}
}

func TestSWAMemorySizedToWindow(t *testing.T) {
	for _, window := range []uint32{512, 1024} {
		f, err := os.CreateTemp(t.TempDir(), "*.gguf")
		if err != nil {
			t.Fatal(err)
		}
		if err := fsggml.WriteGGUF(f, fsggml.KV{
			"general.architecture":            "gemma4",
			"gemma4.attention.sliding_window": window,
			"tokenizer.ggml.tokens":           []string{"<pad>", "<eos>", "<bos>"},
			"tokenizer.ggml.scores":           []float32{0, 0, 0},
			"tokenizer.ggml.token_type":       []int32{0, 0, 0},
			"tokenizer.ggml.bos_token_id":     uint32(2),
			"tokenizer.ggml.eos_token_id":     uint32(1),
		}, nil); err != nil {
			t.Fatal(err)
		}
		if _, err := f.Seek(0, 0); err != nil {
			t.Fatal(err)
		}
		meta, err := fsggml.Decode(f, -1)
		f.Close()
		if err != nil {
			t.Fatal(err)
		}
		m, err := New(meta.KV())
		if err != nil {
			t.Fatal(err)
		}
		wc := m.(*Model).Cache.(*kvcache.WrapperCache)
		wc.SetLayerType(cacheTypeSWA)
		causal := wc.UnderlyingCache().(*kvcache.Causal)
		causal.SetConfig(ml.CacheConfig{CachePadding: 32})
		causal.Init(nil, ml.DTypeF16, 1, 65536, 512)
		// #624 requires swaMemory >= 2*window + 16 so ResumeWindow keeps the first prompt's window.
		if got := causal.ResumeWindow(0, 0, int32(window+100)); got != 0 {
			t.Fatalf("window=%d: unexpected initial ResumeWindow=%d", window, got)
		}
		if !causal.Continues(0, int32(window+100)) {
			t.Fatalf("window=%d: SWA memory too small for #624 kept-window resume", window)
		}
	}
}

func TestNewDraftScalarAndArrayKVHeads(t *testing.T) {
	decodeKV := func(kv fsggml.KV) fsggml.KV {
		t.Helper()
		f, err := os.CreateTemp(t.TempDir(), "*.gguf")
		if err != nil {
			t.Fatal(err)
		}
		defer f.Close()
		if err := fsggml.WriteGGUF(f, kv, nil); err != nil {
			t.Fatal(err)
		}
		if _, err := f.Seek(0, 0); err != nil {
			t.Fatal(err)
		}
		meta, err := fsggml.Decode(f, -1)
		if err != nil {
			t.Fatal(err)
		}
		return meta.KV()
	}

	// gemma4:e4b draft stores head_count_kv as a scalar uint32; gemma4:26b stores a per-layer array (#762).
	e4bKV := decodeKV(fsggml.KV{
		"general.architecture":                          "gemma4",
		"gemma4.draft.block_count":                      uint32(4),
		"gemma4.draft.embedding_length":                 uint32(256),
		"gemma4.draft.attention.head_count":             uint32(4),
		"gemma4.draft.attention.head_count_kv":          uint32(2),
		"gemma4.draft.attention.sliding_window_pattern": []bool{true, true, true, false},
	})
	d := newDraft(e4bKV)
	if d == nil || d.numKVHeads != 2 || d.numGlobalKVHeads != 2 {
		t.Fatalf("scalar draft kv heads = %+v, want numKVHeads=2 numGlobalKVHeads=2", d)
	}

	moeKV := decodeKV(fsggml.KV{
		"general.architecture":                          "gemma4",
		"gemma4.draft.block_count":                      uint32(4),
		"gemma4.draft.embedding_length":                 uint32(1024),
		"gemma4.draft.attention.head_count":             uint32(16),
		"gemma4.draft.attention.head_count_kv":          []int32{8, 8, 8, 2},
		"gemma4.draft.attention.sliding_window_pattern": []bool{true, true, true, false},
	})
	d2 := newDraft(moeKV)
	if d2 == nil || d2.numKVHeads != 8 || d2.numGlobalKVHeads != 2 {
		t.Fatalf("array draft kv heads = %+v, want numKVHeads=8 numGlobalKVHeads=2", d2)
	}
}

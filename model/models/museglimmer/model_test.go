package museglimmer

import (
	"os"
	"testing"

	fsggml "github.com/ollama/ollama/fs/ggml"
	"github.com/ollama/ollama/kvcache"
	"github.com/ollama/ollama/ml"
)

func TestSWAMemorySizedToWindow(t *testing.T) {
	const window = uint32(2048)
	f, err := os.CreateTemp(t.TempDir(), "*.gguf")
	if err != nil {
		t.Fatal(err)
	}
	if err := fsggml.WriteGGUF(f, fsggml.KV{
		"general.architecture":                  "muse-glimmer",
		"muse-glimmer.attention.sliding_window": window,
		"tokenizer.ggml.tokens":                 []string{"<pad>", "<eos>", "<bos>"},
		"tokenizer.ggml.scores":                 []float32{0, 0, 0},
		"tokenizer.ggml.token_type":             []int32{0, 0, 0},
		"tokenizer.ggml.bos_token_id":           uint32(2),
		"tokenizer.ggml.eos_token_id":           uint32(1),
		"tokenizer.ggml.eot_token_id":           uint32(1),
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

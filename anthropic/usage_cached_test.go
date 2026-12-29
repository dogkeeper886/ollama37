package anthropic

import (
	"encoding/json"
	"strings"
	"testing"

	"github.com/ollama/ollama/api"
)

func intPtr(v int) *int { return &v }

func TestUsageFromMetricsAndStreamCachedTokens(t *testing.T) {
	t.Run("nil_cached_preserves_input_tokens", func(t *testing.T) {
		u := UsageFromMetrics(api.Metrics{PromptEvalCount: 10, EvalCount: 2})
		b, _ := json.Marshal(u)
		if string(b) != `{"input_tokens":10,"output_tokens":2}` {
			t.Fatalf("got %s", string(b))
		}
	})

	t.Run("zero_cached_explicit", func(t *testing.T) {
		u := UsageFromMetrics(api.Metrics{PromptEvalCount: 10, PromptEvalCachedCount: intPtr(0), EvalCount: 2})
		b, _ := json.Marshal(u)
		if string(b) != `{"input_tokens":10,"cache_read_input_tokens":0,"output_tokens":2}` {
			t.Fatalf("got %s", string(b))
		}
	})

	t.Run("positive_splits_input_and_cached", func(t *testing.T) {
		u := UsageFromMetrics(api.Metrics{PromptEvalCount: 2410, PromptEvalCachedCount: intPtr(2409), EvalCount: 5})
		b, _ := json.Marshal(u)
		if string(b) != `{"input_tokens":1,"cache_read_input_tokens":2409,"output_tokens":5}` {
			t.Fatalf("got %s", string(b))
		}
	})

	t.Run("stream_message_delta_carries_cached", func(t *testing.T) {
		conv := NewStreamConverter("msg_1", "qwen3.5:9b")
		conv.Process(api.ChatResponse{Message: api.Message{Content: "hi"}})
		events := conv.Process(api.ChatResponse{
			Done:       true,
			DoneReason: "stop",
			Metrics: api.Metrics{
				PromptEvalCount:       1000,
				PromptEvalCachedCount: intPtr(950),
				EvalCount:             12,
			},
		})
		var deltaJSON string
		for _, ev := range events {
			if ev.Event == "message_delta" {
				b, _ := json.Marshal(ev.Data)
				deltaJSON = string(b)
			}
		}
		if !strings.Contains(deltaJSON, `"input_tokens":50`) || !strings.Contains(deltaJSON, `"cache_read_input_tokens":950`) {
			t.Fatalf("unexpected message_delta: %s", deltaJSON)
		}
	})
}

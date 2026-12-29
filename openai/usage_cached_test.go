package openai

import (
	"encoding/json"
	"strings"
	"testing"

	"github.com/ollama/ollama/api"
)

func intPtr(v int) *int { return &v }

func TestToUsageCachedTokens(t *testing.T) {
	t.Run("omitted_when_nil", func(t *testing.T) {
		u := ToUsage(api.ChatResponse{Metrics: api.Metrics{PromptEvalCount: 100, EvalCount: 20}})
		if u.PromptTokensDetails != nil {
			t.Fatalf("expected nil details, got %+v", u.PromptTokensDetails)
		}
		b, _ := json.Marshal(u)
		if strings.Contains(string(b), "prompt_tokens_details") {
			t.Fatalf("unexpected prompt_tokens_details in %s", string(b))
		}
	})

	t.Run("zero_included", func(t *testing.T) {
		u := ToUsage(api.ChatResponse{Metrics: api.Metrics{
			PromptEvalCount:       100,
			PromptEvalCachedCount: intPtr(0),
			EvalCount:             20,
		}})
		b, _ := json.Marshal(u)
		if !strings.Contains(string(b), `"prompt_tokens_details":{"cached_tokens":0}`) {
			t.Fatalf("missing zero cached_tokens in %s", string(b))
		}
	})

	t.Run("positive_chat_and_generate", func(t *testing.T) {
		u := ToUsage(api.ChatResponse{Metrics: api.Metrics{
			PromptEvalCount:       2410,
			PromptEvalCachedCount: intPtr(2409),
			EvalCount:             15,
		}})
		if u.PromptTokens != 2410 || u.PromptTokensDetails == nil || u.PromptTokensDetails.CachedTokens != 2409 {
			t.Fatalf("unexpected usage: %+v", u)
		}
		ug := ToUsageGenerate(api.GenerateResponse{Metrics: api.Metrics{
			PromptEvalCount:       2410,
			PromptEvalCachedCount: intPtr(2409),
			EvalCount:             15,
		}})
		if ug.PromptTokensDetails == nil || ug.PromptTokensDetails.CachedTokens != 2409 {
			t.Fatalf("unexpected generate usage: %+v", ug)
		}
	})
}

package api

import (
	"encoding/json"
	"testing"
)

func intPtr(v int) *int { return &v }

func TestMetricsCachedPromptJSON(t *testing.T) {
	tests := []struct {
		name  string
		count *int
		want  string
	}{
		{name: "nil_omitted", count: nil, want: `{}`},
		{name: "zero_included", count: intPtr(0), want: `{"prompt_eval_cached_count":0}`},
		{name: "positive", count: intPtr(42), want: `{"prompt_eval_cached_count":42}`},
	}
	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			data, err := json.Marshal(Metrics{PromptEvalCachedCount: tc.count})
			if err != nil {
				t.Fatalf("marshal: %v", err)
			}
			if string(data) != tc.want {
				t.Fatalf("got %s, want %s", string(data), tc.want)
			}
			var decoded Metrics
			if err := json.Unmarshal(data, &decoded); err != nil {
				t.Fatalf("unmarshal: %v", err)
			}
			if tc.count == nil {
				if decoded.PromptEvalCachedCount != nil {
					t.Fatalf("got %d, want nil", *decoded.PromptEvalCachedCount)
				}
			} else if decoded.PromptEvalCachedCount == nil || *decoded.PromptEvalCachedCount != *tc.count {
				t.Fatalf("got %v, want %d", decoded.PromptEvalCachedCount, *tc.count)
			}
		})
	}
}

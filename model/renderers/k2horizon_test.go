package renderers

import (
	"strings"
	"testing"

	"github.com/ollama/ollama/api"
)

func TestK2HorizonRenderer(t *testing.T) {
	r := rendererForName("k2-horizon")
	if r == nil {
		t.Fatal("k2-horizon renderer is not registered")
	}

	msgs := []api.Message{
		{Role: "system", Content: "Be brief."},
		{Role: "user", Content: "Hi"},
	}

	// Default (high thinking)
	got, err := r.Render(msgs, nil, nil)
	if err != nil {
		t.Fatal(err)
	}
	want := "<|ifm|begin_of_text|><|ifm|im_start|>system\nBe brief.<|ifm|im_end|><|ifm|im_start|>user\nHi<|ifm|im_end|><|ifm|im_start|>assistant\n<ifm|think>\n"
	if got != want {
		t.Fatalf("default render:\ngot:  %q\nwant: %q", got, want)
	}

	// Think disabled
	gotNoThink, err := r.Render(msgs, nil, &api.ThinkValue{Value: false})
	if err != nil {
		t.Fatal(err)
	}
	if !strings.HasSuffix(gotNoThink, "<|ifm|im_start|>assistant\n<ifm|think>\n</ifm|think>\n") {
		t.Fatalf("think=false suffix mismatch: %q", gotNoThink)
	}

	// Effort levels
	gotMed, err := r.Render(msgs, nil, &api.ThinkValue{Value: "medium"})
	if err != nil || !strings.HasSuffix(gotMed, "<ifm|think_fast>\n") {
		t.Fatalf("medium effort mismatch: %q, err=%v", gotMed, err)
	}
	gotLow, err := r.Render(msgs, nil, &api.ThinkValue{Value: "low"})
	if err != nil || !strings.HasSuffix(gotLow, "<ifm|think_faster>\n") {
		t.Fatalf("low effort mismatch: %q, err=%v", gotLow, err)
	}

	// Tools
	tools := []api.Tool{{
		Type: "function",
		Function: api.ToolFunction{
			Name:        "get_weather",
			Description: "Get weather",
			Parameters: api.ToolFunctionParameters{
				Type:     "object",
				Required: []string{"city"},
				Properties: map[string]api.ToolProperty{
					"city": {Type: api.PropertyType{"string"}, Description: "City name"},
				},
			},
		},
	}}
	gotTools, err := r.Render(msgs, tools, nil)
	if err != nil {
		t.Fatal(err)
	}
	for _, needle := range []string{"<ifm|tools>", "## get_weather", "`city` *(string, required)*", "<ifm|tool_calls>", "Be brief."} {
		if !strings.Contains(gotTools, needle) {
			t.Fatalf("tools render missing %q:\n%s", needle, gotTools)
		}
	}
}

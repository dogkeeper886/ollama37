package parsers

import (
	"testing"

	"github.com/ollama/ollama/api"
)

func TestGemma4ParserMultipleToolCallIndices(t *testing.T) {
	tools := []api.Tool{
		tool("get_weather", map[string]api.ToolProperty{
			"city": {Type: api.PropertyType{"string"}},
		}),
	}

	parser := ParserForName("gemma4")
	if parser == nil {
		t.Fatal("gemma4 parser is not registered")
	}
	parser.Init(tools, nil)

	in := "Checking both." +
		"<|tool_call>call:get_weather{city:<|\"|>Tokyo<|\"|>}<tool_call|>" +
		"<|tool_call>call:get_weather{city:<|\"|>Paris<|\"|>}<tool_call|>"

	content, thinking, calls, err := parser.Add(in, true)
	if err != nil {
		t.Fatal(err)
	}
	if thinking != "" {
		t.Fatalf("thinking = %q, want empty", thinking)
	}
	if content != "Checking both." {
		t.Fatalf("content = %q, want %q", content, "Checking both.")
	}
	if len(calls) != 2 {
		t.Fatalf("tool calls = %d, want 2", len(calls))
	}
	if calls[0].Function.Index != 0 || calls[1].Function.Index != 1 {
		t.Fatalf("indices = %d, %d; want 0, 1", calls[0].Function.Index, calls[1].Function.Index)
	}
	if got := calls[0].Function.Arguments["city"]; got != "Tokyo" {
		t.Fatalf("first city = %#v, want %q", got, "Tokyo")
	}
	if got := calls[1].Function.Arguments["city"]; got != "Paris" {
		t.Fatalf("second city = %#v, want %q", got, "Paris")
	}
}

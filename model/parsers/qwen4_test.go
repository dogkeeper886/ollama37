package parsers

// Qwen4 answers into the prompt's open think block, closes it with the think
// close tag, and emits XML tool calls, so its body parser is the qwen3.5 one.
// These cases pin the exact body shape: no newline inside the think block and a
// tool call that abuts the content.

import (
	"strconv"
	"strings"
	"testing"
	"unicode/utf8"

	"github.com/ollama/ollama/api"
)

const (
	qwen4TestThinkOpen  = "<" + "think" + ">"
	qwen4TestThinkClose = "<" + "/" + "think" + ">"
)

// qwen4TestParser readies the qwen4 parser as the server does: main's
// Parser.Init takes no think value, so SetThinkValue carries it first.
func qwen4TestParser(t *testing.T, tools []api.Tool, think *api.ThinkValue) Parser {
	t.Helper()
	parser, ok := ParserForName("qwen4").(*Qwen35Parser)
	if !ok {
		t.Fatal("qwen4 parser is not registered")
	}
	parser.SetThinkValue(think)
	parser.Init(tools, nil)
	return parser
}

func qwen4TestTools() []api.Tool {
	return []api.Tool{
		tool("get_weather", map[string]api.ToolProperty{
			"city": {Type: api.PropertyType{"string"}},
		}),
		tool("set_uv_threshold", map[string]api.ToolProperty{
			"index": {Type: api.PropertyType{"integer"}},
		}),
	}
}

func TestQwen4ParserReferenceContinuationAtEverySplit(t *testing.T) {
	const continuation = "Need weather and UV for Montréal." +
		"</think>" +
		"I'll check both." +
		"<tool_call>\n<function=get_weather>\n<parameter=city>\nMontréal\n</parameter>\n</function>\n</tool_call>" +
		"<tool_call>\n<function=set_uv_threshold>\n<parameter=index>\n5\n</parameter>\n</function>\n</tool_call>"

	tools := qwen4TestTools()
	assertResult := func(t *testing.T, chunks []string) {
		t.Helper()
		var content, thinking strings.Builder
		var calls []api.ToolCall

		parser := qwen4TestParser(t, tools, &api.ThinkValue{Value: "high"})
		for i, chunk := range chunks {
			chunkContent, chunkThinking, chunkCalls, err := parser.Add(chunk, i == len(chunks)-1)
			if err != nil {
				t.Fatalf("chunk %d parse failed: %v", i, err)
			}
			content.WriteString(chunkContent)
			thinking.WriteString(chunkThinking)
			calls = append(calls, chunkCalls...)
		}

		if got, want := thinking.String(), "Need weather and UV for Montréal."; got != want {
			t.Fatalf("thinking = %q, want %q", got, want)
		}
		if got, want := content.String(), "I'll check both."; got != want {
			t.Fatalf("content = %q, want %q", got, want)
		}
		if len(calls) != 2 {
			t.Fatalf("tool calls = %d, want 2", len(calls))
		}
		if got, want := calls[0].Function.Name, "get_weather"; got != want {
			t.Fatalf("first tool name = %q, want %q", got, want)
		}
		if got, want := calls[0].Function.Index, 0; got != want {
			t.Fatalf("first tool index = %d, want %d", got, want)
		}
		if got, ok := calls[0].Function.Arguments["city"]; !ok || got != "Montréal" {
			t.Fatalf("city argument = %#v, %v; want %q, true", got, ok, "Montréal")
		}
		if got, want := calls[1].Function.Name, "set_uv_threshold"; got != want {
			t.Fatalf("second tool name = %q, want %q", got, want)
		}
		if got, want := calls[1].Function.Index, 1; got != want {
			t.Fatalf("second tool index = %d, want %d", got, want)
		}
		if got, ok := calls[1].Function.Arguments["index"]; !ok || got != 5 {
			t.Fatalf("index argument = %#v, %v; want 5, true", got, ok)
		}
	}

	for split := range len(continuation) + 1 {
		if !utf8.ValidString(continuation[:split]) || !utf8.ValidString(continuation[split:]) {
			continue
		}
		t.Run("split_"+strconv.Itoa(split), func(t *testing.T) {
			assertResult(t, []string{continuation[:split], continuation[split:]})
		})
	}

	var runeChunks []string
	for _, r := range continuation {
		runeChunks = append(runeChunks, string(r))
	}
	t.Run("one_rune_per_chunk", func(t *testing.T) {
		assertResult(t, runeChunks)
	})
}

func TestQwen4ParserThinkingOff(t *testing.T) {
	const continuation = "Answer directly." +
		"<tool_call>\n<function=get_weather>\n<parameter=city>\nParis\n</parameter>\n</function>\n</tool_call>"

	parser := qwen4TestParser(t, qwen4TestTools(), &api.ThinkValue{Value: false})
	content, thinking, calls, err := parser.Add(continuation, true)
	if err != nil {
		t.Fatal(err)
	}
	if thinking != "" {
		t.Fatalf("thinking = %q, want empty", thinking)
	}
	if want := "Answer directly."; content != want {
		t.Fatalf("content = %q, want %q", content, want)
	}
	if len(calls) != 1 {
		t.Fatalf("tool calls = %d, want 1", len(calls))
	}
	if got, ok := calls[0].Function.Arguments["city"]; !ok || got != "Paris" {
		t.Fatalf("city argument = %#v, %v; want %q, true", got, ok, "Paris")
	}
}

func TestQwen4ParserMalformedAndControlLikeContent(t *testing.T) {
	tests := []struct {
		name         string
		continuation string
		wantContent  string
		wantThinking string
	}{
		{
			name:         "ordinary control-like text",
			continuation: "Plan" + "</think>" + "ordinary <tool_calling> marker.",
			wantContent:  "ordinary <tool_calling> marker.",
			wantThinking: "Plan",
		},
		// Upstream's "truncated tool call" case is omitted: it relies on the
		// done-time flush in Qwen3CoderParser, which the fork does not carry.
		{
			// The prompt already opened thinking; a repeated open still parses.
			name:         "repeated think open",
			continuation: " " + qwen4TestThinkOpen + "Plan" + qwen4TestThinkClose + "Answer",
			wantContent:  "Answer",
			wantThinking: "Plan",
		},
	}

	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			parser := qwen4TestParser(t, nil, &api.ThinkValue{Value: true})
			content, thinking, calls, err := parser.Add(tt.continuation, true)
			if err != nil {
				t.Fatal(err)
			}
			if content != tt.wantContent || thinking != tt.wantThinking || len(calls) != 0 {
				t.Fatalf("parsed content=%q thinking=%q calls=%d; want content=%q thinking=%q calls=0",
					content, thinking, len(calls), tt.wantContent, tt.wantThinking)
			}
		})
	}
}

func TestQwen4ParserCapabilities(t *testing.T) {
	parser := ParserForName("qwen4")
	if !parser.HasToolSupport() || !parser.HasThinkingSupport() {
		t.Fatal("qwen4 parser must support tools and thinking")
	}
}

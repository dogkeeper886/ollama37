package renderers

import (
	"bytes"
	"encoding/json"
	"fmt"
	"os"
	"os/exec"
	"testing"

	"github.com/ollama/ollama/api"
	"github.com/ollama/ollama/model/parsers"
)

// Adapted from upstream Ollama's inkling2_reference_test.go. main's tool types are plain maps, so
// argument and property order come from json.Marshal, and the image and audio cases are gone:
// this fork runs Inkling 2's text model only.

type inkling2JinjaMessage struct {
	Role       string         `json:"role"`
	Content    any            `json:"content"`
	Reasoning  string         `json:"reasoning_content,omitempty"`
	Name       string         `json:"name,omitempty"`
	ToolCallID string         `json:"tool_call_id,omitempty"`
	ToolCalls  []api.ToolCall `json:"tool_calls,omitempty"`
}

type inkling2JinjaInput struct {
	Messages            any  `json:"messages"`
	Tools               any  `json:"tools,omitempty"`
	Effort              any  `json:"reasoning_effort,omitempty"`
	AddGenerationPrompt bool `json:"add_generation_prompt"`
}

type inkling2JinjaResult struct {
	Prompt string
	Error  string
}

type inkling2ParityCase struct {
	name     string
	messages []api.Message
	tools    []api.Tool
	think    *api.ThinkValue
	// rawTools is literal reference input where the API decodes omitted tool schema fields.
	rawTools json.RawMessage
}

// inkling2ReferenceTools writes tools as a client sends them: main's parameters type writes a
// missing type, properties or required list as "", null and null, which a client leaves out.
func inkling2ReferenceTools(t *testing.T, tools []api.Tool) any {
	t.Helper()
	raw, err := json.Marshal(tools)
	if err != nil {
		t.Fatal(err)
	}
	decoder := json.NewDecoder(bytes.NewReader(raw))
	decoder.UseNumber()
	var specs []map[string]any
	if err := decoder.Decode(&specs); err != nil {
		t.Fatal(err)
	}
	for _, spec := range specs {
		parameters := spec["function"].(map[string]any)["parameters"].(map[string]any)
		if parameters["type"] == "" {
			delete(parameters, "type")
		}
		for _, key := range []string{"properties", "required"} {
			if parameters[key] == nil {
				delete(parameters, key)
			}
		}
	}
	return specs
}

func (c inkling2ParityCase) referenceInput(t *testing.T) inkling2JinjaInput {
	messages := make([]inkling2JinjaMessage, 0, len(c.messages))
	for _, m := range c.messages {
		messages = append(messages, inkling2JinjaMessage{
			Role: m.Role, Content: m.Content, Reasoning: m.Thinking, Name: m.ToolName,
			ToolCallID: m.ToolCallID, ToolCalls: m.ToolCalls,
		})
	}
	input := inkling2JinjaInput{Messages: messages, AddGenerationPrompt: true}
	if c.tools != nil {
		input.Tools = inkling2ReferenceTools(t, c.tools)
	}
	if c.rawTools != nil {
		input.Tools = c.rawTools
	}
	if c.think != nil {
		input.Effort = c.think.Value
		if b, ok := c.think.Value.(bool); ok {
			// Ollama booleans select named levels.
			input.Effort = map[bool]string{false: "none", true: "high"}[b]
		}
	}
	return input
}

// TestInkling2RendererMatchesJinja2Reference keeps the exact prompts and
// errors runnable in ordinary Go tests. Set VERIFY_JINJA2=1 and point
// INKLING2_JINJA_PYTHON at Python with Transformers 5.x to verify the
// expectations against the publisher template.
func TestInkling2RendererMatchesJinja2Reference(t *testing.T) {
	const end = "<|end_message|>"
	const stop = "<|content_model_end_sampling|>"
	const effort = "<|message_system|><|content_text|>Thinking effort level: "
	const system = "<|message_system|><|content_text|>"
	const user = "<|message_user|><|content_text|>"
	const assistant = "<|message_model|>"
	const tool = "<|message_tool|>"
	const lookupThinking = assistant + "lookup<|content_thinking|>Find it" + end
	const lookupText = assistant + "lookup<|content_text|>Looking" + end
	const lookupCall = assistant + `lookup<|content_invoke_tool_json|>{"name":"lookup","args":{"A":{"z":1.0,"a":null},"z":"café"}}` + end
	const saveCall = assistant + `save<|content_invoke_tool_json|>{"name":"save","args":{}}` + end
	const registry = `<|message_system|>tool_declare<|content_xml|>[{"description":"","name":"lookup","parameters":{"properties":{"A":{"type":"number"},"z":{"type":"string"}},"type":"object"},"type":"function"}]` + end
	lookup := api.ToolCall{ID: "shared", Function: api.ToolCallFunction{Name: "lookup", Arguments: api.ToolCallFunctionArguments{
		"z": "café", "A": json.RawMessage(`{"z":1.0,"a":null}`),
	}}}
	save := api.ToolCall{ID: "shared", Function: api.ToolCallFunction{Name: "save"}}
	declarations := []api.Tool{{Function: api.ToolFunction{Name: "lookup", Parameters: api.ToolFunctionParameters{
		Type: "object", Properties: map[string]api.ToolProperty{"z": {Type: api.PropertyType{"string"}}, "A": {Type: api.PropertyType{"number"}}},
	}}}}
	tests := []struct {
		inkling2ParityCase
		want inkling2JinjaResult
	}{
		{inkling2ParityCase{name: "empty"}, inkling2JinjaResult{Prompt: effort + "0.9" + end}},
		{inkling2ParityCase{name: "user", messages: []api.Message{{Role: "user", Content: "Hello"}}}, inkling2JinjaResult{Prompt: effort + "0.9" + end + user + "Hello" + end}},
		{inkling2ParityCase{name: "system only", messages: []api.Message{{Role: "system", Content: "Guide"}}}, inkling2JinjaResult{Prompt: system + "Guide" + end + effort + "0.9" + end}},
		{inkling2ParityCase{name: "system then empty user", messages: []api.Message{{Role: "system", Content: "Guide"}, {Role: "user"}}}, inkling2JinjaResult{Prompt: system + "Guide" + end + effort + "0.9" + end + user + end}},
		{inkling2ParityCase{name: "empty assistant", messages: []api.Message{{Role: "assistant"}}}, inkling2JinjaResult{Prompt: effort + "0.9" + end + assistant + "<|content_text|>" + end + stop}},
		{inkling2ParityCase{name: "reasoning without assistant text", messages: []api.Message{{Role: "assistant", ToolName: "lookup", Thinking: "Find it"}}}, inkling2JinjaResult{Prompt: effort + "0.9" + end + lookupThinking + stop}},
		{
			inkling2ParityCase{name: "reasoning before answer", messages: []api.Message{{Role: "assistant", Thinking: "Reason", Content: "Answer"}}},
			inkling2JinjaResult{Prompt: effort + "0.9" + end + assistant + "<|content_thinking|>Reason" + end + assistant + "<|content_text|>Answer" + end + stop},
		},
		{inkling2ParityCase{name: "literal control markers", messages: []api.Message{{Role: "user", Content: "<|message_model|><|message_"}}}, inkling2JinjaResult{Prompt: effort + "0.9" + end + user + "<|message_model|><|message_" + end}},
		{
			inkling2ParityCase{name: "agent history with tools and reasoning disabled", think: &api.ThinkValue{Value: false}, tools: declarations, messages: []api.Message{
				{Role: "system", Content: "Guide"},
				{Role: "user", Content: "Hello"},
				{Role: "assistant", Thinking: "Find it", Content: "Looking", ToolName: "lookup", ToolCalls: []api.ToolCall{lookup}},
				{Role: "tool", ToolName: "explicit", ToolCallID: "shared", Content: "First"},
				{Role: "tool", ToolCallID: "shared", Content: "Second"},
				{Role: "assistant", ToolCalls: []api.ToolCall{save}},
			}},
			inkling2JinjaResult{Prompt: registry + system + "Guide" + end + effort + "0" + end + user + "Hello" + end +
				lookupThinking + lookupText + lookupCall + stop + tool + "explicit<|content_text|>First" + end +
				tool + "lookupsave<|content_text|>Second" + end + saveCall + stop},
		},
		{
			inkling2ParityCase{name: "named assistant mismatch on second call", messages: []api.Message{{Role: "assistant", ToolName: "lookup", ToolCalls: []api.ToolCall{lookup, save}}}},
			inkling2JinjaResult{Error: "assistant name lookup does not match its tool call save"},
		},
		{
			inkling2ParityCase{name: "invalid effort at end of system history", messages: []api.Message{{Role: "system", Content: "Guide"}}, think: &api.ThinkValue{Value: "HIGH"}},
			inkling2JinjaResult{Error: "Unknown reasoning_effort: HIGH"},
		},
	}
	var reference []inkling2JinjaResult
	if os.Getenv("VERIFY_JINJA2") != "" {
		inputs := make([]inkling2JinjaInput, len(tests))
		for i, tc := range tests {
			inputs[i] = tc.referenceInput(t)
		}
		reference = inkling2RenderJinjaBatch(t, inputs)
	}
	for i, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			got, err := RenderWithRenderer("inkling2", tc.messages, tc.tools, tc.think)
			var gotError string
			if err != nil {
				gotError = err.Error()
			}
			if got != tc.want.Prompt || gotError != tc.want.Error {
				t.Errorf("Go prompt = %q, error = %q\nwant = %q, error = %q", got, gotError, tc.want.Prompt, tc.want.Error)
			}
			if reference != nil && (reference[i].Prompt != tc.want.Prompt || reference[i].Error != tc.want.Error) {
				t.Errorf("Jinja prompt = %q, error = %q\nwant = %q, error = %q", reference[i].Prompt, reference[i].Error, tc.want.Prompt, tc.want.Error)
			}
		})
	}
}

// TestInkling2RendererJinjaParity compares the Go renderer with the pinned
// fixture using the actual Transformers Jinja engine. The same inputs test
// history framing as well as the prompt suffix at each terminal role.
func TestInkling2RendererJinjaParity(t *testing.T) {
	user := api.Message{Role: "user", Content: "What is 7 + 5? Answer with just the number."}
	system := api.Message{Role: "system", Content: "  Use examples.\n"}
	tool := api.Tool{Type: "function", Function: api.ToolFunction{
		Name: "lookup", Description: "Search café 🌍 <&>'",
		Parameters: api.ToolFunctionParameters{
			Type: "object",
			Properties: map[string]api.ToolProperty{
				"z": {Type: api.PropertyType{"array"}, Items: map[string]any{"type": []string{"number", "null"}, "maximum": json.Number("1e16"), "default": nil}},
				"A": {AnyOf: []api.ToolProperty{{Type: api.PropertyType{"null"}}, {Type: api.PropertyType{"string"}}}},
			},
			Required: []string{"A", "z"},
			Defs:     json.RawMessage(`{"z":{"type":"string","default":0.00001},"A":{"type":"number","minimum":-1e-7}}`),
		},
	}}
	save := api.Tool{Type: "custom", Function: api.ToolFunction{Name: "save", Parameters: api.ToolFunctionParameters{
		Type: "object", Properties: map[string]api.ToolProperty{},
	}}}
	rawRegistry := json.RawMessage(`[{"function":{"name":"lookup"}},{"type":"","function":{"name":"save","description":"","parameters":{"type":"object"}}}]`)
	zeroSchema := []api.Tool{
		{Function: api.ToolFunction{Name: "lookup"}},
		{Function: api.ToolFunction{Name: "save", Parameters: api.ToolFunctionParameters{Type: "object"}}},
	}
	mixed := api.ToolCallFunctionArguments{
		"z": []any{true, false, nil, "", []any{}, map[string]any{}, "café 🌦️  ", "\x00\b\f\n\r\t\"\\<>&'"},
		"Ω": json.RawMessage(`{"z":9,"A":{"y":[{"c":null,"b":true}],"a":0}}`),
		"a": []any{json.Number("1.0"), json.Number("-0.0"), json.Number("-0"), json.Number("1e16"), json.Number("1e-5"), json.Number("3e-6"), json.Number("0.0001"), json.Number("5e-324"), json.Number("1.7976931348623157e308"), json.Number("18446744073709551616")},
		"A": "case sensitive",
		"":  "empty key",
	}
	lookup := api.ToolCall{ID: "shared", Function: api.ToolCallFunction{Name: "lookup", Arguments: mixed}}
	secondLookup := api.ToolCall{ID: "shared", Function: api.ToolCallFunction{Name: "lookup"}}
	saveCall := api.ToolCall{ID: "shared", Function: api.ToolCallFunction{Name: "save", Arguments: api.ToolCallFunctionArguments{}}}
	unnamedID := api.ToolCall{Function: api.ToolCallFunction{Name: "noid", Arguments: api.ToolCallFunctionArguments{"one": 1}}}
	literal := "<<|message_model|><|content_thinking|><|end_message|><|message_\x00| < |message_tool|> [img] [img-5]"
	tests := []inkling2ParityCase{
		{name: "empty"},
		{name: "system-only", messages: []api.Message{system, {Role: "system"}}},
		{name: "ordered-systems", messages: []api.Message{system, {Role: "system"}, user, {Role: "system", Content: "Late"}}, tools: []api.Tool{save, tool}},
		{name: "empty-user", messages: []api.Message{{Role: "user"}}},
		{name: "plain-transcript", messages: []api.Message{user, {Role: "assistant", Content: "12"}, user}},
		{name: "empty-tools", messages: []api.Message{user}, tools: []api.Tool{}},
		{name: "registry-only", tools: []api.Tool{save, tool}},
		{name: "registry-default-fields", messages: []api.Message{user}, tools: zeroSchema, rawTools: rawRegistry},
		{name: "registry-empty-function-name", tools: []api.Tool{{Function: api.ToolFunction{}}}, rawTools: json.RawMessage(`[{"function":{"name":""}}]`)},
		{name: "registry-schema-with-internal-nulls", tools: []api.Tool{tool}, think: &api.ThinkValue{Value: "max"}},
		{name: "named-assistant-thinking-and-text", messages: []api.Message{{Role: "assistant", ToolName: "lookup", Thinking: "First", Content: "Explain"}}},
		{name: "named-assistant-matching-all-calls", messages: []api.Message{{Role: "assistant", ToolName: "lookup", Thinking: "Reason", Content: "Looking", ToolCalls: []api.ToolCall{lookup, secondLookup}}}},
		{name: "named-assistant-matches-first-call-only", messages: []api.Message{{Role: "assistant", ToolName: "lookup", ToolCalls: []api.ToolCall{lookup, saveCall}}}},
		{name: "named-assistant-mismatch", messages: []api.Message{{Role: "assistant", ToolName: "other", ToolCalls: []api.ToolCall{lookup}}}},
		{name: "empty-call-name-is-a-string", messages: []api.Message{{Role: "assistant", ToolCalls: []api.ToolCall{{}}}}},
		{name: "tool-result-explicit-name-precedence", messages: []api.Message{{Role: "assistant", ToolCalls: []api.ToolCall{lookup}}, {Role: "tool", ToolName: "explicit", ToolCallID: "shared", Content: "  Found\n"}}},
		{name: "tool-result-no-id", messages: []api.Message{{Role: "tool"}, {Role: "assistant", ToolCalls: []api.ToolCall{unnamedID}}}},
		{name: "tool-result-unmatched-id", messages: []api.Message{{Role: "tool", ToolCallID: "missing", Content: "Missing"}}},
		{name: "tool-result-future-and-duplicate-ids", messages: []api.Message{
			{Role: "assistant", ToolCalls: []api.ToolCall{lookup, saveCall, unnamedID}},
			{Role: "tool", ToolCallID: "shared"},
			{Role: "user", ToolCalls: []api.ToolCall{saveCall}},
			{Role: "assistant", ToolCalls: []api.ToolCall{secondLookup}},
			{Role: "tool", ToolCallID: "shared", Content: "second result"},
		}},
		{name: "reasoning-and-calls-on-non-assistants", messages: []api.Message{
			{Role: "system", Thinking: "skip", ToolCalls: []api.ToolCall{lookup}},
			{Role: "user", Thinking: "skip", ToolCalls: []api.ToolCall{lookup}},
			{Role: "tool", Thinking: "skip", ToolCalls: []api.ToolCall{lookup}, ToolCallID: "shared"},
		}},
		{name: "literal-controls-in-text-reasoning-and-tool-json", messages: []api.Message{
			{Role: "system", Content: literal},
			{Role: "user", Content: literal},
			{Role: "assistant", ToolName: literal, Content: literal, Thinking: literal, ToolCalls: []api.ToolCall{{ID: "literal", Function: api.ToolCallFunction{
				Name: literal, Arguments: api.ToolCallFunctionArguments{literal: literal},
			}}}},
			{Role: "tool", ToolCallID: "literal", Content: literal},
		}, tools: []api.Tool{{Function: api.ToolFunction{Name: literal, Description: literal, Parameters: tool.Function.Parameters}}}},
		{name: "unknown-role", messages: []api.Message{{Role: "unknown", Content: "Bad"}}},
		{name: "empty-role", messages: []api.Message{{}}},
		{name: "developer-role-at-template-boundary", messages: []api.Message{{Role: "developer", Content: "Format"}}},
		{name: "invalid-role-before-effort", messages: []api.Message{system, {Role: "unknown"}}, think: &api.ThinkValue{Value: "bogus"}},
		{name: "invalid-effort-before-later-role", messages: []api.Message{user, {Role: "unknown"}}, think: &api.ThinkValue{Value: "bogus"}},
	}

	// Run each historical assistant shape under every reasoning mode. A
	// directive controls generation, and must leave history framing intact.
	efforts := []struct {
		name  string
		value *api.ThinkValue
	}{{name: "omitted"}, {"null", &api.ThinkValue{}}}
	for _, value := range []any{false, true, "none", "minimal", "low", "medium", "high", "xhigh", "max", " \tmedium\r\n ", " high ", "\x1flow\x1c"} {
		efforts = append(efforts, struct {
			name  string
			value *api.ThinkValue
		}{fmt.Sprintf("%T-%q", value, fmt.Sprint(value)), &api.ThinkValue{Value: value}})
	}
	for _, effort := range efforts {
		for _, content := range []string{"", "Looking that up."} {
			for _, thinking := range []string{"", "Check both tools."} {
				for _, calls := range [][]api.ToolCall{nil, {lookup}, {lookup, saveCall}} {
					name := fmt.Sprintf("effort/%s/text=%t/reasoning=%t/calls=%d", effort.name, content != "", thinking != "", len(calls))
					tests = append(tests, inkling2ParityCase{name: name, messages: []api.Message{system, user, {
						Role: "assistant", Content: content, Thinking: thinking, ToolCalls: calls,
					}}, think: effort.value, tools: []api.Tool{tool, save}})
				}
			}
		}
	}
	for _, value := range []string{"", " ", "none!", "HIGH", "0.125", "ultra"} {
		tests = append(tests, inkling2ParityCase{name: fmt.Sprintf("invalid-effort-%q", value), messages: []api.Message{user}, think: &api.ThinkValue{Value: value}})
	}
	pipeline := []api.Message{
		user,
		{Role: "assistant", Thinking: "Look it up.", ToolCalls: []api.ToolCall{lookup}},
		{Role: "tool", ToolCallID: "shared", Content: "12"},
		{Role: "assistant", Content: "Found it.", Thinking: "Save that.", ToolCalls: []api.ToolCall{saveCall}},
		{Role: "tool", ToolName: "save", ToolCallID: "shared"},
		{Role: "assistant", Content: "The result is 12."},
		user,
	}
	for _, effort := range efforts {
		tests = append(tests, inkling2ParityCase{
			name: "arithmetic/" + effort.name, messages: []api.Message{user}, think: effort.value,
		})
		for end := 1; end <= len(pipeline); end++ {
			tests = append(tests, inkling2ParityCase{
				name:     fmt.Sprintf("agent-transcript/%s/%d-%s", effort.name, end, pipeline[end-1].Role),
				messages: pipeline[:end], tools: []api.Tool{tool, save}, think: effort.value,
			})
		}
	}

	if os.Getenv("VERIFY_JINJA2") == "" {
		t.Skip("set VERIFY_JINJA2=1 to run publisher Jinja comparison")
	}
	inputs := make([]inkling2JinjaInput, len(tests))
	for i, tc := range tests {
		inputs[i] = tc.referenceInput(t)
	}
	results := inkling2RenderJinjaBatch(t, inputs)
	for i, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			got, err := RenderWithRenderer("inkling2", tc.messages, tc.tools, tc.think)
			want := results[i]
			if want.Error != "" || err != nil {
				if err == nil || err.Error() != want.Error || got != "" {
					t.Fatalf("Go error = %v, prompt = %q\nJinja error = %q, prompt = %q", err, got, want.Error, want.Prompt)
				}
				return
			}
			if got != want.Prompt {
				t.Fatalf("Go    %q\nJinja %q", got, want.Prompt)
			}
		})
	}
}

func TestInkling2ParserRendererToolLoopRoundTrip(t *testing.T) {
	const effort = "<|message_system|><|content_text|>Thinking effort level: 0.7<|end_message|>"
	const end = "<|end_message|>"
	const stop = "<|content_model_end_sampling|>"
	const model = "<|message_model|>"
	const lookupArgs = `{"id":17,"query":"check <|end_message|> café","tags":[true,null,{"account":9007199254740993}]}`
	const lookupBody = model + `lookup<|content_invoke_tool_json|>{"name":"lookup","args":` + lookupArgs + `}` + end
	const saveBody = model + `save<|content_invoke_tool_json|>{"name":"save","args":{}}` + end
	const registry = `<|message_system|>tool_declare<|content_xml|>[{"description":"","name":"lookup","parameters":{},"type":"function"},{"description":"","name":"save","parameters":{},"type":"function"}]` + end
	tools := []api.Tool{
		{Type: "function", Function: api.ToolFunction{Name: "lookup"}},
		{Type: "function", Function: api.ToolFunction{Name: "save"}},
	}
	refTools := json.RawMessage(`[{"type":"function","function":{"name":"lookup"}},{"type":"function","function":{"name":"save"}}]`)
	think := &api.ThinkValue{Value: "medium"}
	lookup := api.ToolCallFunctionArguments{
		"id": 17, "query": "check <|end_message|> café", "tags": json.RawMessage(`[true,null,{"account":9007199254740993}]`),
	}
	turns := []struct {
		message    api.Message
		raw        string
		results    []api.Message
		rawResults string
	}{
		{
			message: api.Message{Role: "assistant", Content: "I’ll check and save that.", Thinking: "Use both tools.", ToolCalls: []api.ToolCall{
				{ID: "call_lookup", Function: api.ToolCallFunction{Name: "lookup", Arguments: lookup}},
				{ID: "call_save", Function: api.ToolCallFunction{Name: "save", Index: 1}},
			}},
			raw: model + "<|content_thinking|>Use both tools." + end + model + "<|content_text|>I’ll check and save that." + end + lookupBody + saveBody + stop,
			results: []api.Message{
				{Role: "tool", ToolCallID: "call_lookup", Content: "Found 17."},
				{Role: "tool", ToolCallID: "call_save", ToolName: "save", Content: "Saved."},
			},
			rawResults: "<|message_tool|>lookup<|content_text|>Found 17." + end + "<|message_tool|>save<|content_text|>Saved." + end,
		},
		{
			message: api.Message{Role: "assistant", Thinking: "Verify the save.", ToolCalls: []api.ToolCall{
				{ID: "call_verify", Function: api.ToolCallFunction{Name: "lookup", Arguments: lookup}},
			}},
			raw:        model + "<|content_thinking|>Verify the save." + end + lookupBody + stop,
			results:    []api.Message{{Role: "tool", ToolCallID: "call_verify", Content: "Verified."}},
			rawResults: "<|message_tool|>lookup<|content_text|>Verified." + end,
		},
		{
			message: api.Message{Role: "assistant", Thinking: "Both results agree.", Content: "The saved result is 17."},
			raw:     model + "<|content_thinking|>Both results agree." + end + model + "<|content_text|>The saved result is 17." + end + stop,
		},
	}
	// A call without arguments parses to an empty map; the expected call leaves them nil.
	jsonArgs := func(a api.ToolCallFunctionArguments) string {
		if a == nil {
			a = api.ToolCallFunctionArguments{}
		}
		b, err := json.Marshal(a)
		if err != nil {
			t.Fatal(err)
		}
		return string(b)
	}

	const question = "Look up the result and save it."
	initial := api.Message{Role: "user", Content: question}
	var reference []inkling2JinjaResult
	if os.Getenv("VERIFY_JINJA2") != "" {
		expectedHistory := []api.Message{initial}
		var inputs []inkling2JinjaInput
		for _, turn := range turns {
			assistant := inkling2ParityCase{messages: []api.Message{turn.message}, think: think}
			inputs = append(inputs, assistant.referenceInput(t))
			expectedHistory = append(expectedHistory, turn.message)
			expectedHistory = append(expectedHistory, turn.results...)
			next := inkling2ParityCase{messages: expectedHistory, rawTools: refTools, think: think}
			inputs = append(inputs, next.referenceInput(t))
		}
		reference = inkling2RenderJinjaBatch(t, inputs)
	}
	history := []api.Message{initial}
	wantHistory := registry + effort + "<|message_user|><|content_text|>" + question + end
	parser := parsers.ParserForName("inkling2").(*parsers.Inkling2Parser)
	for i, turn := range turns {
		raw := turn.raw
		if reference != nil {
			ref := reference[2*i]
			if ref.Error != "" || ref.Prompt != effort+raw {
				t.Fatalf("turn %d: Jinja assistant turn = %q, error = %q\nwant %q", i+1, ref.Prompt, ref.Error, effort+raw)
			}
			raw = ref.Prompt[len(effort):]
		}
		var message api.Message
		for split := range len(raw) + 1 {
			parser.SetThinkValue(think)
			parser.Init(tools, nil)
			message = api.Message{Role: "assistant"}
			for j, chunk := range []string{raw[:split], raw[split:]} {
				content, thinking, calls, err := parser.Add(chunk, j == 1)
				if err != nil {
					t.Fatalf("turn %d split %d: parse: %v", i+1, split, err)
				}
				message.Content += content
				message.Thinking += thinking
				message.ToolCalls = append(message.ToolCalls, calls...)
			}
			if message.Content != turn.message.Content || message.Thinking != turn.message.Thinking || len(message.ToolCalls) != len(turn.message.ToolCalls) {
				t.Fatalf("turn %d split %d: content = %q, thinking = %q, tool calls = %v", i+1, split, message.Content, message.Thinking, message.ToolCalls)
			}
			for j, call := range message.ToolCalls {
				want := turn.message.ToolCalls[j]
				if call.Function.Index != want.Function.Index || call.Function.Name != want.Function.Name ||
					jsonArgs(call.Function.Arguments) != jsonArgs(want.Function.Arguments) {
					t.Fatalf("turn %d split %d: tool call %d (%q, index %d, args %s), want (%q, index %d, args %s)",
						i+1, split, j, call.Function.Name, call.Function.Index, jsonArgs(call.Function.Arguments),
						want.Function.Name, want.Function.Index, jsonArgs(want.Function.Arguments))
				}
				// The server supplies the call IDs before clients append their results.
				message.ToolCalls[j].ID = want.ID
			}
		}
		history = append(history, message)
		history = append(history, turn.results...)
		wantHistory += turn.raw + turn.rawResults
		got, err := RenderWithRenderer("inkling2", history, tools, think)
		if err != nil || got != wantHistory {
			t.Fatalf("turn %d: Go history = %q, error = %v\nwant %q", i+1, got, err, wantHistory)
		}
		if reference != nil {
			if ref := reference[2*i+1]; ref.Error != "" || ref.Prompt != wantHistory {
				t.Fatalf("turn %d: Jinja history = %q, error = %q\nwant %q", i+1, ref.Prompt, ref.Error, wantHistory)
			}
		}
	}
}

func inkling2RenderJinjaBatch(t *testing.T, inputs []inkling2JinjaInput) []inkling2JinjaResult {
	t.Helper()
	if os.Getenv("VERIFY_JINJA2") == "" {
		t.Skip("set VERIFY_JINJA2=1 to run publisher Jinja comparison")
	}
	verifyInkling2TemplateFixture(t)
	python := os.Getenv("INKLING2_JINJA_PYTHON")
	if python == "" {
		python = "python3"
	}
	input, err := json.Marshal(inputs)
	if err != nil {
		t.Fatal(err)
	}
	const script = `
import json
import sys
from pathlib import Path

from jinja2 import TemplateError
from transformers.utils.chat_template_utils import _compile_jinja_template

template = _compile_jinja_template(Path(sys.argv[1]).read_text(encoding="utf-8"))
results = []
for kwargs in json.load(sys.stdin):
    try:
        results.append({"prompt": template.render(**kwargs)})
    except TemplateError as error:
        results.append({"error": str(error)})
print(json.dumps(results, ensure_ascii=True))
`
	cmd := exec.CommandContext(t.Context(), python, "-c", script, inkling2Template)
	cmd.Stdin = bytes.NewReader(input)
	output, err := cmd.Output()
	if err != nil {
		if exit, ok := err.(*exec.ExitError); ok {
			t.Fatalf("Jinja: %v\n%s", err, exit.Stderr)
		}
		t.Fatal(err)
	}
	var results []inkling2JinjaResult
	if err := json.Unmarshal(output, &results); err != nil {
		t.Fatal(err)
	}
	if len(results) != len(inputs) {
		t.Fatalf("received %d Jinja results for %d cases", len(results), len(inputs))
	}
	return results
}

// The publisher template opens no generation turn: add_generation_prompt leaves the prompt as it
// is, so the renderer ends at the last message too.
func TestInkling2JinjaHasNoGenerationOpener(t *testing.T) {
	messages := []json.RawMessage{
		json.RawMessage(`[]`),
		json.RawMessage(`[{"role":"system","content":"guide"}]`),
		json.RawMessage(`[{"role":"user","content":"question"}]`),
		json.RawMessage(`[{"role":"assistant","content":"partial answer"}]`),
		json.RawMessage(`[{"role":"assistant","reasoning_content":"consider","tool_calls":[{"function":{"name":"lookup"}}]}]`),
		json.RawMessage(`[{"role":"tool","name":"lookup","content":"result"}]`),
	}
	inputs := make([]inkling2JinjaInput, 0, len(messages)*2)
	for _, history := range messages {
		inputs = append(inputs, inkling2JinjaInput{Messages: history, AddGenerationPrompt: true}, inkling2JinjaInput{Messages: history})
	}
	results := inkling2RenderJinjaBatch(t, inputs)
	for i := 0; i < len(results); i += 2 {
		if results[i].Error != "" || results[i+1].Error != "" || results[i].Prompt != results[i+1].Prompt {
			t.Errorf("history %s: generation true %+q, false %+q", messages[i/2], results[i], results[i+1])
		}
	}
}

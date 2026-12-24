package renderers

import (
	"encoding/json"
	"os"
	"regexp"
	"slices"
	"strconv"
	"strings"
	"testing"

	"github.com/ollama/ollama/api"
	"github.com/ollama/ollama/model/parsers"
)

func TestGlimmerRenderImages(t *testing.T) {
	tests := []struct {
		name        string
		renderer    string
		renderTags  bool
		messages    []api.Message
		wantContent string
	}{
		{
			name:     "v1 reference patch token",
			renderer: "glimmer",
			messages: []api.Message{{
				Role:    "user",
				Content: "Describe.",
				Images:  []api.ImageData{{1}},
			}},
			wantContent: "<|start|>user<|message|><|patch|>Describe.<|eot|>",
		},
		{
			name:       "v1.5 runner tags across turns",
			renderer:   "glimmer-1.5",
			renderTags: true,
			messages: []api.Message{
				{Role: "user", Content: "First.", Images: []api.ImageData{{1}}},
				{Role: "assistant", Content: "Done."},
				{Role: "user", Content: "Compare.", Images: []api.ImageData{{2}, {3}}},
			},
			wantContent: "<|start|>user<|message|>[img-0]First.<|eot|>" +
				"<|start|>assistant to=user<|message|>Done.<|eot|>" +
				"<|start|>user<|message|>[img-1][img-2]Compare.<|eot|>",
		},
		{
			name:       "server prompt pre-injected img tag",
			renderer:   "glimmer-1.5",
			renderTags: true,
			messages: []api.Message{
				{Role: "user", Content: "[img-0]Describe.", Images: []api.ImageData{{1}}},
			},
			wantContent: "<|start|>user<|message|>[img-0]Describe.<|eot|>",
		},
	}

	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			r := GlimmerRenderer{v15: tt.renderer == "glimmer-1.5", useImgTags: tt.renderTags}
			got, err := r.Render(tt.messages, nil, nil)
			if err != nil {
				t.Fatal(err)
			}
			if !strings.Contains(got, tt.wantContent) {
				t.Fatalf("rendered prompt missing image content:\ngot:  %q\nwant: %q", got, tt.wantContent)
			}
		})
	}
}

func TestGlimmerRenderATEMValues(t *testing.T) {
	arguments := api.ToolCallFunctionArguments{
		"text":     "keep  spaces",
		"count":    3,
		"enabled":  true,
		"fallback": nil,
		"items":    []any{"one", "two"},
		"config":   map[string]any{"mode": "fast"},
	}

	got, err := (&GlimmerRenderer{}).Render([]api.Message{
		{Role: "user", Content: "Run it."},
		{Role: "assistant", ToolCalls: []api.ToolCall{{
			Function: api.ToolCallFunction{Name: "tools.run", Arguments: arguments},
		}}},
	}, nil, nil)
	if err != nil {
		t.Fatal(err)
	}

	want := `<atem:function_calls>
<atem:invoke name="tools.run">
<atem:parameter name="config">{"mode": "fast"}</atem:parameter>
<atem:parameter name="count">3</atem:parameter>
<atem:parameter name="enabled">true</atem:parameter>
<atem:parameter name="fallback">null</atem:parameter>
<atem:parameter name="items">["one", "two"]</atem:parameter>
<atem:parameter name="text">keep  spaces</atem:parameter>
</atem:invoke>
</atem:function_calls>`
	if !strings.Contains(got, want) {
		t.Fatalf("rendered prompt missing ATEM call:\ngot:  %q\nwant: %q", got, want)
	}
}

func TestGlimmerReasoningStrength(t *testing.T) {
	for renderer, levels := range map[string]map[any]string{
		"glimmer":     {nil: "high", true: "high", false: "none", "none": "none", "minimal": "low", "medium": "medium", "xhigh": "max", "ultra": "max"},
		"glimmer-1.5": {nil: "512", true: "512", false: "8", "low": "8", "medium": "32", "high": "256", "xhigh": "512"},
	} {
		for level, want := range levels {
			var think *api.ThinkValue
			if level != nil {
				think = &api.ThinkValue{Value: level}
			}
			got, err := RenderWithRenderer(renderer, []api.Message{{Role: "user", Content: "Hello"}}, nil, think)
			if err != nil || !strings.Contains(got, "\n\nReasoning strength: "+want+".\n") {
				t.Errorf("%s: think %v: want %s in %q, error %v", renderer, level, want, got, err)
			}
		}
	}
}

func TestGlimmer15SystemAndCommentary(t *testing.T) {
	tools := []api.Tool{{
		Type: "function",
		Function: api.ToolFunction{
			Name:        "get_weather",
			Description: "Look up weather",
			Parameters: api.ToolFunctionParameters{
				Type:       "object",
				Properties: map[string]api.ToolProperty{"city": {Type: api.PropertyType{"string"}}},
				Required:   []string{"city"},
			},
		},
	}}
	r := &GlimmerRenderer{v15: true, currentDate: "2026-07-29"}
	got, err := r.Render([]api.Message{
		{Role: "developer", Content: "Be brief."},
		{Role: "user", Content: "Weather in Paris?"},
		{
			Role:     "assistant",
			Thinking: "Need weather tool.",
			Content:  "Checking Paris.",
			ToolCalls: []api.ToolCall{{
				ID:       "c1",
				Function: api.ToolCallFunction{Name: "get_weather", Arguments: api.ToolCallFunctionArguments{"city": "Paris"}},
			}},
		},
		{Role: "tool", ToolCallID: "c1", Content: `{"temp":20}`},
	}, tools, &api.ThinkValue{Value: "high"})
	if err != nil {
		t.Fatal(err)
	}
	for _, want := range []string{
		"Knowledge cutoff: 2026-02-28.",
		"Current date: 2026-07-29.",
		"Be brief.",
		`"additionalProperties": false`,
		"Reasoning strength: 256.",
		`# Valid recipients: "self", "commentary", "[func_name] (e.g., get_weather)", "user".`,
		`<|start|>assistant to=commentary<|message|>Checking Paris.<|eom|>`,
		`<|start|>tool get_weather<|message|><tool_output name="get_weather">` + "\n" + `{"temp":20}` + "\n</tool_output><|eot|>",
	} {
		if !strings.Contains(got, want) {
			t.Errorf("missing %q in:\n%s", want, got)
		}
	}
}

func TestGlimmerToolResults(t *testing.T) {
	call := func(id, name string) api.ToolCall {
		return api.ToolCall{ID: id, Function: api.ToolCallFunction{Name: name}}
	}
	got, err := RenderWithRenderer("glimmer-1.5", []api.Message{
		{Role: "assistant", ToolCalls: []api.ToolCall{call("1", "read"), call("2", "user"), call("3", "read")}},
		{Role: "tool", ToolCallID: "3", Content: "third"},
		{Role: "tool", ToolCallID: "2", Content: "second"},
		{Role: "tool", ToolCallID: "1", Content: "first", Images: []api.ImageData{{1}}},
		{Role: "tool", ToolCallID: "1", Content: " part"},
		{Role: "tool", ToolCallID: "4", Content: "unknown"},
	}, nil, nil)
	if err != nil {
		t.Fatal(err)
	}
	want := `to=user.user<|message|><atem:function_calls>
<atem:invoke name="user.user">
</atem:invoke>
</atem:function_calls><|eom|><|start|>assistant to=read<|message|><atem:function_calls>
<atem:invoke name="read">
</atem:invoke>
</atem:function_calls><|eot|><|start|>tool read<|message|><tool_output name="read">
<|patch|>first part
</tool_output><|eot|><|start|>tool user.user<|message|><tool_output name="user.user">
second
</tool_output><|eot|><|start|>tool read<|message|><tool_output name="read">
third
</tool_output><|eot|><|start|>tool 4<|message|><tool_output name="4">
unknown
</tool_output><|eot|><|start|>assistant`
	if !strings.HasSuffix(got, want) {
		t.Errorf("got  %q\nwant %q", got, want)
	}

	got, err = RenderWithRenderer("glimmer-1.5", []api.Message{
		{Role: "assistant", ToolCalls: []api.ToolCall{call("1", "read"), call("2", "read"), call("3", "read")}},
		{Role: "tool", ToolCallID: "3", Content: "third"},
		{Role: "tool", ToolCallID: "1", Content: "first"},
		{Role: "tool", ToolCallID: "2", Content: "second"},
		{Role: "tool", ToolCallID: "1", Content: "more"},
	}, nil, nil)
	if err != nil {
		t.Fatal(err)
	}
	var order []string
	for _, m := range regexp.MustCompile(`(\w+)\n</tool_output>`).FindAllStringSubmatch(got, -1) {
		order = append(order, m[1])
	}
	if want := []string{"second", "first", "third", "more"}; !slices.Equal(order, want) {
		t.Errorf("got %v, want %v", order, want)
	}
}

func TestGlimmerReservedNames(t *testing.T) {
	for _, renderer := range []string{"glimmer", "glimmer-1.5"} {
		for _, name := range []string{"self", "user", "commentary"} {
			for _, names := range [][]string{{name}, {name, name + "." + name}, {name + "." + name + "." + name, name + "." + name, name}} {
				var tools []api.Tool
				var calls []api.ToolCall
				messages := []api.Message{{Role: "user", Content: "Go"}, {Role: "assistant"}}
				for i, name := range names {
					tools = append(tools, api.Tool{Function: api.ToolFunction{Name: name}})
					calls = append(calls, api.ToolCall{ID: strconv.Itoa(i), Function: api.ToolCallFunction{Name: name}})
					messages = append(messages, api.Message{Role: "tool", ToolCallID: strconv.Itoa(i), Content: "ok"})
				}
				messages[1].ToolCalls = calls
				prompt, err := RenderWithRenderer(renderer, messages, tools, nil)
				if err != nil {
					t.Fatal(err)
				}
				system, turn, _ := strings.Cut(prompt, "Go<|eot|><|start|>assistant")
				turn, results, _ := strings.Cut(turn, "<|start|>tool ")

				p := parsers.ParserForName("glimmer")
				p.Init(tools, nil)
				_, _, got, err := p.Add(turn, true)
				if err != nil || len(got) != len(names) {
					t.Fatalf("%s: got calls %v, error %v", renderer, got, err)
				}
				for i, m := range regexp.MustCompile(`to=(\S+)<\|message\|>`).FindAllStringSubmatch(turn, -1) {
					if got[i].Function.Name != names[i] {
						t.Errorf("%s: call to %s is to %s", renderer, names[i], got[i].Function.Name)
					}
					if strings.Count(system, `"name": "`+m[1]+`", "description": "", "parameters"`) != 1 || !strings.Contains("<|start|>tool "+results, "<|start|>tool "+m[1]+`<|message|><tool_output name="`+m[1]+`">`) {
						t.Errorf("%s: %s is %s only in its call: %q", renderer, names[i], m[1], prompt)
					}
				}
			}
		}
	}
}

func TestGlimmerImageTags(t *testing.T) {
	r := GlimmerRenderer{useImgTags: true, v15: true}
	messages := []api.Message{
		{Role: "user", Content: "explain [img-file]", Images: []api.ImageData{{1}}},
		{Role: "assistant", Content: "checking [img-0] [img-1]"},
		{Role: "user", Content: "and [img] or [img-0]", Images: []api.ImageData{{2}, {3}}},
	}
	got, err := r.Render(messages, nil, nil)
	if err != nil {
		t.Fatal(err)
	}
	for _, want := range []string{"<|message|>[img-0]explain [img-file]<|eot|>", "<|message|>checking [ img-0] [ img-1]<|eot|>", "<|message|>[img-2]and [img-1] or [ img-0]<|eot|>"} {
		if !strings.Contains(got, want) {
			t.Errorf("want %q in %q", want, got)
		}
	}
	got, offsets, err := RenderGlimmer15WithImages(messages, nil, nil)
	if err != nil {
		t.Fatal(err)
	}
	for id, want := range []string{"[img-0]explain", "[img-1] or [img-0]", "[img-2]and"} {
		if !slices.Equal(offsets[id], []int{strings.Index(got, want)}) {
			t.Errorf("image %d: offsets %v, want %q in %q", id, offsets[id], want, got)
		}
	}
}

func TestGlimmerRoundTrip(t *testing.T) {
	for _, name := range []string{"glimmer.go", "glimmer_call.go", "glimmer_test.go"} {
		data, err := os.ReadFile("../parsers/" + name)
		if err != nil {
			t.Fatal(err)
		}
		source := string(data)
		args := api.ToolCallFunctionArguments{
			"path":    name + "<|eom",
			"options": map[string]any{"head": source[:2000], "mode": 420},
			"content": source,
		}
		want := api.Message{Role: "assistant", Thinking: "Writing <|eom|>.\n", Content: "Writing `<|eot|>`.", ToolCalls: []api.ToolCall{
			{Function: api.ToolCallFunction{Name: "write", Arguments: args}},
			{Function: api.ToolCallFunction{Name: "write", Index: 1, Arguments: args}},
		}}
		var tools []api.Tool
		if err := json.Unmarshal([]byte(`[{"function":{"name":"write","parameters":{"type":"object","properties":{"path":{"type":"string"},"options":{"type":"object"},"content":{"type":"string"}}}}}]`), &tools); err != nil {
			t.Fatal(err)
		}
		prompt, err := RenderWithRenderer("glimmer-1.5", []api.Message{{Role: "user", Content: "Go"}, want}, tools, nil)
		if err != nil {
			t.Fatal(err)
		}
		_, turn, _ := strings.Cut(prompt, "Go<|eot|><|start|>assistant")
		p := parsers.ParserForName("glimmer")
		p.Init(tools, nil)
		var got api.Message
		got.Content, got.Thinking, got.ToolCalls, err = p.Add(strings.TrimSuffix(turn, "<|start|>assistant"), true)
		if err != nil {
			t.Fatal(err)
		}
		got.Role = "assistant"
		a, _ := json.Marshal(got)
		b, _ := json.Marshal(want)
		for i := range min(len(a), len(b)) {
			if a[i] != b[i] {
				t.Fatalf("%s: got %q, want %q", name, a[i:min(len(a), i+80)], b[i:min(len(b), i+80)])
			}
		}
		if len(a) != len(b) {
			t.Fatalf("%s: got %d bytes, want %d", name, len(a), len(b))
		}
	}
}

func TestGlimmerRendererRegistered(t *testing.T) {
	for _, name := range []string{"glimmer", "glimmer-1.5"} {
		if rendererForName(name) == nil {
			t.Fatalf("%s renderer is not registered", name)
		}
	}
	if got := (&GlimmerRenderer{}).LeadingBOS(); got != glimmerBOS {
		t.Fatalf("LeadingBOS() = %q, want %q", got, glimmerBOS)
	}
}

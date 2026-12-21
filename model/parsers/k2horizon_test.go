package parsers

import (
	"strings"
	"testing"

	"github.com/ollama/ollama/api"
)

func TestK2HorizonParserThinkingAndContent(t *testing.T) {
	p := ParserForName("k2-horizon")
	if p == nil {
		t.Fatal("k2-horizon parser is not registered")
	}
	p.Init(nil, nil)

	stream := "Let me think.\n</ifm|think>\nParis is the capital of France."
	var gotThink, gotContent strings.Builder
	for i := 0; i < len(stream); i += 5 {
		end := min(i+5, len(stream))
		c, th, calls, err := p.Add(stream[i:end], end == len(stream))
		if err != nil {
			t.Fatal(err)
		}
		if len(calls) != 0 {
			t.Fatalf("unexpected tool calls: %+v", calls)
		}
		gotContent.WriteString(c)
		gotThink.WriteString(th)
	}
	if gotThink.String() != "Let me think." {
		t.Fatalf("thinking = %q, want %q", gotThink.String(), "Let me think.")
	}
	if gotContent.String() != "Paris is the capital of France." {
		t.Fatalf("content = %q, want %q", gotContent.String(), "Paris is the capital of France.")
	}

	// Effort "low" may close with either </ifm|think_faster> or </ifm|think>.
	pLow := &K2HorizonParser{}
	pLow.SetThinkValue(&api.ThinkValue{Value: "low"})
	pLow.Init(nil, nil)
	c, th, _, err := pLow.Add("Need answer 391.</ifm|think>391", true)
	if err != nil || th != "Need answer 391." || c != "391" {
		t.Fatalf("low effort: c=%q th=%q err=%v", c, th, err)
	}
}

func TestK2HorizonParserToolCalls(t *testing.T) {
	tools := []api.Tool{{
		Type: "function",
		Function: api.ToolFunction{
			Name: "get_weather",
			Parameters: api.ToolFunctionParameters{
				Type: "object",
				Properties: map[string]api.ToolProperty{
					"city": {Type: api.PropertyType{"string"}},
					"days": {Type: api.PropertyType{"integer"}},
				},
			},
		},
	}}

	p := &K2HorizonParser{}
	p.SetThinkValue(&api.ThinkValue{Value: false})
	p.Init(tools, nil)

	in := "Checking now.\n<ifm|tool_calls>\n<ifm|tool_call>get_weather\n<ifm|arg_key>city</ifm|arg_key>\n<ifm|arg_value>Tokyo</ifm|arg_value>\n<ifm|arg_key>days</ifm|arg_key>\n<ifm|arg_value>3</ifm|arg_value>\n</ifm|tool_call>\n<ifm|tool_call>get_weather\n<ifm|arg_key>city</ifm|arg_key>\n<ifm|arg_value>Paris</ifm|arg_value>\n</ifm|tool_call>\n</ifm|tool_calls>"
	c, th, calls, err := p.Add(in, true)
	if err != nil {
		t.Fatal(err)
	}
	if th != "" {
		t.Fatalf("unexpected thinking: %q", th)
	}
	if c != "Checking now." {
		t.Fatalf("content = %q, want %q", c, "Checking now.")
	}
	if len(calls) != 2 || calls[0].Function.Name != "get_weather" || calls[1].Function.Name != "get_weather" {
		t.Fatalf("calls = %+v", calls)
	}
	if calls[0].Function.Index != 0 || calls[1].Function.Index != 1 {
		t.Fatalf("indices = %d, %d; want 0, 1", calls[0].Function.Index, calls[1].Function.Index)
	}
	city := calls[0].Function.Arguments["city"]
	days := calls[0].Function.Arguments["days"]
	if city != "Tokyo" || days != float64(3) {
		t.Fatalf("args = city:%#v days:%#v", city, days)
	}
	if got := calls[1].Function.Arguments["city"]; got != "Paris" {
		t.Fatalf("second city = %#v, want %q", got, "Paris")
	}
}

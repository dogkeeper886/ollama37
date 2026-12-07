package parsers

import (
	"bytes"
	"encoding/json"
	"fmt"
	"io"
	"math"
	"strings"

	"github.com/ollama/ollama/api"
)

const (
	inklingModel     = "<|message_model|>"
	inklingText      = "<|content_text|>"
	inklingThought   = "<|content_thinking|>"
	inklingTool      = "<|content_invoke_tool_json|>"
	inklingToolText  = "<|content_invoke_tool_text|>"
	inklingToolError = "<|content_tool_error|>"
	inklingEnd       = "<|end_message|>"
	inklingEndSample = "<|content_model_end_sampling|>"
	inklingUnframed  = "unframed"
)

type inkling2ToolArguments struct{ api.ToolCallFunctionArguments }

func (a *inkling2ToolArguments) UnmarshalJSON(data []byte) error {
	// The native argument decoder stores numbers as float64. Keep exact IDs
	// in generated tool calls, including IDs in nested objects and arrays.
	dec := json.NewDecoder(bytes.NewReader(data))
	dec.UseNumber()
	var fields map[string]any
	if err := dec.Decode(&fields); err != nil {
		return err
	}
	a.ToolCallFunctionArguments = make(api.ToolCallFunctionArguments, len(fields))
	for key, value := range fields {
		a.ToolCallFunctionArguments[key] = inkling2ToolValue(value)
	}
	return nil
}

func inkling2ToolValue(value any) any {
	switch v := value.(type) {
	case json.Number:
		f, _ := v.Float64() // the decoder already validated the number
		if math.Abs(f) >= 1<<53 && !strings.ContainsAny(v.String(), ".eE") {
			return v
		}
		return f
	case []any:
		for i, item := range v {
			v[i] = inkling2ToolValue(item)
		}
	case map[string]any:
		for key, item := range v {
			v[key] = inkling2ToolValue(item)
		}
	}
	return value
}

// Inkling2Parser parses Inkling 2's message frames: thinking, text and tool calls. It is
// upstream Ollama's inkling2 parser without its structured-output framing, which this fork
// lacks. The server passes the think value through SetThinkValue before Init.
type Inkling2Parser struct {
	think *api.ThinkValue

	buffer           string
	mode             string
	name             string
	callIndex        int
	suppressThinking bool
}

func (p *Inkling2Parser) SetThinkValue(think *api.ThinkValue) { p.think = think }

func (p *Inkling2Parser) Init(tools []api.Tool, _ *api.Message) []api.Tool {
	think := p.think
	*p = Inkling2Parser{think: think}
	p.suppressThinking = think != nil && (think.Value == false || think.Value == "none")
	return tools
}

func (*Inkling2Parser) HasToolSupport() bool     { return true }
func (*Inkling2Parser) HasThinkingSupport() bool { return true }

func (*Inkling2Parser) preservedTokens() []string {
	return []string{inklingModel, inklingText, inklingThought, inklingTool, inklingToolText, inklingToolError, inklingEnd, inklingEndSample}
}

func (p *Inkling2Parser) Add(s string, done bool) (string, string, []api.ToolCall, error) {
	p.buffer += s
	var content, thinking strings.Builder
	var calls []api.ToolCall
	for len(p.buffer) > 0 {
		tokens := p.preservedTokens()
		atBoundary := p.mode == "" || p.mode == inklingEnd || p.mode == inklingEndSample
		searchFrom := 0
		if p.mode == inklingTool {
			// The template allows literal control tokens in JSON strings.
			// Only search for a terminator after the tool call object.
			tokens = []string{inklingEnd, inklingEndSample}
			searchFrom = findJSONEnd(p.buffer) + 1
			if searchFrom == 0 {
				if !done {
					break
				}
				// A token limit can end the stream inside a valid tool call.
				var raw json.RawMessage
				err := json.NewDecoder(strings.NewReader(p.buffer)).Decode(&raw)
				if err == io.EOF || (err == io.ErrUnexpectedEOF && strings.HasPrefix(strings.TrimSpace(p.buffer), "{")) {
					p.buffer = ""
					break
				}
			}
		}
		marker, index := "", len(p.buffer)
		var keep int
		for _, token := range tokens {
			// A raw tool-text or error opener may follow a named header or
			// start a frame by itself. Its spelling inside a body is text.
			if (token == inklingToolText || token == inklingToolError) && p.mode != inklingModel {
				if !atBoundary || !(strings.HasPrefix(p.buffer, token) || strings.HasPrefix(token, p.buffer)) {
					continue
				}
			}
			if i := strings.Index(p.buffer[searchFrom:], token); i >= 0 && searchFrom+i < index {
				marker, index = token, searchFrom+i
			}
			keep = max(keep, overlap(p.buffer, token))
		}
		if marker == "" && !done {
			if p.mode == inklingTool || p.mode == inklingModel {
				break
			}
			index -= keep
		}
		body := p.buffer[:index]
		p.buffer = p.buffer[index+len(marker):]
		switch p.mode {
		case inklingModel:
			p.name = body
		case inklingThought:
			if !p.suppressThinking {
				thinking.WriteString(body)
			}
		case inklingToolError:
			// The model's tool-error frame is suppressed in Ollama responses.
		case inklingTool:
			var invocation struct {
				Name *string               `json:"name"`
				Args inkling2ToolArguments `json:"args"`
			}
			if err := json.Unmarshal([]byte(body), &invocation); err != nil {
				return content.String(), thinking.String(), calls, fmt.Errorf("invalid Inkling2 tool call: %w", err)
			}
			if invocation.Name == nil {
				return content.String(), thinking.String(), calls, fmt.Errorf("missing Inkling2 tool name for header %q", p.name)
			}
			if p.name != "" && p.name != *invocation.Name {
				return content.String(), thinking.String(), calls, fmt.Errorf("invalid Inkling2 tool name %q for header %q", *invocation.Name, p.name)
			}
			calls = append(calls, api.ToolCall{Function: api.ToolCallFunction{
				Index:     p.callIndex,
				Name:      *invocation.Name,
				Arguments: invocation.Args.ToolCallFunctionArguments,
			}})
			p.callIndex++
		default:
			content.WriteString(body)
		}
		if marker == "" {
			if atBoundary && body != "" {
				p.mode = inklingUnframed
			}
			break
		}
		if marker != inklingTool {
			p.name = ""
		}
		p.mode = marker
	}
	return content.String(), thinking.String(), calls, nil
}

// findJSONEnd returns the index of the brace or bracket that closes the JSON value s starts,
// or -1. From upstream Ollama's ministral parser.
func findJSONEnd(s string) int {
	depth := 0
	inString := false
	escaped := false

	for i, r := range s {
		if inString {
			switch {
			case escaped:
				// If the previous character was a backslash, skip this character
				escaped = false
			case r == '\\':
				// Mark the next character as escaped
				escaped = true
			case r == '"':
				// End of string literal
				inString = false
			}
			continue
		}

		switch r {
		case '"':
			// Start of string literal
			inString = true
		case '{', '[':
			// Increase nesting level for objects and arrays
			depth++
		case '}', ']':
			// Decrease nesting level
			depth--
			if depth == 0 {
				// Reached the end of the root JSON structure
				return i
			}
		}
	}

	return -1
}

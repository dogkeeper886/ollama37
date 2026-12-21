package parsers

import (
	"encoding/json"
	"strings"

	"github.com/ollama/ollama/api"
)

const (
	k2ToolCallsOpen  = "<ifm|tool_calls>"
	k2ToolCallsClose = "</ifm|tool_calls>"
	k2ToolCallOpen   = "<ifm|tool_call>"
	k2ToolCallClose  = "</ifm|tool_call>"
	k2ArgKeyOpen     = "<ifm|arg_key>"
	k2ArgKeyClose    = "</ifm|arg_key>"
	k2ArgValOpen     = "<ifm|arg_value>"
	k2ArgValClose    = "</ifm|arg_value>"
)

type k2ParserState int

const (
	k2StateThinking k2ParserState = iota
	k2StateContent
	k2StateToolCalls
)

var k2ThinkCloseTags = []string{
	"</ifm|think>",
	"</ifm|think_fast>",
	"</ifm|think_faster>",
}

type K2HorizonParser struct {
	state      k2ParserState
	think      *api.ThinkValue
	tools      []api.Tool
	buf        strings.Builder
	trimLeadNL bool
	callIndex  int
}

func (p *K2HorizonParser) SetThinkValue(think *api.ThinkValue) {
	p.think = think
}

func (p *K2HorizonParser) HasToolSupport() bool     { return true }
func (p *K2HorizonParser) HasThinkingSupport() bool { return true }

func (p *K2HorizonParser) Init(tools []api.Tool, lastMessage *api.Message) []api.Tool {
	p.tools = tools
	p.buf.Reset()
	p.trimLeadNL = false
	p.callIndex = 0

	p.state = k2StateThinking
	if p.think != nil && !p.think.IsString() && !p.think.Bool() {
		p.state = k2StateContent
	}
	return tools
}

func (p *K2HorizonParser) Add(s string, done bool) (content string, thinking string, calls []api.ToolCall, err error) {
	p.buf.WriteString(s)

	var contentOut, thinkingOut strings.Builder
	var callsOut []api.ToolCall

	for {
		cur := p.buf.String()
		if cur == "" {
			break
		}

		switch p.state {
		case k2StateThinking:
			if idx, tagLen := k2FirstTag(cur, k2ThinkCloseTags); idx >= 0 {
				thinkingOut.WriteString(strings.TrimRight(cur[:idx], "\n"))
				rest := cur[idx+tagLen:]
				p.buf.Reset()
				p.buf.WriteString(rest)
				p.state = k2StateContent
				p.trimLeadNL = true
				continue
			}
			if done {
				thinkingOut.WriteString(cur)
				p.buf.Reset()
				break
			}
			keep := k2MaxSuffixPrefixOverlap(cur, k2ThinkCloseTags)
			safe := len(cur) - keep
			for safe > 0 && cur[safe-1] == '\n' {
				safe--
			}
			if safe > 0 {
				thinkingOut.WriteString(cur[:safe])
				rem := cur[safe:]
				p.buf.Reset()
				p.buf.WriteString(rem)
			}
			return contentOut.String(), thinkingOut.String(), callsOut, nil

		case k2StateContent:
			if p.trimLeadNL {
				trimmed := strings.TrimLeft(cur, "\n")
				if trimmed == "" {
					p.buf.Reset()
					if done {
						break
					}
					return contentOut.String(), thinkingOut.String(), callsOut, nil
				}
				p.trimLeadNL = false
				if len(trimmed) != len(cur) {
					cur = trimmed
					p.buf.Reset()
					p.buf.WriteString(cur)
				}
			}

			if idx := strings.Index(cur, k2ToolCallsOpen); idx >= 0 {
				contentOut.WriteString(strings.TrimRight(cur[:idx], "\n"))
				rest := cur[idx+len(k2ToolCallsOpen):]
				p.buf.Reset()
				p.buf.WriteString(rest)
				p.state = k2StateToolCalls
				continue
			}
			if done {
				contentOut.WriteString(cur)
				p.buf.Reset()
				break
			}
			keep := k2SuffixPrefixOverlap(cur, k2ToolCallsOpen)
			safe := len(cur) - keep
			for safe > 0 && cur[safe-1] == '\n' {
				safe--
			}
			if safe > 0 {
				contentOut.WriteString(cur[:safe])
				rem := cur[safe:]
				p.buf.Reset()
				p.buf.WriteString(rem)
			}
			return contentOut.String(), thinkingOut.String(), callsOut, nil

		case k2StateToolCalls:
			if idx := strings.Index(cur, k2ToolCallsClose); idx >= 0 {
				block := cur[:idx]
				callsOut = append(callsOut, p.indexToolCalls(p.parseToolCallsBlock(block))...)
				rest := cur[idx+len(k2ToolCallsClose):]
				p.buf.Reset()
				p.buf.WriteString(rest)
				p.state = k2StateContent
				p.trimLeadNL = true
				continue
			}
			if done {
				callsOut = append(callsOut, p.indexToolCalls(p.parseToolCallsBlock(cur))...)
				p.buf.Reset()
				break
			}
			return contentOut.String(), thinkingOut.String(), callsOut, nil
		}
	}

	return contentOut.String(), thinkingOut.String(), callsOut, nil
}

func (p *K2HorizonParser) indexToolCalls(calls []api.ToolCall) []api.ToolCall {
	for i := range calls {
		calls[i].Function.Index = p.callIndex
		p.callIndex++
	}
	return calls
}

func (p *K2HorizonParser) parseToolCallsBlock(block string) []api.ToolCall {
	var calls []api.ToolCall
	rest := block
	for {
		start := strings.Index(rest, k2ToolCallOpen)
		if start < 0 {
			break
		}
		rest = rest[start+len(k2ToolCallOpen):]
		end := strings.Index(rest, k2ToolCallClose)
		var body string
		if end >= 0 {
			body = rest[:end]
			rest = rest[end+len(k2ToolCallClose):]
		} else {
			body = rest
			rest = ""
		}
		if tc, ok := p.parseSingleToolCall(body); ok {
			calls = append(calls, tc)
		}
	}
	return calls
}

func (p *K2HorizonParser) parseSingleToolCall(body string) (api.ToolCall, bool) {
	trimmed := strings.TrimSpace(body)
	if trimmed == "" {
		return api.ToolCall{}, false
	}

	// JSON format fallback: {"name": ..., "arguments": {...}}
	if strings.HasPrefix(trimmed, "{") {
		var obj struct {
			Name      string         `json:"name"`
			Arguments map[string]any `json:"arguments"`
		}
		if err := json.Unmarshal([]byte(trimmed), &obj); err == nil && obj.Name != "" {
			args := make(api.ToolCallFunctionArguments, len(obj.Arguments))
			for k, v := range obj.Arguments {
				args[k] = v
			}
			return api.ToolCall{
				Function: api.ToolCallFunction{
					Name:      obj.Name,
					Arguments: args,
				},
			}, true
		}
	}

	// XML format:
	// FUNCTION_NAME
	// <ifm|arg_key>k</ifm|arg_key>
	// <ifm|arg_value>v</ifm|arg_value>
	var fnName, argsPart string
	if idx := strings.Index(trimmed, k2ArgKeyOpen); idx >= 0 {
		fnName = strings.TrimSpace(trimmed[:idx])
		argsPart = trimmed[idx:]
	} else {
		fnName = strings.TrimSpace(strings.SplitN(trimmed, "\n", 2)[0])
	}
	if fnName == "" {
		return api.ToolCall{}, false
	}

	args := make(api.ToolCallFunctionArguments)
	for {
		ks := strings.Index(argsPart, k2ArgKeyOpen)
		if ks < 0 {
			break
		}
		argsPart = argsPart[ks+len(k2ArgKeyOpen):]
		ke := strings.Index(argsPart, k2ArgKeyClose)
		if ke < 0 {
			break
		}
		key := strings.TrimSpace(argsPart[:ke])
		argsPart = argsPart[ke+len(k2ArgKeyClose):]

		vs := strings.Index(argsPart, k2ArgValOpen)
		if vs < 0 {
			break
		}
		argsPart = argsPart[vs+len(k2ArgValOpen):]
		ve := strings.Index(argsPart, k2ArgValClose)
		if ve < 0 {
			break
		}
		rawVal := argsPart[:ve]
		argsPart = argsPart[ve+len(k2ArgValClose):]

		args[key] = p.coerceArgValue(fnName, key, rawVal)
	}

	return api.ToolCall{
		Function: api.ToolCallFunction{
			Name:      fnName,
			Arguments: args,
		},
	}, true
}

func (p *K2HorizonParser) coerceArgValue(fnName, argName, raw string) any {
	wantString := false
	for _, t := range p.tools {
		if t.Function.Name == fnName && t.Function.Parameters.Properties != nil {
			if prop, ok := t.Function.Parameters.Properties[argName]; ok {
				if len(prop.Type) == 1 && prop.Type[0] == "string" {
					wantString = true
				}
			}
			break
		}
	}
	if wantString {
		return raw
	}
	var parsed any
	if err := json.Unmarshal([]byte(strings.TrimSpace(raw)), &parsed); err == nil {
		return parsed
	}
	return raw
}

func k2FirstTag(s string, tags []string) (idx, tagLen int) {
	idx = -1
	for _, tag := range tags {
		if i := strings.Index(s, tag); i >= 0 && (idx < 0 || i < idx) {
			idx = i
			tagLen = len(tag)
		}
	}
	return idx, tagLen
}

func k2MaxSuffixPrefixOverlap(s string, tags []string) int {
	best := 0
	for _, tag := range tags {
		if n := k2SuffixPrefixOverlap(s, tag); n > best {
			best = n
		}
	}
	return best
}

func k2SuffixPrefixOverlap(s, tag string) int {
	maxLen := min(len(s), len(tag)-1)
	for n := maxLen; n > 0; n-- {
		if strings.HasSuffix(s, tag[:n]) {
			return n
		}
	}
	return 0
}

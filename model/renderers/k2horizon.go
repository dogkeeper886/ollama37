package renderers

import (
	"encoding/json"
	"fmt"
	"maps"
	"slices"
	"strings"

	"github.com/ollama/ollama/api"
)

const (
	k2HorizonBOS     = "<|ifm|begin_of_text|>"
	k2HorizonImStart = "<|ifm|im_start|>"
	k2HorizonImEnd   = "<|ifm|im_end|>"
)

type K2HorizonRenderer struct{}

func (r *K2HorizonRenderer) LeadingBOS() string {
	return k2HorizonBOS
}

func k2HorizonThinkTag(think *api.ThinkValue) (tag string, enabled bool) {
	if think == nil {
		return "ifm|think", true
	}
	if think.IsString() {
		switch strings.ToLower(think.String()) {
		case "low":
			return "ifm|think_faster", true
		case "medium":
			return "ifm|think_fast", true
		case "high":
			return "ifm|think", true
		}
	}
	if !think.Bool() {
		return "ifm|think", false
	}
	return "ifm|think", true
}

func k2HorizonParamType(prop api.ToolProperty) string {
	if len(prop.Type) == 0 {
		return "any"
	}
	types := make([]string, 0, len(prop.Type))
	for _, t := range prop.Type {
		if t == "array" {
			types = append(types, "array[any]")
		} else {
			types = append(types, t)
		}
	}
	return strings.Join(types, "|")
}

func k2HorizonRenderToolsMarkdown(tools []api.Tool) string {
	var sb strings.Builder
	sb.WriteString("<ifm|tools>")
	for i, tool := range tools {
		fn := tool.Function
		sb.WriteString("\n## ")
		sb.WriteString(fn.Name)
		if fn.Description != "" {
			sb.WriteString("\n")
			sb.WriteString(fn.Description)
		}
		sb.WriteString("\n\n**Parameters**")
		if len(fn.Parameters.Properties) > 0 {
			for _, name := range slices.Sorted(maps.Keys(fn.Parameters.Properties)) {
				prop := fn.Parameters.Properties[name]
				sb.WriteString("\n- `")
				sb.WriteString(name)
				sb.WriteString("` *(")
				sb.WriteString(k2HorizonParamType(prop))
				if slices.Contains(fn.Parameters.Required, name) {
					sb.WriteString(", required")
				}
				sb.WriteString(")*")
				if prop.Description != "" {
					sb.WriteString(" - ")
					sb.WriteString(strings.ReplaceAll(prop.Description, "\n", "\n  "))
				}
				if len(prop.Enum) > 0 {
					sb.WriteString("\n  - Allowed values: ")
					for j, v := range prop.Enum {
						if j > 0 {
							sb.WriteString(", ")
						}
						if b, err := json.Marshal(v); err == nil {
							sb.WriteString("`")
							sb.Write(b)
							sb.WriteString("`")
						}
					}
				}
			}
		} else {
			sb.WriteString("\n- None")
		}
		if i < len(tools)-1 {
			sb.WriteString("\n")
		}
	}
	sb.WriteString("\n</ifm|tools>")
	return sb.String()
}

func k2HorizonRenderToolCalls(calls []api.ToolCall) string {
	var sb strings.Builder
	sb.WriteString("<ifm|tool_calls>")
	for _, tc := range calls {
		sb.WriteString("\n<ifm|tool_call>")
		sb.WriteString(tc.Function.Name)
		sb.WriteString("\n")
		for _, k := range slices.Sorted(maps.Keys(tc.Function.Arguments)) {
			v := tc.Function.Arguments[k]
			sb.WriteString("<ifm|arg_key>")
			sb.WriteString(k)
			sb.WriteString("</ifm|arg_key>\n<ifm|arg_value>")
			if s, ok := v.(string); ok {
				sb.WriteString(s)
			} else if b, err := json.Marshal(v); err == nil {
				sb.Write(b)
			} else {
				sb.WriteString(fmt.Sprint(v))
			}
			sb.WriteString("</ifm|arg_value>\n")
		}
		sb.WriteString("</ifm|tool_call>")
	}
	sb.WriteString("\n</ifm|tool_calls>")
	return sb.String()
}

func (r *K2HorizonRenderer) Render(messages []api.Message, tools []api.Tool, think *api.ThinkValue) (string, error) {
	var sb strings.Builder
	sb.WriteString(k2HorizonBOS)

	var firstSystem string
	if len(messages) > 0 && messages[0].Role == "system" {
		firstSystem = messages[0].Content
	}

	if len(tools) > 0 {
		sb.WriteString(k2HorizonImStart + "system\n# Tools\nYou may call one or more tools to assist with the user query.\n\nAvailable tools are:\n\n")
		sb.WriteString(k2HorizonRenderToolsMarkdown(tools))
		sb.WriteString("\n\nWhen calling tools, you MUST follow the tool-call format below:\n\n")
		sb.WriteString("Wrap all tool calls in a single <ifm|tool_calls></ifm|tool_calls> block. For each call, write the function name at the start of <ifm|tool_call>, followed by paired <ifm|arg_key> and <ifm|arg_value> tags for each argument:\n\n<ifm|tool_calls>\n<ifm|tool_call>$FUNCTION_NAME\n<ifm|arg_key>$PARAMETER_NAME</ifm|arg_key>\n<ifm|arg_value>$PARAMETER_VALUE</ifm|arg_value>\n...\n</ifm|tool_call>\n</ifm|tool_calls>\n\nString and scalar parameters should be written as plain text. Array and object parameters should be written as JSON literals.")
		if firstSystem != "" {
			sb.WriteString("\n\n")
			sb.WriteString(firstSystem)
		}
		sb.WriteString(k2HorizonImEnd)
	} else if len(messages) > 0 && messages[0].Role == "system" {
		sb.WriteString(k2HorizonImStart + "system\n")
		sb.WriteString(firstSystem)
		sb.WriteString(k2HorizonImEnd)
	}

	for i, msg := range messages {
		switch {
		case msg.Role == "user" || (msg.Role == "system" && i > 0):
			sb.WriteString(k2HorizonImStart)
			sb.WriteString(msg.Role)
			sb.WriteString("\n")
			sb.WriteString(msg.Content)
			sb.WriteString(k2HorizonImEnd)
		case msg.Role == "assistant":
			sb.WriteString(k2HorizonImStart + "assistant\n")
			content := strings.TrimLeft(msg.Content, "\n")
			if msg.Thinking != "" {
				sb.WriteString("<ifm|think>\n")
				sb.WriteString(msg.Thinking)
				sb.WriteString("\n</ifm|think>\n")
			} else {
				sb.WriteString("<ifm|think>\n</ifm|think>\n")
			}
			sb.WriteString(content)
			if len(msg.ToolCalls) > 0 {
				if content != "" {
					sb.WriteString("\n")
				}
				sb.WriteString(k2HorizonRenderToolCalls(msg.ToolCalls))
			}
			sb.WriteString(k2HorizonImEnd)
		case msg.Role == "tool":
			sb.WriteString(k2HorizonImStart + "tool\n")
			sb.WriteString(msg.Content)
			sb.WriteString(k2HorizonImEnd)
		}
	}

	// Generation prompt
	tag, enabled := k2HorizonThinkTag(think)
	if !enabled {
		sb.WriteString(k2HorizonImStart + "assistant\n<ifm|think>\n</ifm|think>\n")
	} else {
		sb.WriteString(k2HorizonImStart + "assistant\n<")
		sb.WriteString(tag)
		sb.WriteString(">\n")
	}

	return sb.String(), nil
}

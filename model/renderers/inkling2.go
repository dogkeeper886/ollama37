package renderers

import (
	"bytes"
	"encoding/json"
	"errors"
	"fmt"
	"strings"
	"unicode"

	"github.com/ollama/ollama/api"
)

// Inkling2Renderer renders Thinking Machines' Inkling 2 chat template. It is upstream Ollama's
// inkling2 renderer without image input: this fork runs Inkling 2's text model only.
type Inkling2Renderer struct{}

func inkling2Effort(think *api.ThinkValue) (string, error) {
	if think == nil || think.Value == nil {
		return "0.9", nil
	}
	value := think.Value
	if name, ok := value.(string); ok {
		// Python str.strip also removes the four ASCII information separators.
		value = strings.TrimFunc(name, func(r rune) bool {
			return unicode.IsSpace(r) || r >= 0x1c && r <= 0x1f
		})
	}
	switch value {
	case false, "none":
		return "0", nil
	case "minimal":
		return "0.1", nil
	case "low":
		return "0.2", nil
	case "medium":
		return "0.7", nil
	case true, "high":
		return "0.9", nil
	case "xhigh", "max":
		return "0.99", nil
	default:
		return "", fmt.Errorf("Unknown reasoning_effort: %v", think.Value)
	}
}

func inkling2Tools(tools []api.Tool) (string, error) {
	specs := make([]map[string]any, 0, len(tools))
	for _, tool := range tools {
		raw, err := json.Marshal(tool.Function.Parameters)
		if err != nil {
			return "", err
		}
		// Jinja sorts keys recursively for tool declarations. UseNumber
		// retains JSON number types when canonicalizing schema fields.
		var parameters map[string]any
		decoder := json.NewDecoder(bytes.NewReader(raw))
		decoder.UseNumber()
		if err := decoder.Decode(&parameters); err != nil {
			return "", err
		}
		if tool.Function.Parameters.Type == "" {
			delete(parameters, "type")
		}
		if parameters["properties"] == nil {
			delete(parameters, "properties")
		}
		// main's parameters type writes a missing required list as null.
		if parameters["required"] == nil {
			delete(parameters, "required")
		}
		kind := tool.Type
		if kind == "" {
			kind = "function"
		}
		specs = append(specs, map[string]any{
			"description": tool.Function.Description,
			"name":        tool.Function.Name,
			"parameters":  parameters,
			"type":        kind,
		})
	}
	return PythonJSONCompact(specs)
}

func (r *Inkling2Renderer) Render(messages []api.Message, tools []api.Tool, think *api.ThinkValue) (string, error) {
	var out strings.Builder
	if len(tools) > 0 {
		declaration, err := inkling2Tools(tools)
		if err != nil {
			return "", err
		}
		out.WriteString("<|message_system|>tool_declare<|content_xml|>" + declaration + "<|end_message|>")
	}

	writeEffort := func() error {
		effort, err := inkling2Effort(think)
		if err != nil {
			return err
		}
		out.WriteString("<|message_system|><|content_text|>Thinking effort level: " + effort + "<|end_message|>")
		return nil
	}

	effortEmitted := false
	toolCallNames := make(map[string]string)
	for _, message := range messages {
		if message.Role != "assistant" {
			continue
		}
		for _, call := range message.ToolCalls {
			if call.ID != "" {
				toolCallNames[call.ID] += call.Function.Name
			}
		}
	}
	for _, message := range messages {
		var role string
		switch message.Role {
		case "user":
			role = "<|message_user|>"
		case "assistant":
			role = "<|message_model|>" + message.ToolName
		case "system":
			role = "<|message_system|>"
		case "tool":
			name := message.ToolName
			if name == "" {
				name = toolCallNames[message.ToolCallID]
			}
			role = "<|message_tool|>" + name
		default:
			return "", fmt.Errorf("Unknown message role: %s", message.Role)
		}
		if len(message.Images) > 0 {
			return "", errors.New("inkling2: image input is not supported")
		}
		if !effortEmitted && message.Role != "system" {
			if err := writeEffort(); err != nil {
				return "", err
			}
			effortEmitted = true
		}
		if message.Role == "assistant" && message.Thinking != "" {
			out.WriteString(role + "<|content_thinking|>" + message.Thinking + "<|end_message|>")
		}
		if message.Content != "" || !(message.Role == "assistant" && (len(message.ToolCalls) > 0 || message.Thinking != "")) {
			out.WriteString(role + "<|content_text|>" + message.Content + "<|end_message|>")
		}
		if message.Role == "assistant" {
			for _, call := range message.ToolCalls {
				if message.ToolName != "" && message.ToolName != call.Function.Name {
					return "", fmt.Errorf("assistant name %s does not match its tool call %s", message.ToolName, call.Function.Name)
				}
				// The template sorts argument names; main's arguments are a map, so nested
				// objects come out sorted too.
				arguments := map[string]any(call.Function.Arguments)
				if arguments == nil {
					arguments = map[string]any{}
				}
				args, err := PythonJSONCompact(arguments)
				if err != nil {
					return "", fmt.Errorf("Inkling 2 tool call %s: %w", call.Function.Name, err)
				}
				name, err := pythonScalar(call.Function.Name)
				if err != nil {
					return "", err
				}
				body := "{\"name\":" + name + ",\"args\":" + args + "}"
				out.WriteString("<|message_model|>" + call.Function.Name + "<|content_invoke_tool_json|>" + body + "<|end_message|>")
			}
			out.WriteString("<|content_model_end_sampling|>")
		}
	}
	if !effortEmitted {
		if err := writeEffort(); err != nil {
			return "", err
		}
	}
	return out.String(), nil
}

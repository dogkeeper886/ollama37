package renderers

import (
	"strings"
	"testing"

	"github.com/ollama/ollama/api"
)

type mockRenderer struct{}

func (m *mockRenderer) Render(msgs []api.Message, tools []api.Tool, think *api.ThinkValue) (string, error) {
	return "mock-output", nil
}

func TestRegisterCustomRenderer(t *testing.T) {
	// Register a custom renderer
	Register("custom-renderer", func() Renderer {
		return &mockRenderer{}
	})

	// Retrieve and use it
	result, err := RenderWithRenderer("custom-renderer", nil, nil, nil)
	if err != nil {
		t.Fatalf("unexpected error: %v", err)
	}
	if result != "mock-output" {
		t.Errorf("expected 'mock-output', got %q", result)
	}
}

func TestBuiltInRendererStillWorks(t *testing.T) {
	// Test that qwen3-coder still works
	messages := []api.Message{
		{Role: "user", Content: "Hello"},
	}

	result, err := RenderWithRenderer("qwen3-coder", messages, nil, nil)
	if err != nil {
		t.Fatalf("unexpected error: %v", err)
	}
	if result == "" {
		t.Error("expected non-empty result from qwen3-coder renderer")
	}
}

func TestOverrideBuiltInRenderer(t *testing.T) {
	// Override the built-in renderer
	Register("qwen3-coder", func() Renderer {
		return &mockRenderer{}
	})

	// Should get the override
	result, err := RenderWithRenderer("qwen3-coder", nil, nil, nil)
	if err != nil {
		t.Fatalf("unexpected error: %v", err)
	}
	if result != "mock-output" {
		t.Errorf("expected 'mock-output' from override, got %q", result)
	}
}

func TestUnknownRendererReturnsError(t *testing.T) {
	_, err := RenderWithRenderer("nonexistent-renderer", nil, nil, nil)
	if err == nil {
		t.Error("expected error for unknown renderer")
	}
}

func TestQwen35RendererUsesXMLToolsAndNoThink(t *testing.T) {
	messages := []api.Message{{Role: "user", Content: "List projects"}}
	tools := []api.Tool{{
		Type: "function",
		Function: api.ToolFunction{
			Name:        "list_projects",
			Description: "List all projects",
		},
	}}

	got, err := RenderWithRenderer("qwen3.5", messages, tools, nil)
	if err != nil {
		t.Fatalf("unexpected error: %v", err)
	}
	if !strings.Contains(got, "<function=example_function_name>") {
		t.Errorf("qwen3.5 renderer should emit Qwen3.5 XML tool instructions, got:\n%s", got)
	}
	if !strings.HasSuffix(got, "<|im_start|>assistant\n<think>\n") {
		t.Errorf("qwen3.5 renderer should open think block by default, got suffix:\n%q", got[max(0, len(got)-40):])
	}

	thinkFalse := &api.ThinkValue{Value: false}
	gotNoThink, err := RenderWithRenderer("qwen3.5", messages, nil, thinkFalse)
	if err != nil {
		t.Fatalf("unexpected error with think=false: %v", err)
	}
	if !strings.HasSuffix(gotNoThink, "<|im_start|>assistant\n<think>\n\n</think>\n\n") {
		t.Errorf("qwen3.5 renderer should emit empty think block on think=false, got suffix:\n%q", gotNoThink[max(0, len(gotNoThink)-50):])
	}
}

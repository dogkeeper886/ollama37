package renderers

import (
	"crypto/sha256"
	"fmt"
	"os"
	"testing"

	"github.com/ollama/ollama/api"
)

const (
	inkling2Template       = "testdata/inkling2_chat_template.jinja"
	inkling2TemplateSHA256 = "53a9035f3255945704b5857657cfb00c1165090c0641c4f782a0cbf268cc16dc"
)

// verifyInkling2TemplateFixture checks the pinned template, which equals the chat template
// inkling-2-mini's GGUF carries.
func verifyInkling2TemplateFixture(t *testing.T) {
	t.Helper()
	template, err := os.ReadFile(inkling2Template)
	if err != nil {
		t.Fatalf("pinned publisher template unavailable: %v", err)
	}
	if got := fmt.Sprintf("%x", sha256.Sum256(template)); got != inkling2TemplateSHA256 {
		t.Fatalf("publisher template SHA256 = %s, want %s", got, inkling2TemplateSHA256)
	}
}

// Publisher: thinkingmachines/inkling-1116-share, revision 29e9d89ffdc5ddb340734f359576d3efd1586beb.
func TestInkling2PublisherTemplate(t *testing.T) {
	verifyInkling2TemplateFixture(t)
}

// This fork runs Inkling 2's text model only, so the renderer refuses an attachment rather than
// drop it.
func TestInkling2RendererRejectsImages(t *testing.T) {
	_, err := RenderWithRenderer("inkling2", []api.Message{{Role: "user", Content: "What is this?", Images: []api.ImageData{{1}}}}, nil, nil)
	if err == nil || err.Error() != "inkling2: image input is not supported" {
		t.Fatalf("error = %v, want the image refusal", err)
	}
}

package server

import (
	"strconv"
	"strings"

	"github.com/ollama/ollama/format"
)

const (
	gemma4RendererLegacy = "gemma4"
	gemma4RendererSmall  = "gemma4-small"
	gemma4RendererLarge  = "gemma4-large"

	// Gemma 4 small templates cover the e2b/e4b family, while 12b/26b/31b use
	// the large template. Default to the small prompt unless the model is
	// clearly in the large range.
	gemma4LargeMinParameterCount = 12_000_000_000
)

// ornithChatTemplate is the line of the ornith chat template, whitespace removed,
// that sets it apart from qwen3.5/3.6: the assistant's <think> block renders on
// every turn, not only after the last user query.
const ornithChatTemplate = `reasoning_content=reasoning_content|trim%}{{-'<|im_start|>'+message.role+'\n<think>\n'+reasoning_content+'\n</think>\n\n'+content}}`

// lfm25ChatTemplate is the line of the LFM2.5-24B-A2B chat template, whitespace
// removed, that sets it apart from qwen3.5/3.6 and ornith: its generation prompt
// opens the assistant's <think> block in one double-quoted string.
const lfm25ChatTemplate = `{{-"<|im_start|>assistant\n<think>"-}}`

// rendererForChatTemplate names the built-in renderer and parser that reproduce
// a GGUF tokenizer.chat_template, or "" for none. Library models such as
// ornith-1.5 and lfm2.5:24b ship no renderer or parser, since upstream renders
// the GGUF chat template natively; this fork has no template engine for it.
func rendererForChatTemplate(chatTemplate string) (renderer, parser string) {
	flat := strings.Join(strings.Fields(chatTemplate), "")
	switch {
	case strings.Contains(flat, ornithChatTemplate):
		return "ornith", "ornith"
	case strings.Contains(flat, lfm25ChatTemplate):
		// The pair lfm2.5:8b's manifest names (#595). The lfm2 renderer ends the
		// prompt at "<|im_start|>assistant\n"; the model then opens <think> itself,
		// which the lfm2-thinking parser waits for.
		return "lfm2", "lfm2-thinking"
	case strings.Contains(flat, "<|ifm|im_start|>"):
		return "k2-horizon", "k2-horizon"
	}
	return "", ""
}

func resolveRendererName(m *Model) string {
	if m == nil || m.Config.Renderer == "" {
		return ""
	}

	switch m.Config.Renderer {
	case gemma4RendererLegacy:
		return resolveGemma4Renderer(m)
	default:
		return m.Config.Renderer
	}
}

func resolveGemma4Renderer(m *Model) string {
	if m == nil || m.Config.Renderer != gemma4RendererLegacy {
		if m == nil {
			return gemma4RendererLegacy
		}
		return m.Config.Renderer
	}

	if renderer, ok := gemma4RendererFromName(m.ShortName); ok {
		return renderer
	}

	if renderer, ok := gemma4RendererFromName(m.Name); ok {
		return renderer
	}

	if parameterCount, ok := parseHumanParameterCount(m.Config.ModelType); ok {
		return gemma4RendererForParameterCount(parameterCount)
	}

	return gemma4RendererSmall
}

func gemma4RendererForParameterCount(parameterCount uint64) string {
	if parameterCount >= gemma4LargeMinParameterCount {
		return gemma4RendererLarge
	}

	return gemma4RendererSmall
}

func gemma4RendererFromName(name string) (string, bool) {
	lower := strings.ToLower(name)
	switch {
	case strings.Contains(lower, "e2b"), strings.Contains(lower, "e4b"):
		return gemma4RendererSmall, true
	case strings.Contains(lower, "12b"), strings.Contains(lower, "26b"), strings.Contains(lower, "31b"):
		return gemma4RendererLarge, true
	default:
		return "", false
	}
}

func parseHumanParameterCount(s string) (uint64, bool) {
	if s == "" {
		return 0, false
	}

	unit := strings.ToUpper(s[len(s)-1:])
	var multiplier float64
	switch unit {
	case "B":
		multiplier = float64(format.Billion)
	case "M":
		multiplier = float64(format.Million)
	case "K":
		multiplier = float64(format.Thousand)
	default:
		return 0, false
	}

	value, err := strconv.ParseFloat(s[:len(s)-1], 64)
	if err != nil {
		return 0, false
	}

	return uint64(value * multiplier), true
}

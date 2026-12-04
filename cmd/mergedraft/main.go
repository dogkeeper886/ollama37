// Command mergedraft merges a Gemma 4 MTP drafter GGUF (gemma4-assistant) into a gemma4 target GGUF (#461).
// The drafter's tensors are renamed draft.<name> and its gemma4-assistant.<key> settings become
// gemma4.draft.<key>; the target's settings and tensors stay as they are. Tensor data streams from the two
// source files, so the output takes the size of both.
//
// usage: go run ./cmd/mergedraft TARGET.gguf DRAFTER.gguf OUT.gguf
//
// docs/mtp-drafting.md walks through building gemma4:31b-mtp with it.
package main

import (
	"fmt"
	"io"
	"os"
	"strings"

	fsggml "github.com/ollama/ollama/fs/ggml"
)

type section struct {
	f      *os.File
	off, n int64
}

func (s section) WriteTo(w io.Writer) (int64, error) {
	return io.Copy(w, io.NewSectionReader(s.f, s.off, s.n))
}

func open(path string) (*os.File, *fsggml.GGML) {
	f, err := os.Open(path)
	if err != nil {
		panic(err)
	}
	g, err := fsggml.Decode(f, -1)
	if err != nil {
		panic(fmt.Errorf("%s: %w", path, err))
	}
	return f, g
}

func main() {
	if len(os.Args) != 4 {
		fmt.Fprintln(os.Stderr, "usage: mergedraft TARGET.gguf DRAFTER.gguf OUT.gguf")
		os.Exit(2)
	}
	tf, tg := open(os.Args[1])
	df, dg := open(os.Args[2])
	if a := tg.KV().Architecture(); a != "gemma4" {
		panic("target architecture is " + a + ", not gemma4")
	}
	arch := dg.KV().Architecture()
	if arch != "gemma4-assistant" {
		panic("drafter architecture is " + arch + ", not gemma4-assistant")
	}

	kv := fsggml.KV{}
	for k, v := range tg.KV() {
		kv[k] = v
	}
	for k, v := range dg.KV() {
		if rest, ok := strings.CutPrefix(k, arch+"."); ok {
			kv["gemma4.draft."+rest] = v
		}
	}

	var ts []*fsggml.Tensor
	add := func(f *os.File, g *fsggml.GGML, prefix string) {
		base := int64(g.Tensors().Offset)
		for _, t := range g.Tensors().Items() {
			ts = append(ts, &fsggml.Tensor{
				Name:     prefix + t.Name,
				Kind:     t.Kind,
				Shape:    t.Shape,
				WriterTo: section{f, base + int64(t.Offset), int64(t.Size())},
			})
		}
	}
	add(tf, tg, "")
	n := len(ts)
	add(df, dg, "draft.")

	out, err := os.Create(os.Args[3])
	if err != nil {
		panic(err)
	}
	if err := fsggml.WriteGGUF(out, kv, ts); err != nil {
		panic(err)
	}
	if err := out.Close(); err != nil {
		panic(err)
	}
	fmt.Printf("wrote %s: %d target tensors, %d drafter tensors\n", os.Args[3], n, len(ts)-n)
}

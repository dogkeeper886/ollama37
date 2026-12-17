package k2horizon

import (
	"slices"
	"testing"

	"github.com/ollama/ollama/model"
)

func TestK2HorizonPreTokenizer(t *testing.T) {
	vocab := &model.Vocabulary{
		Values: []string{
			"<|ifm|begin_of_text|>",
			"<|ifm|endoftext|>",
			"<|ifm|im_start|>",
			"<|ifm|im_end|>",
			"Hello",
			"Ġworld",
			"!",
			"123",
			"45",
			"'s",
		},
		Types: []int32{3, 3, 3, 3, 1, 1, 1, 1, 1, 1},
		BOS:   []int32{0},
		EOS:   []int32{1, 3},
	}

	bpe := model.NewBytePairEncoding(vocab, k2HorizonPreTokenizer)

	ids, err := bpe.Encode("<|ifm|begin_of_text|><|ifm|im_start|>Hello world!12345's<|ifm|im_end|>", true)
	if err != nil {
		t.Fatalf("Encode failed: %v", err)
	}
	want := []int32{0, 2, 4, 5, 6, 7, 8, 9, 3}
	if !slices.Equal(ids, want) {
		t.Fatalf("Encode() = %v, want %v", ids, want)
	}
	if !bpe.Is(3, model.SpecialEOS) {
		t.Fatalf("expected <|ifm|im_end|> (id 3) to be EOS")
	}
}

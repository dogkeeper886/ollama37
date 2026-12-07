package qwen35

import (
	"slices"
	"testing"

	"github.com/dlclark/regexp2"
)

// The expected rows come from llama.cpp v1.1.1's hash, computed in Python with qwen4's constants.
func TestQwen4PLERows(t *testing.T) {
	cfg := qwen4Config{
		pleNGram:   3,
		plePerGram: 8,
		pleHeads:   16,
		pleMults:   []uint64{23703573157769, 20109073645365, 8052911324071},
		pleOffsets: []uint64{0, 10000019, 20000098, 30000201, 40000322, 50000461, 60000602, 70000771, 80000960, 90001183, 100001412, 110001659, 120001912, 130002173, 140002444, 150002747},
		pleVocabs:  []uint64{10000019, 10000079, 10000103, 10000121, 10000139, 10000141, 10000169, 10000189, 10000223, 10000229, 10000247, 10000253, 10000261, 10000271, 10000303, 10000339},
	}
	cases := []struct {
		window []int64
		want   []int32
	}{
		{[]int64{248045, 9707, 248044}, []int32{5877533, 11476837, 20542842, 30151760, 48597187, 55266266, 68975287, 79159202, 82230271, 96408705, 101535963, 110776147, 122287069, 131089170, 147543367, 150326999}},
		{[]int64{12, 248044, 248044}, []int32{6000808, 19020405, 22788710, 30824784, 41183383, 55440842, 66941813, 77327074, 82046504, 95540345, 105438056, 118543135, 120309394, 137274533, 145079654, 151802366}},
	}
	for _, tc := range cases {
		rows := make([]int32, cfg.pleHeads)
		cfg.pleRows(tc.window, rows)
		if !slices.Equal(rows, tc.want) {
			t.Errorf("window %v: rows %v, want %v", tc.window, rows, tc.want)
		}
	}
}

func TestQwen4Pretokenizer(t *testing.T) {
	re := regexp2.MustCompile(qwen4Pretokenizer, regexp2.RE2)
	var got []string
	for m, _ := re.FindStringMatch("café don't 123!\n"); m != nil; m, _ = re.FindNextMatch(m) {
		got = append(got, m.String())
	}
	want := []string{"café", " don", "'t", " ", "1", "2", "3", "!\n"}
	if !slices.Equal(got, want) {
		t.Errorf("pieces %q, want %q", got, want)
	}
}

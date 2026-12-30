package ml

import "testing"

func TestFlashAttentionSupported(t *testing.T) {
	cuda := func(major, minor int) DeviceInfo {
		return DeviceInfo{DeviceID: DeviceID{Library: "CUDA"}, ComputeMajor: major, ComputeMinor: minor}
	}
	tests := []struct {
		name string
		gpus []DeviceInfo
		want bool
	}{
		{name: "kepler_sm37", gpus: []DeviceInfo{cuda(3, 7)}, want: false},
		{name: "pascal_sm61", gpus: []DeviceInfo{cuda(6, 1)}, want: false},
		{name: "volta_sm70", gpus: []DeviceInfo{cuda(7, 0)}, want: true},
		{name: "turing_sm75", gpus: []DeviceInfo{cuda(7, 5)}, want: true},
		{name: "ampere_sm86", gpus: []DeviceInfo{cuda(8, 6)}, want: true},
		{name: "mixed_pascal_ampere", gpus: []DeviceInfo{cuda(6, 1), cuda(8, 6)}, want: false},
		{name: "mixed_kepler_pascal", gpus: []DeviceInfo{cuda(3, 7), cuda(6, 1)}, want: false},
	}

	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			if got := FlashAttentionSupported(tc.gpus); got != tc.want {
				t.Fatalf("FlashAttentionSupported(%v) = %v, want %v", tc.gpus, got, tc.want)
			}
		})
	}
}

func TestQuantizedKVSupported(t *testing.T) {
	cuda := func(major, minor int) DeviceInfo {
		return DeviceInfo{DeviceID: DeviceID{Library: "CUDA"}, ComputeMajor: major, ComputeMinor: minor}
	}
	tests := []struct {
		name string
		gpus []DeviceInfo
		want bool
	}{
		{name: "kepler_sm35", gpus: []DeviceInfo{cuda(3, 5)}, want: false},
		{name: "kepler_sm37", gpus: []DeviceInfo{cuda(3, 7)}, want: true},
		{name: "pascal_sm61", gpus: []DeviceInfo{cuda(6, 1)}, want: true},
		{name: "ampere_sm86", gpus: []DeviceInfo{cuda(8, 6)}, want: true},
		{name: "mixed_kepler_pascal", gpus: []DeviceInfo{cuda(3, 7), cuda(6, 1)}, want: true},
	}

	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			if got := QuantizedKVSupported(tc.gpus); got != tc.want {
				t.Fatalf("QuantizedKVSupported(%v) = %v, want %v", tc.gpus, got, tc.want)
			}
		})
	}
}

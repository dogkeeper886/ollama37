package discover

import (
	"context"
	"log/slog"
	"os"
	"sync"
	"sync/atomic"
	"testing"

	"github.com/ollama/ollama/envconfig"
	"github.com/ollama/ollama/logutil"
	"github.com/ollama/ollama/ml"
)

func init() {
	slog.SetDefault(logutil.NewLogger(os.Stderr, envconfig.LogLevel()))
}

func TestFilterOverlapByLibrary(t *testing.T) {
	type testcase struct {
		name string
		inp  map[string]map[string]map[string]int
		exp  []bool
	}
	for _, tc := range []testcase{
		{
			name: "empty",
			inp:  map[string]map[string]map[string]int{},
			exp:  []bool{}, // needs deletion
		},
		{
			name: "single no overlap",
			inp: map[string]map[string]map[string]int{
				"CUDA": {
					"cuda_v12": {
						"GPU-d7b00605-c0c8-152d-529d-e03726d5dc52": 0,
					},
				},
			},
			exp: []bool{false},
		},
		{
			name: "100% overlap pick 2nd",
			inp: map[string]map[string]map[string]int{
				"CUDA": {
					"cuda_v12": {
						"GPU-d7b00605-c0c8-152d-529d-e03726d5dc52": 0,
						"GPU-cd6c3216-03d2-a8eb-8235-2ffbf571712e": 1,
					},
					"cuda_v13": {
						"GPU-d7b00605-c0c8-152d-529d-e03726d5dc52": 2,
						"GPU-cd6c3216-03d2-a8eb-8235-2ffbf571712e": 3,
					},
				},
			},
			exp: []bool{true, true, false, false},
		},
		{
			name: "100% overlap pick 1st",
			inp: map[string]map[string]map[string]int{
				"CUDA": {
					"cuda_v13": {
						"GPU-d7b00605-c0c8-152d-529d-e03726d5dc52": 0,
						"GPU-cd6c3216-03d2-a8eb-8235-2ffbf571712e": 1,
					},
					"cuda_v12": {
						"GPU-d7b00605-c0c8-152d-529d-e03726d5dc52": 2,
						"GPU-cd6c3216-03d2-a8eb-8235-2ffbf571712e": 3,
					},
				},
			},
			exp: []bool{false, false, true, true},
		},
		{
			name: "partial overlap pick older",
			inp: map[string]map[string]map[string]int{
				"CUDA": {
					"cuda_v13": {
						"GPU-d7b00605-c0c8-152d-529d-e03726d5dc52": 0,
					},
					"cuda_v12": {
						"GPU-d7b00605-c0c8-152d-529d-e03726d5dc52": 1,
						"GPU-cd6c3216-03d2-a8eb-8235-2ffbf571712e": 2,
					},
				},
			},
			exp: []bool{true, false, false},
		},
		{
			name: "no overlap",
			inp: map[string]map[string]map[string]int{
				"CUDA": {
					"cuda_v13": {
						"GPU-d7b00605-c0c8-152d-529d-e03726d5dc52": 0,
					},
					"cuda_v12": {
						"GPU-cd6c3216-03d2-a8eb-8235-2ffbf571712e": 1,
					},
				},
			},
			exp: []bool{false, false},
		},
	} {
		t.Run(tc.name, func(t *testing.T) {
			needsDelete := make([]bool, len(tc.exp))
			filterOverlapByLibrary(tc.inp, needsDelete)
			for i, exp := range tc.exp {
				if needsDelete[i] != exp {
					t.Fatalf("expected: %v\ngot: %v", tc.exp, needsDelete)
				}
			}
		})
	}
}

type fakeDiscoveryRunner struct {
	ids     []ml.DeviceID
	devices []ml.DeviceInfo
}

func (f *fakeDiscoveryRunner) GetActiveDeviceIDs() []ml.DeviceID { return f.ids }
func (f *fakeDiscoveryRunner) GetPort() int                      { return 0 }
func (f *fakeDiscoveryRunner) HasExited() bool                   { return false }
func (f *fakeDiscoveryRunner) GetDeviceInfos(context.Context) []ml.DeviceInfo {
	return f.devices
}

func TestGPUDevicesClonesAndRespectsNoBootstrapRefresh(t *testing.T) {
	deviceMu.Lock()
	origDevices := devices
	origLibDirs := libDirs
	origBootstrapped := bootstrapped
	origBootstrapFn := bootstrapDevicesFn

	dev0 := ml.DeviceInfo{
		DeviceID:    ml.DeviceID{ID: "GPU-0", Library: "CUDA"},
		PCIID:       "0000:01:00.0",
		TotalMemory: 11 << 30,
		FreeMemory:  10 << 30,
	}
	dev1 := ml.DeviceInfo{
		DeviceID:    ml.DeviceID{ID: "GPU-1", Library: "CUDA"},
		PCIID:       "0000:02:00.0",
		TotalMemory: 11 << 30,
		FreeMemory:  9 << 30,
	}
	devices = []ml.DeviceInfo{dev0, dev1}
	libDirs = map[string]struct{}{"": {}}
	bootstrapped = true
	var bootstrapCalls atomic.Int32
	bootstrapDevicesFn = func(ctx context.Context, dirs []string, extraEnvs map[string]string) []ml.DeviceInfo {
		bootstrapCalls.Add(1)
		return []ml.DeviceInfo{
			{DeviceID: dev0.DeviceID, PCIID: dev0.PCIID, TotalMemory: dev0.TotalMemory, FreeMemory: 3 << 30},
			{DeviceID: dev1.DeviceID, PCIID: dev1.PCIID, TotalMemory: dev1.TotalMemory, FreeMemory: 8 << 30},
		}
	}
	deviceMu.Unlock()

	t.Cleanup(func() {
		deviceMu.Lock()
		devices = origDevices
		libDirs = origLibDirs
		bootstrapped = origBootstrapped
		bootstrapDevicesFn = origBootstrapFn
		deviceMu.Unlock()
	})

	// 1. WithNoBootstrapRefresh + no runners returns cached clone without spawning bootstrap.
	snap0 := GPUDevices(WithNoBootstrapRefresh(context.Background()), nil)
	if bootstrapCalls.Load() != 0 {
		t.Fatalf("expected 0 bootstrap calls with WithNoBootstrapRefresh and no runners, got %d", bootstrapCalls.Load())
	}
	if len(snap0) != 2 || snap0[0].FreeMemory != 10<<30 || snap0[1].FreeMemory != 9<<30 {
		t.Fatalf("unexpected initial snapshot: %+v", snap0)
	}

	// 2. WithNoBootstrapRefresh + runner covering only GPU-0 refreshes GPU-0 and keeps GPU-1 cached without bootstrap.
	r0 := &fakeDiscoveryRunner{
		ids:     []ml.DeviceID{dev0.DeviceID},
		devices: []ml.DeviceInfo{{DeviceID: dev0.DeviceID, FreeMemory: 6 << 30}},
	}
	snap1 := GPUDevices(WithNoBootstrapRefresh(context.Background()), []ml.FilteredRunnerDiscovery{r0})
	if bootstrapCalls.Load() != 0 {
		t.Fatalf("expected 0 bootstrap calls with partial runner under WithNoBootstrapRefresh, got %d", bootstrapCalls.Load())
	}
	if snap1[0].FreeMemory != 6<<30 || snap1[1].FreeMemory != 9<<30 {
		t.Fatalf("expected GPU-0=6GiB GPU-1=9GiB, got %+v", snap1)
	}
	// Earlier snapshot must remain untouched (no slice aliasing).
	if snap0[0].FreeMemory != 10<<30 {
		t.Fatalf("snap0 was mutated by subsequent refresh: got %d, want %d", snap0[0].FreeMemory, uint64(10<<30))
	}

	// 3. Normal GPUDevices() still refreshes uncovered GPUs via bootstrap and does not mutate earlier snapshots.
	snap2 := GPUDevices(context.Background(), nil)
	if bootstrapCalls.Load() != 1 {
		t.Fatalf("expected 1 bootstrap call on normal refresh, got %d", bootstrapCalls.Load())
	}
	if snap2[0].FreeMemory != 3<<30 || snap2[1].FreeMemory != 8<<30 {
		t.Fatalf("unexpected post-bootstrap snapshot: %+v", snap2)
	}
	if snap0[0].FreeMemory != 10<<30 || snap1[0].FreeMemory != 6<<30 {
		t.Fatalf("earlier snapshots mutated after bootstrap refresh: snap0=%d snap1=%d", snap0[0].FreeMemory, snap1[0].FreeMemory)
	}

	// 4. Concurrent reads/refreshes must be race-free (-race).
	var wg sync.WaitGroup
	for i := range 8 {
		wg.Add(1)
		go func(iter int) {
			defer wg.Done()
			for j := range 25 {
				var got []ml.DeviceInfo
				if (iter+j)%2 == 0 {
					got = GPUDevices(WithNoBootstrapRefresh(context.Background()), []ml.FilteredRunnerDiscovery{r0})
				} else {
					got = GPUDevices(context.Background(), nil)
				}
				_ = got[0].FreeMemory
				got[0].FreeMemory = 0
			}
		}(i)
	}
	wg.Wait()
}

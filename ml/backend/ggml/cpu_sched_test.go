package ggml

import (
	"debug/elf"
	"os"
	"path/filepath"
	"runtime"
	"testing"

	fsggml "github.com/ollama/ollama/fs/ggml"
	"github.com/ollama/ollama/ml"
)

func TestSelectSchedBuft(t *testing.T) {
	initDevices()
	if len(cpus) == 0 {
		t.Skip("no CPU ggml device registered")
	}
	cpuBackend := backends[cpus[0]]
	if cpuBackend == nil {
		t.Skip("nil CPU backend")
	}
	defaultBt := backendDefaultBuft(cpuBackend)

	// Nil hostBuft always returns defaultBt.
	if got := selectSchedBuft(cpuBackend, defaultBt, nil, true); got != defaultBt {
		t.Fatalf("expected defaultBt when hostBuft is nil, got %v", got)
	}

	// Dry-run (allocMemory=false) must keep defaultBt even when a hostBuft is available.
	hostBuft := deviceHostBuft(cpus[0])
	for _, d := range gpus {
		if bt := deviceHostBuft(d); bt != nil {
			hostBuft = bt
			break
		}
	}
	if hostBuft != nil {
		if got := selectSchedBuft(cpuBackend, defaultBt, hostBuft, false); got != defaultBt {
			t.Fatalf("expected defaultBt on dry-run (allocMemory=false), got %v", got)
		}
		if got := selectSchedBuft(cpuBackend, defaultBt, hostBuft, true); got != hostBuft {
			t.Fatalf("expected hostBuft on real alloc (allocMemory=true), got %v", got)
		}
	}

	// Non-CPU backends must keep their own defaultBt even when hostBuft is set.
	if len(gpus) > 0 && hostBuft != nil {
		gpuBackend := backends[gpus[0]]
		gpuBt := backendDefaultBuft(gpuBackend)
		if got := selectSchedBuft(gpuBackend, gpuBt, hostBuft, true); got != gpuBt {
			t.Fatalf("expected GPU backend to keep its own defaultBt, got %v", got)
		}
	}
}

func TestFitThenAllocAllowsInputTensorWrite(t *testing.T) {
	f, err := os.CreateTemp(t.TempDir(), "*.gguf")
	if err != nil {
		t.Fatal(err)
	}
	if err := fsggml.WriteGGUF(f, fsggml.KV{"general.architecture": "test"}, nil); err != nil {
		f.Close()
		t.Fatal(err)
	}
	f.Close()

	// Dry-run fit sets buft->no_alloc=true; subsequent real alloc must clear
	// default CPU buft->no_alloc even when schedBufts[CPU] uses hostBuft (#795).
	fitB, err := ml.NewBackend(f.Name(), ml.BackendParams{AllocMemory: false})
	if err != nil {
		t.Fatalf("fit NewBackend: %v", err)
	}
	fitB.Close()

	allocB, err := ml.NewBackend(f.Name(), ml.BackendParams{AllocMemory: true})
	if err != nil {
		t.Fatalf("alloc NewBackend: %v", err)
	}
	defer allocB.Close()

	ctx := allocB.NewContext().Input()
	defer ctx.Close()
	it := ctx.FromInts([]int32{1, 2, 3, 4}, 4)
	ft := ctx.FromFloats([]float32{1, 2, 3, 4}, 4)
	ctx.Forward(it, ft).Compute(it, ft)
	if got := it.Bytes(); len(got) != 16 {
		t.Fatalf("expected 16 bytes from FromInts, got %d", len(got))
	}
	floats := ft.Floats()
	for i, want := range []float32{1, 2, 3, 4} {
		if floats[i] != want {
			t.Fatalf("floats[%d]=%v, want %v", i, floats[i], want)
		}
	}
}

func TestCPUBackendModulesSymbolicLinking(t *testing.T) {
	if runtime.GOOS != "linux" {
		t.Skip("ELF -Bsymbolic check applies to Linux only")
	}

	searchDirs := []string{}
	if envDir := os.Getenv("OLLAMA_LIBRARY_PATH"); envDir != "" {
		searchDirs = append(searchDirs, envDir)
	}
	searchDirs = append(searchDirs, filepath.Join("..", "..", "..", "dist", "lib", "ollama"))

	var matches []string
	for _, dir := range searchDirs {
		found, err := filepath.Glob(filepath.Join(dir, "libggml-cpu-*.so"))
		if err == nil && len(found) > 0 {
			matches = found
			break
		}
	}
	if len(matches) == 0 {
		t.Skip("no built libggml-cpu-*.so modules found to inspect")
	}

	for _, path := range matches {
		f, err := elf.Open(path)
		if err != nil {
			t.Fatalf("open %s: %v", path, err)
		}
		hasSymbolic, err := elfHasSymbolicBinding(f)
		f.Close()
		if err != nil {
			t.Fatalf("inspect %s: %v", path, err)
		}
		if !hasSymbolic {
			t.Errorf("%s lacks DT_SYMBOLIC/DF_SYMBOLIC; host Go/CGo symbols can interpose on SIMD kernels (#795)", path)
		}
	}
}

func elfHasSymbolicBinding(f *elf.File) (bool, error) {
	dyn := f.SectionByType(elf.SHT_DYNAMIC)
	if dyn == nil {
		return false, nil
	}
	data, err := dyn.Data()
	if err != nil {
		return false, err
	}
	entrySize := 16
	if f.Class == elf.ELFCLASS32 {
		entrySize = 8
	}
	for off := 0; off+entrySize <= len(data); off += entrySize {
		var tag, val uint64
		if f.Class == elf.ELFCLASS32 {
			tag = uint64(f.ByteOrder.Uint32(data[off : off+4]))
			val = uint64(f.ByteOrder.Uint32(data[off+4 : off+8]))
		} else {
			tag = f.ByteOrder.Uint64(data[off : off+8])
			val = f.ByteOrder.Uint64(data[off+8 : off+16])
		}
		if elf.DynTag(tag) == elf.DT_NULL {
			break
		}
		if elf.DynTag(tag) == elf.DT_SYMBOLIC {
			return true, nil
		}
		if elf.DynTag(tag) == elf.DT_FLAGS && (elf.DynFlag(val)&elf.DF_SYMBOLIC) != 0 {
			return true, nil
		}
	}
	return false, nil
}

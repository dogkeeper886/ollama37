package ggml

// #include <stdlib.h>
// #include "ggml.h"
// #include "ggml-cpu.h"
// #include "ggml-backend.h"
import "C"

import (
	"fmt"
	"log/slog"
	"strings"
	"unsafe"

	fsggml "github.com/ollama/ollama/fs/ggml"
)

type hadamardTransform struct {
	blockSize int32
	signs     *C.struct_ggml_tensor // nil for identity sign mode
	permHD    int64
	permNK    int64
	permRep   int64
}

type hadamardState struct {
	forward map[*C.struct_ggml_tensor]hadamardTransform
	inverse map[*C.struct_ggml_tensor]hadamardTransform
}

type hadamardCacheKey struct {
	src       *C.struct_ggml_tensor
	blockSize int32
	signs     *C.struct_ggml_tensor
	buft      C.ggml_backend_buffer_type_t
	permRep   int64
}

func initHadamard(
	meta *fsggml.GGML,
	tensors map[string]*C.struct_ggml_tensor,
	weightBuffers map[*C.struct_ggml_context]C.ggml_backend_buffer_t,
	allocMemory bool,
) (*hadamardState, error) {
	kv := meta.KV()
	version := kv.Uint("prism.hadamard.version")
	tiedOutput := kv.Bool("prism.hadamard.tied_output")
	if version == 0 {
		if tiedOutput {
			return nil, fmt.Errorf("prism.hadamard.tied_output requires prism.hadamard.version")
		}
		return nil, nil
	}
	if version != 1 && version != 2 {
		return nil, fmt.Errorf("unsupported prism.hadamard.version: %d", version)
	}
	if (version == 2) != tiedOutput {
		return nil, fmt.Errorf("prism.hadamard version 2 requires tied_output=true; version 1 forbids it")
	}

	blockSize := kv.Uint("prism.hadamard.block_size")
	if blockSize == 0 || blockSize&(blockSize-1) != 0 {
		return nil, fmt.Errorf("invalid prism.hadamard.block_size: %d", blockSize)
	}
	if transform := kv.String("prism.hadamard.transform"); transform != "normalized-sylvester-walsh-hadamard" {
		return nil, fmt.Errorf("unsupported prism.hadamard.transform: %q", transform)
	}
	if axis := kv.String("prism.hadamard.axis"); axis != "input-last-dimension" {
		return nil, fmt.Errorf("unsupported prism.hadamard.axis: %q", axis)
	}
	signMode := kv.String("prism.hadamard.sign_mode")
	if signMode != "identity" && signMode != "explicit" {
		return nil, fmt.Errorf("unsupported prism.hadamard.sign_mode: %q", signMode)
	}

	weightNames := kv.Strings("prism.hadamard.weight_names")
	if len(weightNames) == 0 {
		return nil, fmt.Errorf("prism.hadamard.weight_names is empty")
	}
	inverseNames := kv.Strings("prism.hadamard.inverse_weight_names")

	signData := make(map[int][]float32)
	if signMode == "explicit" {
		widths := kv.Ints("prism.hadamard.sign_widths")
		values := kv.Ints("prism.hadamard.sign_values")
		if len(widths) == 0 {
			return nil, fmt.Errorf("prism.hadamard.sign_mode is explicit but sign_widths is empty")
		}
		off := 0
		for _, w32 := range widths {
			w := int(w32)
			if w <= 0 || w%int(blockSize) != 0 || off+w > len(values) {
				return nil, fmt.Errorf("invalid prism.hadamard sign width: %d", w)
			}
			if _, exists := signData[w]; exists {
				return nil, fmt.Errorf("duplicate prism.hadamard sign width: %d", w)
			}
			vec := make([]float32, w)
			for i := range w {
				v := values[off+i]
				if v != 1 && v != -1 {
					return nil, fmt.Errorf("prism.hadamard sign values must be +/-1, got %d", v)
				}
				vec[i] = float32(v)
			}
			signData[w] = vec
			off += w
		}
		if off != len(values) {
			return nil, fmt.Errorf("prism.hadamard.sign_values length mismatch: consumed %d of %d", off, len(values))
		}
	}

	gdnVGrouped := kv.Bool("prism.hadamard.gdn_v_grouped")
	ssmNV := int64(kv.Uint("ssm.time_step_rank"))
	ssmNK := int64(kv.Uint("ssm.group_count"))

	type signKey struct {
		width int
		buft  C.ggml_backend_buffer_type_t
	}
	signTensors := make(map[signKey]*C.struct_ggml_tensor)

	normalizeBuft := func(buft C.ggml_backend_buffer_type_t) C.ggml_backend_buffer_type_t {
		if dev := C.ggml_backend_buft_get_device(buft); dev != nil {
			if C.ggml_backend_dev_type(dev) == C.GGML_BACKEND_DEVICE_TYPE_CPU {
				return C.ggml_backend_dev_buffer_type(dev)
			}
		}
		return buft
	}

	getSignTensor := func(width int, buft C.ggml_backend_buffer_type_t, weightName string) (*C.struct_ggml_tensor, error) {
		if len(signData) == 0 {
			return nil, nil
		}
		data, ok := signData[width]
		if !ok {
			return nil, fmt.Errorf("prism.hadamard has no sign vector for width %d (%s)", width, weightName)
		}
		buft = normalizeBuft(buft)
		key := signKey{width: width, buft: buft}
		if st, exists := signTensors[key]; exists {
			return st, nil
		}

		ctx := C.ggml_init(C.struct_ggml_init_params{
			mem_size: C.ggml_tensor_overhead(),
			no_alloc: true,
		})
		if ctx == nil {
			return nil, fmt.Errorf("failed to create prism.hadamard sign context")
		}

		st := C.ggml_new_tensor_1d(ctx, C.GGML_TYPE_F32, C.int64_t(width))
		cname := C.CString(fmt.Sprintf("prism.hadamard.signs.%d", width))
		C.ggml_set_name(st, cname)
		C.free(unsafe.Pointer(cname))

		buf := C.ggml_backend_alloc_ctx_tensors_from_buft(ctx, buft)
		if buf == nil {
			C.ggml_free(ctx)
			return nil, fmt.Errorf("unable to allocate %s prism.hadamard sign buffer", C.GoString(C.ggml_backend_buft_name(buft)))
		}
		C.ggml_backend_buffer_set_usage(buf, C.GGML_BACKEND_BUFFER_USAGE_WEIGHTS)
		if allocMemory {
			C.ggml_backend_tensor_set(st, unsafe.Pointer(&data[0]), 0, C.size_t(len(data)*4))
		}

		weightBuffers[ctx] = buf
		signTensors[key] = st
		return st, nil
	}

	state := &hadamardState{
		forward: make(map[*C.struct_ggml_tensor]hadamardTransform, len(weightNames)+1),
		inverse: make(map[*C.struct_ggml_tensor]hadamardTransform, len(inverseNames)),
	}

	var preferredBuft C.ggml_backend_buffer_type_t
	addForward := func(name string) error {
		w, ok := tensors[name]
		if !ok || w == nil {
			return fmt.Errorf("prism.hadamard weight not found: %s", name)
		}
		if int64(w.ne[0])%int64(blockSize) != 0 {
			return fmt.Errorf("prism.hadamard block_size %d does not divide ne[0]=%d for %s", blockSize, w.ne[0], name)
		}
		if w.buffer == nil {
			return fmt.Errorf("prism.hadamard weight has no buffer: %s", name)
		}
		buft := normalizeBuft(C.ggml_backend_buffer_get_type(w.buffer))
		if preferredBuft == nil {
			preferredBuft = buft
		} else if dev := C.ggml_backend_buft_get_device(preferredBuft); dev != nil && C.ggml_backend_dev_type(dev) == C.GGML_BACKEND_DEVICE_TYPE_CPU {
			if dev2 := C.ggml_backend_buft_get_device(buft); dev2 != nil && C.ggml_backend_dev_type(dev2) != C.GGML_BACKEND_DEVICE_TYPE_CPU {
				preferredBuft = buft
			}
		}

		st, err := getSignTensor(int(w.ne[0]), buft, name)
		if err != nil {
			return err
		}

		tr := hadamardTransform{
			blockSize: int32(blockSize),
			signs:     st,
		}
		if gdnVGrouped && strings.Contains(name, ".ssm_out.") {
			nIn := int64(w.ne[0])
			if ssmNK <= 0 || ssmNV <= 0 || ssmNV%ssmNK != 0 || nIn%ssmNV != 0 {
				return fmt.Errorf("prism.hadamard: bad GDN head geometry for %s (ne0=%d, nV=%d, nK=%d)", name, nIn, ssmNV, ssmNK)
			}
			tr.permHD = nIn / ssmNV
			tr.permNK = ssmNK
			tr.permRep = ssmNV / ssmNK
		}
		state.forward[w] = tr
		return nil
	}

	for _, name := range weightNames {
		if err := addForward(name); err != nil {
			return nil, err
		}
	}

	hasTokenEmbdInverse := false
	for _, name := range inverseNames {
		w, ok := tensors[name]
		if !ok || w == nil {
			return nil, fmt.Errorf("prism.hadamard inverse weight not found: %s", name)
		}
		if int64(w.ne[0])%int64(blockSize) != 0 {
			return nil, fmt.Errorf("prism.hadamard block_size %d does not divide ne[0]=%d for %s", blockSize, w.ne[0], name)
		}
		if w.buffer == nil {
			return nil, fmt.Errorf("prism.hadamard inverse weight has no buffer: %s", name)
		}
		buft := preferredBuft
		if buft == nil {
			buft = normalizeBuft(C.ggml_backend_buffer_get_type(w.buffer))
		}
		st, err := getSignTensor(int(w.ne[0]), buft, name)
		if err != nil {
			return nil, err
		}
		state.inverse[w] = hadamardTransform{
			blockSize: int32(blockSize),
			signs:     st,
		}
		if name == "token_embd.weight" {
			hasTokenEmbdInverse = true
		}
	}

	if tiedOutput {
		if !hasTokenEmbdInverse {
			return nil, fmt.Errorf("prism.hadamard.tied_output requires token_embd.weight in inverse_weight_names")
		}
		if _, ok := tensors["output.weight"]; ok {
			if err := addForward("output.weight"); err != nil {
				return nil, err
			}
		} else if err := addForward("token_embd.weight"); err != nil {
			return nil, err
		}
	}

	slog.Info("loaded prism.hadamard transforms",
		"version", version,
		"block_size", blockSize,
		"forward", len(state.forward),
		"inverse", len(state.inverse),
		"sign_tensors", len(signTensors),
		"gdn_v_grouped", gdnVGrouped)

	return state, nil
}

func (c *Context) applyHadamardForward(w, x *C.struct_ggml_tensor) *C.struct_ggml_tensor {
	if c.b.hadamard == nil {
		return x
	}
	tr, ok := c.b.hadamard.forward[w]
	if !ok {
		return x
	}

	var buft C.ggml_backend_buffer_type_t
	if w.buffer != nil {
		buft = C.ggml_backend_buffer_get_type(w.buffer)
	}
	key := hadamardCacheKey{
		src:       x,
		blockSize: tr.blockSize,
		signs:     tr.signs,
		buft:      buft,
		permRep:   tr.permRep,
	}
	if c.hadamardCache != nil {
		if cached, hit := (*c.hadamardCache)[key]; hit {
			return cached
		}
	}

	cur := x
	if tr.permRep > 1 {
		if !bool(C.ggml_is_contiguous(cur)) {
			cur = C.ggml_cont(c.ctx, cur)
		}
		ne1, ne2, ne3 := cur.ne[1], cur.ne[2], cur.ne[3]
		cur = C.ggml_reshape_4d(c.ctx, cur, C.int64_t(tr.permHD), C.int64_t(tr.permNK), C.int64_t(tr.permRep), ne1*ne2*ne3)
		cur = C.ggml_cont(c.ctx, C.ggml_permute(c.ctx, cur, 0, 2, 1, 3))
		cur = C.ggml_reshape_4d(c.ctx, cur, C.int64_t(tr.permHD*tr.permNK*tr.permRep), ne1, ne2, ne3)
	} else if !bool(C.ggml_is_contiguous(cur)) {
		cur = C.ggml_cont(c.ctx, cur)
	}

	cur = C.ggml_fwht(c.ctx, cur, tr.signs, C.int32_t(tr.blockSize), 0)
	if c.hadamardCache != nil {
		(*c.hadamardCache)[key] = cur
	}
	return cur
}

func (c *Context) applyHadamardInverse(w, out *C.struct_ggml_tensor) *C.struct_ggml_tensor {
	if c.b.hadamard == nil {
		return out
	}
	tr, ok := c.b.hadamard.inverse[w]
	if !ok {
		return out
	}
	if !bool(C.ggml_is_contiguous(out)) {
		out = C.ggml_cont(c.ctx, out)
	}
	return C.ggml_fwht(c.ctx, out, tr.signs, C.int32_t(tr.blockSize), 1)
}

func fwhtRoundTripCPU(src []float32, signs []float32, width, rows int, blockSize int32) ([]float32, error) {
	ctx := C.ggml_init(C.struct_ggml_init_params{
		mem_size: C.size_t(64 * 1024 * 1024),
		no_alloc: false,
	})
	defer C.ggml_free(ctx)

	a := C.ggml_new_tensor_2d(ctx, C.GGML_TYPE_F32, C.int64_t(width), C.int64_t(rows))
	copy(unsafe.Slice((*float32)(a.data), len(src)), src)

	var signsTensor *C.struct_ggml_tensor
	if len(signs) > 0 {
		signsTensor = C.ggml_new_tensor_1d(ctx, C.GGML_TYPE_F32, C.int64_t(width))
		copy(unsafe.Slice((*float32)(signsTensor.data), len(signs)), signs)
	}

	fwd := C.ggml_fwht(ctx, a, signsTensor, C.int32_t(blockSize), 0)
	inv := C.ggml_fwht(ctx, fwd, signsTensor, C.int32_t(blockSize), 1)

	gf := C.ggml_new_graph(ctx)
	C.ggml_build_forward_expand(gf, inv)
	if status := C.ggml_graph_compute_with_ctx(ctx, gf, 2); status != C.GGML_STATUS_SUCCESS {
		return nil, fmt.Errorf("ggml_graph_compute_with_ctx failed: %v", status)
	}

	out := make([]float32, len(src))
	copy(out, unsafe.Slice((*float32)(inv.data), len(src)))
	return out, nil
}

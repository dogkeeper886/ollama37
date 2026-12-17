#include "common.cuh"

// Normalized Sylvester Walsh-Hadamard transform with optional fused +/-1 sign vector.
bool ggml_cuda_fwht_supported(const ggml_tensor * dst);

void ggml_cuda_op_fwht(ggml_backend_cuda_context & ctx, ggml_tensor * dst);

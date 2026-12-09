#include "common.cuh"

// qwen4's hyper-connection mix on the K80 (#662): the split of the down projection into the SiLU input and the
// inject weights, and the gated mean of the streams, each in one launch.
bool ggml_cuda_should_fuse_hc_split_k80(const ggml_cgraph * cgraph, int i, int cc);
void ggml_cuda_op_hc_split_k80(ggml_backend_cuda_context & ctx, const ggml_cgraph * cgraph, int i);

// returns the number of nodes the fused launch covers, 0 when it does not apply
int  ggml_cuda_should_fuse_hc_gate_mean_k80(const ggml_cgraph * cgraph, int i, int cc);
void ggml_cuda_op_hc_gate_mean_k80(ggml_backend_cuda_context & ctx, const ggml_cgraph * cgraph, int i, int n_nodes);

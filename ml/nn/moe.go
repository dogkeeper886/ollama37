package nn

import "github.com/ollama/ollama/ml"

// SumExperts sums a MoE layer's weighted expert outputs, [dim, experts used, tokens], into [dim, tokens]. The views
// enter the graph ahead of the adds, so ggml fuses the adds into one launch (#628, #661).
func SumExperts(ctx ml.Context, experts ml.Tensor) ml.Tensor {
	views := make([]ml.Tensor, experts.Dim(1))
	for i := range views {
		views[i] = experts.View(ctx, i*experts.Stride(1), experts.Dim(0), experts.Stride(2), experts.Dim(2))
	}
	ctx.Forward(views...)
	sum := views[0]
	for _, view := range views[1:] {
		sum = sum.Add(ctx, view)
	}
	return sum
}

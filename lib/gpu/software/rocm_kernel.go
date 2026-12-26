package software

import "github.com/asymmetric-effort/datascience/lib/gpu"

// --- KernelBackend implementation for ROCmBackend ---
// Delegates to inner CUDABackend (same float64 precision model).

func (r *ROCmBackend) ReLU(a []float64) []float64    { return r.inner.ReLU(a) }
func (r *ROCmBackend) Sigmoid(a []float64) []float64 { return r.inner.Sigmoid(a) }
func (r *ROCmBackend) Tanh(a []float64) []float64    { return r.inner.Tanh(a) }
func (r *ROCmBackend) LeakyReLU(a []float64, alpha float64) []float64 {
	return r.inner.LeakyReLU(a, alpha)
}
func (r *ROCmBackend) ELU(a []float64, alpha float64) []float64 {
	return r.inner.ELU(a, alpha)
}
func (r *ROCmBackend) GELU(a []float64) []float64  { return r.inner.GELU(a) }
func (r *ROCmBackend) Swish(a []float64) []float64 { return r.inner.Swish(a) }
func (r *ROCmBackend) Clamp(a []float64, min, max float64) []float64 {
	return r.inner.Clamp(a, min, max)
}
func (r *ROCmBackend) ReLUGrad(x, grad []float64) []float64 {
	return r.inner.ReLUGrad(x, grad)
}
func (r *ROCmBackend) SigmoidGrad(out, grad []float64) []float64 {
	return r.inner.SigmoidGrad(out, grad)
}
func (r *ROCmBackend) TanhGrad(out, grad []float64) []float64 {
	return r.inner.TanhGrad(out, grad)
}
func (r *ROCmBackend) FusedMulAdd(a, b, c []float64) []float64 {
	return r.inner.FusedMulAdd(a, b, c)
}
func (r *ROCmBackend) Pow(a []float64, exp float64) []float64 {
	return r.inner.Pow(a, exp)
}
func (r *ROCmBackend) Sign(a []float64) []float64 { return r.inner.Sign(a) }
func (r *ROCmBackend) Transpose(a []float64, rows, cols int) []float64 {
	return r.inner.Transpose(a, rows, cols)
}
func (r *ROCmBackend) SumSquares(a []float64) float64 { return r.inner.SumSquares(a) }
func (r *ROCmBackend) Mean(a []float64) float64       { return r.inner.Mean(a) }
func (r *ROCmBackend) Variance(a []float64) float64   { return r.inner.Variance(a) }
func (r *ROCmBackend) L2Norm(a []float64) float64     { return r.inner.L2Norm(a) }
func (r *ROCmBackend) Fill(size int, value float64) []float64 {
	return r.inner.Fill(size, value)
}
func (r *ROCmBackend) Arange(start, stop, step float64) []float64 {
	return r.inner.Arange(start, stop, step)
}
func (r *ROCmBackend) Threshold(a []float64, threshold, value float64) []float64 {
	return r.inner.Threshold(a, threshold, value)
}

var _ gpu.KernelBackend = (*ROCmBackend)(nil)

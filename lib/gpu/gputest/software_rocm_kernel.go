package gputest

import "github.com/asymmetric-effort/datascience/lib/gpu"

// --- KernelBackend implementation for SoftwareROCmBackend ---
// Delegates to inner SoftwareCUDABackend (same float64 precision model).

func (r *SoftwareROCmBackend) ReLU(a []float64) []float64    { return r.inner.ReLU(a) }
func (r *SoftwareROCmBackend) Sigmoid(a []float64) []float64 { return r.inner.Sigmoid(a) }
func (r *SoftwareROCmBackend) Tanh(a []float64) []float64    { return r.inner.Tanh(a) }
func (r *SoftwareROCmBackend) LeakyReLU(a []float64, alpha float64) []float64 {
	return r.inner.LeakyReLU(a, alpha)
}
func (r *SoftwareROCmBackend) ELU(a []float64, alpha float64) []float64 {
	return r.inner.ELU(a, alpha)
}
func (r *SoftwareROCmBackend) GELU(a []float64) []float64  { return r.inner.GELU(a) }
func (r *SoftwareROCmBackend) Swish(a []float64) []float64 { return r.inner.Swish(a) }
func (r *SoftwareROCmBackend) Clamp(a []float64, min, max float64) []float64 {
	return r.inner.Clamp(a, min, max)
}
func (r *SoftwareROCmBackend) ReLUGrad(x, grad []float64) []float64 {
	return r.inner.ReLUGrad(x, grad)
}
func (r *SoftwareROCmBackend) SigmoidGrad(out, grad []float64) []float64 {
	return r.inner.SigmoidGrad(out, grad)
}
func (r *SoftwareROCmBackend) TanhGrad(out, grad []float64) []float64 {
	return r.inner.TanhGrad(out, grad)
}
func (r *SoftwareROCmBackend) FusedMulAdd(a, b, c []float64) []float64 {
	return r.inner.FusedMulAdd(a, b, c)
}
func (r *SoftwareROCmBackend) Pow(a []float64, exp float64) []float64 {
	return r.inner.Pow(a, exp)
}
func (r *SoftwareROCmBackend) Sign(a []float64) []float64 { return r.inner.Sign(a) }
func (r *SoftwareROCmBackend) Transpose(a []float64, rows, cols int) []float64 {
	return r.inner.Transpose(a, rows, cols)
}
func (r *SoftwareROCmBackend) SumSquares(a []float64) float64 { return r.inner.SumSquares(a) }
func (r *SoftwareROCmBackend) Mean(a []float64) float64       { return r.inner.Mean(a) }
func (r *SoftwareROCmBackend) Variance(a []float64) float64   { return r.inner.Variance(a) }
func (r *SoftwareROCmBackend) L2Norm(a []float64) float64     { return r.inner.L2Norm(a) }
func (r *SoftwareROCmBackend) Fill(size int, value float64) []float64 {
	return r.inner.Fill(size, value)
}
func (r *SoftwareROCmBackend) Arange(start, stop, step float64) []float64 {
	return r.inner.Arange(start, stop, step)
}
func (r *SoftwareROCmBackend) Threshold(a []float64, threshold, value float64) []float64 {
	return r.inner.Threshold(a, threshold, value)
}

var _ gpu.KernelBackend = (*SoftwareROCmBackend)(nil)

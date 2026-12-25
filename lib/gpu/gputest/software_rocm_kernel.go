package gputest

import "github.com/asymmetric-effort/datascience/lib/gpu"

// --- KernelBackend implementation for SoftwareROCmBackend ---
// Delegates to inner SoftwareCUDABackend (same float64 precision model).

func (r *SoftwareROCmBackend) ReLU(a []float64) []float64    { return r.inner.ReLU(a) }
func (r *SoftwareROCmBackend) Sigmoid(a []float64) []float64 { return r.inner.Sigmoid(a) }
func (r *SoftwareROCmBackend) Tanh(a []float64) []float64    { return r.inner.Tanh(a) }
func (r *SoftwareROCmBackend) Clamp(a []float64, min, max float64) []float64 {
	return r.inner.Clamp(a, min, max)
}
func (r *SoftwareROCmBackend) FusedMulAdd(a, b, c []float64) []float64 {
	return r.inner.FusedMulAdd(a, b, c)
}
func (r *SoftwareROCmBackend) SumSquares(a []float64) float64 { return r.inner.SumSquares(a) }
func (r *SoftwareROCmBackend) Mean(a []float64) float64       { return r.inner.Mean(a) }
func (r *SoftwareROCmBackend) Variance(a []float64) float64   { return r.inner.Variance(a) }

var _ gpu.KernelBackend = (*SoftwareROCmBackend)(nil)

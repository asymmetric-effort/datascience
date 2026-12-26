package software

import (
	"github.com/asymmetric-effort/datascience/lib/gpu"
)

// ROCmBackend simulates AMD ROCm/HIP GPU behavior in pure Go.
// Like CUDA, AMD GPUs support native float64, so precision matches CPU.
// HIP is architecturally similar to CUDA — the software simulator shares
// the same precision model but reports as ROCm DeviceType.
type ROCmBackend struct {
	inner *CUDABackend // reuse CUDA implementation — same precision model
}

// NewROCmBackend creates a software ROCm simulator.
func NewROCmBackend() *ROCmBackend {
	return &ROCmBackend{inner: NewCUDABackend()}
}

// --- Identity overrides (ROCm-specific) ---

func (r *ROCmBackend) Name() string               { return "software-rocm" }
func (r *ROCmBackend) IsAvailable() bool          { return r.inner.IsAvailable() }
func (r *ROCmBackend) DeviceType() gpu.DeviceType { return gpu.ROCm }
func (r *ROCmBackend) Close() error               { return r.inner.Close() }

// --- Device info (simulated AMD GPU) ---

func (r *ROCmBackend) DeviceCount() int { return 1 }
func (r *ROCmBackend) DeviceName(index int) string {
	if index == 0 {
		return "Software ROCm (AMD GPU simulator)"
	}
	return ""
}
func (r *ROCmBackend) MemoryUsed() int64  { return r.inner.MemoryUsed() }
func (r *ROCmBackend) MemoryTotal() int64 { return 16 * 1024 * 1024 * 1024 } // 16 GB simulated

// --- Delegate all compute operations to inner CUDA backend ---

func (r *ROCmBackend) MatMul(a, b []float64, m, k, n int) []float64 {
	return r.inner.MatMul(a, b, m, k, n)
}
func (r *ROCmBackend) ElementWiseMul(a, b []float64) []float64 {
	return r.inner.ElementWiseMul(a, b)
}
func (r *ROCmBackend) ElementWiseAdd(a, b []float64) []float64 {
	return r.inner.ElementWiseAdd(a, b)
}
func (r *ROCmBackend) ElementWiseSub(a, b []float64) []float64 {
	return r.inner.ElementWiseSub(a, b)
}
func (r *ROCmBackend) ElementWiseDiv(a, b []float64) []float64 {
	return r.inner.ElementWiseDiv(a, b)
}
func (r *ROCmBackend) ScalarMul(a []float64, s float64) []float64 {
	return r.inner.ScalarMul(a, s)
}
func (r *ROCmBackend) ScalarAdd(a []float64, s float64) []float64 {
	return r.inner.ScalarAdd(a, s)
}
func (r *ROCmBackend) Exp(a []float64) []float64  { return r.inner.Exp(a) }
func (r *ROCmBackend) Log(a []float64) []float64  { return r.inner.Log(a) }
func (r *ROCmBackend) Sqrt(a []float64) []float64 { return r.inner.Sqrt(a) }
func (r *ROCmBackend) Abs(a []float64) []float64  { return r.inner.Abs(a) }
func (r *ROCmBackend) Sum(a []float64) float64    { return r.inner.Sum(a) }
func (r *ROCmBackend) Max(a []float64) float64    { return r.inner.Max(a) }
func (r *ROCmBackend) Min(a []float64) float64    { return r.inner.Min(a) }
func (r *ROCmBackend) ArgMax(a []float64) int     { return r.inner.ArgMax(a) }
func (r *ROCmBackend) ArgMin(a []float64) int     { return r.inner.ArgMin(a) }
func (r *ROCmBackend) Dot(a, b []float64) float64 { return r.inner.Dot(a, b) }
func (r *ROCmBackend) Normalize(a []float64) []float64 {
	return r.inner.Normalize(a)
}
func (r *ROCmBackend) LogSumExp(a []float64) float64 { return r.inner.LogSumExp(a) }
func (r *ROCmBackend) Softmax(a []float64) []float64 { return r.inner.Softmax(a) }
func (r *ROCmBackend) FactorProduct(aV []float64, aS []int, bV []float64, bS []int, rS []int) []float64 {
	return r.inner.FactorProduct(aV, aS, bV, bS, rS)
}
func (r *ROCmBackend) Marginalize(v []float64, s []int, axis int) ([]float64, []int) {
	return r.inner.Marginalize(v, s, axis)
}
func (r *ROCmBackend) FactorReduce(v []float64, s []int, axis, index int) ([]float64, []int) {
	return r.inner.FactorReduce(v, s, axis, index)
}
func (r *ROCmBackend) FactorMaximize(v []float64, s []int, axis int) ([]float64, []int) {
	return r.inner.FactorMaximize(v, s, axis)
}
func (r *ROCmBackend) BatchMatMul(a, b []float64, bs, m, k, n int) []float64 {
	return r.inner.BatchMatMul(a, b, bs, m, k, n)
}
func (r *ROCmBackend) BatchNormalize(a []float64, bs, n int) []float64 {
	return r.inner.BatchNormalize(a, bs, n)
}
func (r *ROCmBackend) Alloc(size int) []float64 { return r.inner.Alloc(size) }
func (r *ROCmBackend) Free(data []float64)      { r.inner.Free(data) }
func (r *ROCmBackend) CopyToDevice(data []float64) []float64 {
	return r.inner.CopyToDevice(data)
}
func (r *ROCmBackend) CopyFromDevice(data []float64) []float64 {
	return r.inner.CopyFromDevice(data)
}

var _ gpu.Backend = (*ROCmBackend)(nil)
var _ gpu.GPUBackend = (*ROCmBackend)(nil)

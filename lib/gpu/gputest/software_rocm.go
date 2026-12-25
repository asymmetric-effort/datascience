package gputest

import (
	"github.com/asymmetric-effort/datascience/lib/gpu"
)

// SoftwareROCmBackend simulates AMD ROCm/HIP GPU behavior in pure Go.
// Like CUDA, AMD GPUs support native float64, so precision matches CPU.
// HIP is architecturally similar to CUDA — the software simulator shares
// the same precision model but reports as ROCm DeviceType.
type SoftwareROCmBackend struct {
	inner *SoftwareCUDABackend // reuse CUDA implementation — same precision model
}

// NewSoftwareROCmBackend creates a software ROCm simulator.
func NewSoftwareROCmBackend() *SoftwareROCmBackend {
	return &SoftwareROCmBackend{inner: NewSoftwareCUDABackend()}
}

// --- Identity overrides (ROCm-specific) ---

func (r *SoftwareROCmBackend) Name() string               { return "software-rocm" }
func (r *SoftwareROCmBackend) IsAvailable() bool          { return r.inner.IsAvailable() }
func (r *SoftwareROCmBackend) DeviceType() gpu.DeviceType { return gpu.ROCm }
func (r *SoftwareROCmBackend) Close() error               { return r.inner.Close() }

// --- Device info (simulated AMD GPU) ---

func (r *SoftwareROCmBackend) DeviceCount() int { return 1 }
func (r *SoftwareROCmBackend) DeviceName(index int) string {
	if index == 0 {
		return "Software ROCm (AMD GPU simulator)"
	}
	return ""
}
func (r *SoftwareROCmBackend) MemoryUsed() int64  { return r.inner.MemoryUsed() }
func (r *SoftwareROCmBackend) MemoryTotal() int64 { return 16 * 1024 * 1024 * 1024 } // 16 GB simulated

// --- Delegate all compute operations to inner CUDA backend ---

func (r *SoftwareROCmBackend) MatMul(a, b []float64, m, k, n int) []float64 {
	return r.inner.MatMul(a, b, m, k, n)
}
func (r *SoftwareROCmBackend) ElementWiseMul(a, b []float64) []float64 {
	return r.inner.ElementWiseMul(a, b)
}
func (r *SoftwareROCmBackend) ElementWiseAdd(a, b []float64) []float64 {
	return r.inner.ElementWiseAdd(a, b)
}
func (r *SoftwareROCmBackend) ElementWiseSub(a, b []float64) []float64 {
	return r.inner.ElementWiseSub(a, b)
}
func (r *SoftwareROCmBackend) ElementWiseDiv(a, b []float64) []float64 {
	return r.inner.ElementWiseDiv(a, b)
}
func (r *SoftwareROCmBackend) ScalarMul(a []float64, s float64) []float64 {
	return r.inner.ScalarMul(a, s)
}
func (r *SoftwareROCmBackend) ScalarAdd(a []float64, s float64) []float64 {
	return r.inner.ScalarAdd(a, s)
}
func (r *SoftwareROCmBackend) Exp(a []float64) []float64  { return r.inner.Exp(a) }
func (r *SoftwareROCmBackend) Log(a []float64) []float64  { return r.inner.Log(a) }
func (r *SoftwareROCmBackend) Sqrt(a []float64) []float64 { return r.inner.Sqrt(a) }
func (r *SoftwareROCmBackend) Abs(a []float64) []float64  { return r.inner.Abs(a) }
func (r *SoftwareROCmBackend) Sum(a []float64) float64    { return r.inner.Sum(a) }
func (r *SoftwareROCmBackend) Max(a []float64) float64    { return r.inner.Max(a) }
func (r *SoftwareROCmBackend) Min(a []float64) float64    { return r.inner.Min(a) }
func (r *SoftwareROCmBackend) ArgMax(a []float64) int     { return r.inner.ArgMax(a) }
func (r *SoftwareROCmBackend) ArgMin(a []float64) int     { return r.inner.ArgMin(a) }
func (r *SoftwareROCmBackend) Dot(a, b []float64) float64 { return r.inner.Dot(a, b) }
func (r *SoftwareROCmBackend) Normalize(a []float64) []float64 {
	return r.inner.Normalize(a)
}
func (r *SoftwareROCmBackend) LogSumExp(a []float64) float64 { return r.inner.LogSumExp(a) }
func (r *SoftwareROCmBackend) Softmax(a []float64) []float64 { return r.inner.Softmax(a) }
func (r *SoftwareROCmBackend) FactorProduct(aV []float64, aS []int, bV []float64, bS []int, rS []int) []float64 {
	return r.inner.FactorProduct(aV, aS, bV, bS, rS)
}
func (r *SoftwareROCmBackend) Marginalize(v []float64, s []int, axis int) ([]float64, []int) {
	return r.inner.Marginalize(v, s, axis)
}
func (r *SoftwareROCmBackend) FactorReduce(v []float64, s []int, axis, index int) ([]float64, []int) {
	return r.inner.FactorReduce(v, s, axis, index)
}
func (r *SoftwareROCmBackend) FactorMaximize(v []float64, s []int, axis int) ([]float64, []int) {
	return r.inner.FactorMaximize(v, s, axis)
}
func (r *SoftwareROCmBackend) BatchMatMul(a, b []float64, bs, m, k, n int) []float64 {
	return r.inner.BatchMatMul(a, b, bs, m, k, n)
}
func (r *SoftwareROCmBackend) BatchNormalize(a []float64, bs, n int) []float64 {
	return r.inner.BatchNormalize(a, bs, n)
}
func (r *SoftwareROCmBackend) Alloc(size int) []float64 { return r.inner.Alloc(size) }
func (r *SoftwareROCmBackend) Free(data []float64)      { r.inner.Free(data) }
func (r *SoftwareROCmBackend) CopyToDevice(data []float64) []float64 {
	return r.inner.CopyToDevice(data)
}
func (r *SoftwareROCmBackend) CopyFromDevice(data []float64) []float64 {
	return r.inner.CopyFromDevice(data)
}

var _ gpu.Backend = (*SoftwareROCmBackend)(nil)
var _ gpu.GPUBackend = (*SoftwareROCmBackend)(nil)

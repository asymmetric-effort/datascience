package gputest

import (
	"math"

	"github.com/asymmetric-effort/datascience/lib/gpu"
)

// SoftwareCUDABackend simulates NVIDIA CUDA GPU behavior in pure Go.
// Unlike Metal, CUDA GPUs natively support float64 (double precision),
// so this backend computes in float64 — matching CPUBackend numerically
// but simulating device memory semantics (copy-in/copy-out per operation).
//
// The key behavioral difference from CPUBackend: memory operations
// (Alloc, CopyToDevice, CopyFromDevice) simulate discrete GPU memory
// by always making copies, never sharing host pointers.
type SoftwareCUDABackend struct {
	closed       bool
	allocatedMem int64 // simulated GPU memory tracking
}

// NewSoftwareCUDABackend creates a software CUDA simulator.
func NewSoftwareCUDABackend() *SoftwareCUDABackend {
	return &SoftwareCUDABackend{}
}

func (c *SoftwareCUDABackend) Name() string               { return "software-cuda" }
func (c *SoftwareCUDABackend) IsAvailable() bool          { return !c.closed }
func (c *SoftwareCUDABackend) DeviceType() gpu.DeviceType { return gpu.CUDA }
func (c *SoftwareCUDABackend) Close() error {
	c.closed = true
	c.allocatedMem = 0
	return nil
}

// --- Compute operations (float64, same as CPU) ---

func (c *SoftwareCUDABackend) MatMul(a, b []float64, m, k, n int) []float64 {
	result := make([]float64, m*n)
	for i := 0; i < m; i++ {
		for j := 0; j < n; j++ {
			var sum float64
			for p := 0; p < k; p++ {
				sum += a[i*k+p] * b[p*n+j]
			}
			result[i*n+j] = sum
		}
	}
	return result
}

func (c *SoftwareCUDABackend) ElementWiseMul(a, b []float64) []float64 {
	r := make([]float64, len(a))
	for i := range a {
		r[i] = a[i] * b[i]
	}
	return r
}

func (c *SoftwareCUDABackend) ElementWiseAdd(a, b []float64) []float64 {
	r := make([]float64, len(a))
	for i := range a {
		r[i] = a[i] + b[i]
	}
	return r
}

func (c *SoftwareCUDABackend) ElementWiseSub(a, b []float64) []float64 {
	r := make([]float64, len(a))
	for i := range a {
		r[i] = a[i] - b[i]
	}
	return r
}

func (c *SoftwareCUDABackend) ElementWiseDiv(a, b []float64) []float64 {
	r := make([]float64, len(a))
	for i := range a {
		r[i] = a[i] / b[i]
	}
	return r
}

func (c *SoftwareCUDABackend) ScalarMul(a []float64, s float64) []float64 {
	r := make([]float64, len(a))
	for i, v := range a {
		r[i] = v * s
	}
	return r
}

func (c *SoftwareCUDABackend) ScalarAdd(a []float64, s float64) []float64 {
	r := make([]float64, len(a))
	for i, v := range a {
		r[i] = v + s
	}
	return r
}

func (c *SoftwareCUDABackend) Exp(a []float64) []float64 {
	r := make([]float64, len(a))
	for i, v := range a {
		r[i] = math.Exp(v)
	}
	return r
}

func (c *SoftwareCUDABackend) Log(a []float64) []float64 {
	r := make([]float64, len(a))
	for i, v := range a {
		r[i] = math.Log(v)
	}
	return r
}

func (c *SoftwareCUDABackend) Sqrt(a []float64) []float64 {
	r := make([]float64, len(a))
	for i, v := range a {
		r[i] = math.Sqrt(v)
	}
	return r
}

func (c *SoftwareCUDABackend) Abs(a []float64) []float64 {
	r := make([]float64, len(a))
	for i, v := range a {
		r[i] = math.Abs(v)
	}
	return r
}

func (c *SoftwareCUDABackend) Sum(a []float64) float64 {
	var s float64
	for _, v := range a {
		s += v
	}
	return s
}

func (c *SoftwareCUDABackend) Max(a []float64) float64 {
	m := a[0]
	for _, v := range a[1:] {
		if v > m {
			m = v
		}
	}
	return m
}

func (c *SoftwareCUDABackend) Min(a []float64) float64 {
	m := a[0]
	for _, v := range a[1:] {
		if v < m {
			m = v
		}
	}
	return m
}

func (c *SoftwareCUDABackend) ArgMax(a []float64) int {
	idx := 0
	for i, v := range a {
		if v > a[idx] {
			idx = i
		}
	}
	return idx
}

func (c *SoftwareCUDABackend) ArgMin(a []float64) int {
	idx := 0
	for i, v := range a {
		if v < a[idx] {
			idx = i
		}
	}
	return idx
}

func (c *SoftwareCUDABackend) Dot(a, b []float64) float64 {
	var s float64
	for i := range a {
		s += a[i] * b[i]
	}
	return s
}

func (c *SoftwareCUDABackend) Normalize(a []float64) []float64 {
	s := c.Sum(a)
	r := make([]float64, len(a))
	if s == 0 {
		return r
	}
	for i, v := range a {
		r[i] = v / s
	}
	return r
}

func (c *SoftwareCUDABackend) LogSumExp(a []float64) float64 {
	m := c.Max(a)
	var s float64
	for _, v := range a {
		s += math.Exp(v - m)
	}
	return m + math.Log(s)
}

func (c *SoftwareCUDABackend) Softmax(a []float64) []float64 {
	m := c.Max(a)
	r := make([]float64, len(a))
	var s float64
	for i, v := range a {
		r[i] = math.Exp(v - m)
		s += r[i]
	}
	for i := range r {
		r[i] /= s
	}
	return r
}

// --- Factor operations ---

func (c *SoftwareCUDABackend) FactorProduct(aValues []float64, aShape []int, bValues []float64, bShape []int, resultShape []int) []float64 {
	cpu := gpu.NewCPUBackend()
	return cpu.FactorProduct(aValues, aShape, bValues, bShape, resultShape)
}

func (c *SoftwareCUDABackend) Marginalize(values []float64, shape []int, axis int) ([]float64, []int) {
	cpu := gpu.NewCPUBackend()
	return cpu.Marginalize(values, shape, axis)
}

func (c *SoftwareCUDABackend) FactorReduce(values []float64, shape []int, axis int, index int) ([]float64, []int) {
	cpu := gpu.NewCPUBackend()
	return cpu.FactorReduce(values, shape, axis, index)
}

func (c *SoftwareCUDABackend) FactorMaximize(values []float64, shape []int, axis int) ([]float64, []int) {
	cpu := gpu.NewCPUBackend()
	return cpu.FactorMaximize(values, shape, axis)
}

// --- Batch operations ---

func (c *SoftwareCUDABackend) BatchMatMul(a, b []float64, batchSize, m, k, n int) []float64 {
	aStride := m * k
	bStride := k * n
	rStride := m * n
	result := make([]float64, batchSize*rStride)
	for batch := 0; batch < batchSize; batch++ {
		batchResult := c.MatMul(a[batch*aStride:(batch+1)*aStride], b[batch*bStride:(batch+1)*bStride], m, k, n)
		copy(result[batch*rStride:], batchResult)
	}
	return result
}

func (c *SoftwareCUDABackend) BatchNormalize(a []float64, batchSize, n int) []float64 {
	result := make([]float64, len(a))
	for batch := 0; batch < batchSize; batch++ {
		off := batch * n
		normalized := c.Normalize(a[off : off+n])
		copy(result[off:], normalized)
	}
	return result
}

// --- Memory management (simulated discrete GPU memory) ---

func (c *SoftwareCUDABackend) Alloc(size int) []float64 {
	c.allocatedMem += int64(size) * 8
	return make([]float64, size)
}

func (c *SoftwareCUDABackend) Free(data []float64) {
	c.allocatedMem -= int64(len(data)) * 8
	if c.allocatedMem < 0 {
		c.allocatedMem = 0
	}
}

func (c *SoftwareCUDABackend) CopyToDevice(data []float64) []float64 {
	dst := make([]float64, len(data))
	copy(dst, data)
	return dst
}

func (c *SoftwareCUDABackend) CopyFromDevice(data []float64) []float64 {
	dst := make([]float64, len(data))
	copy(dst, data)
	return dst
}

// --- Device info (simulated NVIDIA GPU) ---

func (c *SoftwareCUDABackend) DeviceCount() int { return 1 }
func (c *SoftwareCUDABackend) DeviceName(index int) string {
	if index == 0 {
		return "Software CUDA (NVIDIA GPU simulator)"
	}
	return ""
}
func (c *SoftwareCUDABackend) MemoryUsed() int64  { return c.allocatedMem }
func (c *SoftwareCUDABackend) MemoryTotal() int64 { return 16 * 1024 * 1024 * 1024 } // 16 GB simulated

var _ gpu.Backend = (*SoftwareCUDABackend)(nil)
var _ gpu.GPUBackend = (*SoftwareCUDABackend)(nil)

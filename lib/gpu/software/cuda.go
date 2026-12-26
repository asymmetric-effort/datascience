package software

import (
	"math"

	"github.com/asymmetric-effort/datascience/lib/gpu"
)

// CUDABackend simulates NVIDIA CUDA GPU behavior in pure Go.
// Unlike Metal, CUDA GPUs natively support float64 (double precision),
// so this backend computes in float64 — matching CPUBackend numerically
// but simulating device memory semantics (copy-in/copy-out per operation).
//
// The key behavioral difference from CPUBackend: memory operations
// (Alloc, CopyToDevice, CopyFromDevice) simulate discrete GPU memory
// by always making copies, never sharing host pointers.
type CUDABackend struct {
	closed       bool
	allocatedMem int64 // simulated GPU memory tracking
}

// NewCUDABackend creates a software CUDA simulator.
func NewCUDABackend() *CUDABackend {
	return &CUDABackend{}
}

func (c *CUDABackend) Name() string               { return "software-cuda" }
func (c *CUDABackend) IsAvailable() bool          { return !c.closed }
func (c *CUDABackend) DeviceType() gpu.DeviceType { return gpu.CUDA }
func (c *CUDABackend) Close() error {
	c.closed = true
	c.allocatedMem = 0
	return nil
}

// --- Compute operations (float64, same as CPU) ---

func (c *CUDABackend) MatMul(a, b []float64, m, k, n int) []float64 {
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

func (c *CUDABackend) ElementWiseMul(a, b []float64) []float64 {
	r := make([]float64, len(a))
	for i := range a {
		r[i] = a[i] * b[i]
	}
	return r
}

func (c *CUDABackend) ElementWiseAdd(a, b []float64) []float64 {
	r := make([]float64, len(a))
	for i := range a {
		r[i] = a[i] + b[i]
	}
	return r
}

func (c *CUDABackend) ElementWiseSub(a, b []float64) []float64 {
	r := make([]float64, len(a))
	for i := range a {
		r[i] = a[i] - b[i]
	}
	return r
}

func (c *CUDABackend) ElementWiseDiv(a, b []float64) []float64 {
	r := make([]float64, len(a))
	for i := range a {
		r[i] = a[i] / b[i]
	}
	return r
}

func (c *CUDABackend) ScalarMul(a []float64, s float64) []float64 {
	r := make([]float64, len(a))
	for i, v := range a {
		r[i] = v * s
	}
	return r
}

func (c *CUDABackend) ScalarAdd(a []float64, s float64) []float64 {
	r := make([]float64, len(a))
	for i, v := range a {
		r[i] = v + s
	}
	return r
}

func (c *CUDABackend) Exp(a []float64) []float64 {
	r := make([]float64, len(a))
	for i, v := range a {
		r[i] = math.Exp(v)
	}
	return r
}

func (c *CUDABackend) Log(a []float64) []float64 {
	r := make([]float64, len(a))
	for i, v := range a {
		r[i] = math.Log(v)
	}
	return r
}

func (c *CUDABackend) Sqrt(a []float64) []float64 {
	r := make([]float64, len(a))
	for i, v := range a {
		r[i] = math.Sqrt(v)
	}
	return r
}

func (c *CUDABackend) Abs(a []float64) []float64 {
	r := make([]float64, len(a))
	for i, v := range a {
		r[i] = math.Abs(v)
	}
	return r
}

func (c *CUDABackend) Sum(a []float64) float64 {
	var s float64
	for _, v := range a {
		s += v
	}
	return s
}

func (c *CUDABackend) Max(a []float64) float64 {
	m := a[0]
	for _, v := range a[1:] {
		if v > m {
			m = v
		}
	}
	return m
}

func (c *CUDABackend) Min(a []float64) float64 {
	m := a[0]
	for _, v := range a[1:] {
		if v < m {
			m = v
		}
	}
	return m
}

func (c *CUDABackend) ArgMax(a []float64) int {
	idx := 0
	for i, v := range a {
		if v > a[idx] {
			idx = i
		}
	}
	return idx
}

func (c *CUDABackend) ArgMin(a []float64) int {
	idx := 0
	for i, v := range a {
		if v < a[idx] {
			idx = i
		}
	}
	return idx
}

func (c *CUDABackend) Dot(a, b []float64) float64 {
	var s float64
	for i := range a {
		s += a[i] * b[i]
	}
	return s
}

func (c *CUDABackend) Normalize(a []float64) []float64 {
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

func (c *CUDABackend) LogSumExp(a []float64) float64 {
	m := c.Max(a)
	var s float64
	for _, v := range a {
		s += math.Exp(v - m)
	}
	return m + math.Log(s)
}

func (c *CUDABackend) Softmax(a []float64) []float64 {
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

func (c *CUDABackend) FactorProduct(aValues []float64, aShape []int, bValues []float64, bShape []int, resultShape []int) []float64 {
	cpu := gpu.NewCPUBackend()
	return cpu.FactorProduct(aValues, aShape, bValues, bShape, resultShape)
}

func (c *CUDABackend) Marginalize(values []float64, shape []int, axis int) ([]float64, []int) {
	cpu := gpu.NewCPUBackend()
	return cpu.Marginalize(values, shape, axis)
}

func (c *CUDABackend) FactorReduce(values []float64, shape []int, axis int, index int) ([]float64, []int) {
	cpu := gpu.NewCPUBackend()
	return cpu.FactorReduce(values, shape, axis, index)
}

func (c *CUDABackend) FactorMaximize(values []float64, shape []int, axis int) ([]float64, []int) {
	cpu := gpu.NewCPUBackend()
	return cpu.FactorMaximize(values, shape, axis)
}

// --- Batch operations ---

func (c *CUDABackend) BatchMatMul(a, b []float64, batchSize, m, k, n int) []float64 {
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

func (c *CUDABackend) BatchNormalize(a []float64, batchSize, n int) []float64 {
	result := make([]float64, len(a))
	for batch := 0; batch < batchSize; batch++ {
		off := batch * n
		normalized := c.Normalize(a[off : off+n])
		copy(result[off:], normalized)
	}
	return result
}

// --- Memory management (simulated discrete GPU memory) ---

func (c *CUDABackend) Alloc(size int) []float64 {
	c.allocatedMem += int64(size) * 8
	return make([]float64, size)
}

func (c *CUDABackend) Free(data []float64) {
	c.allocatedMem -= int64(len(data)) * 8
	if c.allocatedMem < 0 {
		c.allocatedMem = 0
	}
}

func (c *CUDABackend) CopyToDevice(data []float64) []float64 {
	dst := make([]float64, len(data))
	copy(dst, data)
	return dst
}

func (c *CUDABackend) CopyFromDevice(data []float64) []float64 {
	dst := make([]float64, len(data))
	copy(dst, data)
	return dst
}

// --- Device info (simulated NVIDIA GPU) ---

func (c *CUDABackend) DeviceCount() int { return 1 }
func (c *CUDABackend) DeviceName(index int) string {
	if index == 0 {
		return "Software CUDA (NVIDIA GPU simulator)"
	}
	return ""
}
func (c *CUDABackend) MemoryUsed() int64  { return c.allocatedMem }
func (c *CUDABackend) MemoryTotal() int64 { return 16 * 1024 * 1024 * 1024 } // 16 GB simulated

var _ gpu.Backend = (*CUDABackend)(nil)
var _ gpu.GPUBackend = (*CUDABackend)(nil)

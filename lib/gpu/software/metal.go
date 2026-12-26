package software

import (
	"math"

	"github.com/asymmetric-effort/datascience/lib/gpu"
)

// MetalBackend simulates Apple Metal GPU behavior in pure Go.
// It computes all operations in float32 internally, converting float64↔float32
// at the boundary, matching the precision characteristics of real Metal hardware.
//
// This enables testing the float32 precision path, tolerance validation,
// and GPU-specific edge cases (denormals, rounding) without Metal hardware.
type MetalBackend struct {
	closed bool
}

// NewMetalBackend creates a software Metal simulator.
func NewMetalBackend() *MetalBackend {
	return &MetalBackend{}
}

func (s *MetalBackend) Name() string               { return "software-metal" }
func (s *MetalBackend) IsAvailable() bool          { return !s.closed }
func (s *MetalBackend) DeviceType() gpu.DeviceType { return gpu.MPS }
func (s *MetalBackend) Close() error               { s.closed = true; return nil }

// --- Matrix operations ---

func (s *MetalBackend) MatMul(a, b []float64, m, k, n int) []float64 {
	a32 := f64to32(a)
	b32 := f64to32(b)
	r32 := make([]float32, m*n)
	for i := 0; i < m; i++ {
		for j := 0; j < n; j++ {
			var sum float32
			for p := 0; p < k; p++ {
				sum += a32[i*k+p] * b32[p*n+j]
			}
			r32[i*n+j] = sum
		}
	}
	return f32to64(r32)
}

// --- Element-wise operations ---

func (s *MetalBackend) ElementWiseMul(a, b []float64) []float64 {
	a32, b32 := f64to32(a), f64to32(b)
	r32 := make([]float32, len(a))
	for i := range a32 {
		r32[i] = a32[i] * b32[i]
	}
	return f32to64(r32)
}

func (s *MetalBackend) ElementWiseAdd(a, b []float64) []float64 {
	a32, b32 := f64to32(a), f64to32(b)
	r32 := make([]float32, len(a))
	for i := range a32 {
		r32[i] = a32[i] + b32[i]
	}
	return f32to64(r32)
}

func (s *MetalBackend) ElementWiseSub(a, b []float64) []float64 {
	a32, b32 := f64to32(a), f64to32(b)
	r32 := make([]float32, len(a))
	for i := range a32 {
		r32[i] = a32[i] - b32[i]
	}
	return f32to64(r32)
}

func (s *MetalBackend) ElementWiseDiv(a, b []float64) []float64 {
	a32, b32 := f64to32(a), f64to32(b)
	r32 := make([]float32, len(a))
	for i := range a32 {
		r32[i] = a32[i] / b32[i]
	}
	return f32to64(r32)
}

func (s *MetalBackend) ScalarMul(a []float64, scalar float64) []float64 {
	a32 := f64to32(a)
	s32 := float32(scalar)
	r32 := make([]float32, len(a))
	for i := range a32 {
		r32[i] = a32[i] * s32
	}
	return f32to64(r32)
}

func (s *MetalBackend) ScalarAdd(a []float64, scalar float64) []float64 {
	a32 := f64to32(a)
	s32 := float32(scalar)
	r32 := make([]float32, len(a))
	for i := range a32 {
		r32[i] = a32[i] + s32
	}
	return f32to64(r32)
}

// --- Transcendental (float32 math) ---

func (s *MetalBackend) Exp(a []float64) []float64 {
	a32 := f64to32(a)
	r32 := make([]float32, len(a))
	for i, v := range a32 {
		r32[i] = float32(math.Exp(float64(v)))
	}
	return f32to64(r32)
}

func (s *MetalBackend) Log(a []float64) []float64 {
	a32 := f64to32(a)
	r32 := make([]float32, len(a))
	for i, v := range a32 {
		r32[i] = float32(math.Log(float64(v)))
	}
	return f32to64(r32)
}

func (s *MetalBackend) Sqrt(a []float64) []float64 {
	a32 := f64to32(a)
	r32 := make([]float32, len(a))
	for i, v := range a32 {
		r32[i] = float32(math.Sqrt(float64(v)))
	}
	return f32to64(r32)
}

func (s *MetalBackend) Abs(a []float64) []float64 {
	a32 := f64to32(a)
	r32 := make([]float32, len(a))
	for i, v := range a32 {
		r32[i] = float32(math.Abs(float64(v)))
	}
	return f32to64(r32)
}

// --- Reductions (float32 accumulation) ---

func (s *MetalBackend) Sum(a []float64) float64 {
	a32 := f64to32(a)
	var sum float32
	for _, v := range a32 {
		sum += v
	}
	return float64(sum)
}

func (s *MetalBackend) Max(a []float64) float64 {
	a32 := f64to32(a)
	m := a32[0]
	for _, v := range a32[1:] {
		if v > m {
			m = v
		}
	}
	return float64(m)
}

func (s *MetalBackend) Min(a []float64) float64 {
	a32 := f64to32(a)
	m := a32[0]
	for _, v := range a32[1:] {
		if v < m {
			m = v
		}
	}
	return float64(m)
}

func (s *MetalBackend) ArgMax(a []float64) int {
	a32 := f64to32(a)
	idx := 0
	for i, v := range a32 {
		if v > a32[idx] {
			idx = i
		}
	}
	return idx
}

func (s *MetalBackend) ArgMin(a []float64) int {
	a32 := f64to32(a)
	idx := 0
	for i, v := range a32 {
		if v < a32[idx] {
			idx = i
		}
	}
	return idx
}

func (s *MetalBackend) Dot(a, b []float64) float64 {
	a32, b32 := f64to32(a), f64to32(b)
	var sum float32
	for i := range a32 {
		sum += a32[i] * b32[i]
	}
	return float64(sum)
}

func (s *MetalBackend) Normalize(a []float64) []float64 {
	a32 := f64to32(a)
	var sum float32
	for _, v := range a32 {
		sum += v
	}
	r32 := make([]float32, len(a))
	if sum == 0 {
		return f32to64(r32)
	}
	for i, v := range a32 {
		r32[i] = v / sum
	}
	return f32to64(r32)
}

// --- Softmax / LogSumExp (float32 numerics) ---

func (s *MetalBackend) LogSumExp(a []float64) float64 {
	a32 := f64to32(a)
	m := a32[0]
	for _, v := range a32[1:] {
		if v > m {
			m = v
		}
	}
	var sum float32
	for _, v := range a32 {
		sum += float32(math.Exp(float64(v - m)))
	}
	return float64(m) + math.Log(float64(sum))
}

func (s *MetalBackend) Softmax(a []float64) []float64 {
	a32 := f64to32(a)
	m := a32[0]
	for _, v := range a32[1:] {
		if v > m {
			m = v
		}
	}
	r32 := make([]float32, len(a))
	var sum float32
	for i, v := range a32 {
		r32[i] = float32(math.Exp(float64(v - m)))
		sum += r32[i]
	}
	for i := range r32 {
		r32[i] /= sum
	}
	return f32to64(r32)
}

// --- Factor operations (CPU-equivalent, matching real Metal backend) ---

func (s *MetalBackend) FactorProduct(aValues []float64, aShape []int, bValues []float64, bShape []int, resultShape []int) []float64 {
	bSize := 1
	for _, d := range bShape {
		bSize *= d
	}
	resultSize := 1
	for _, d := range resultShape {
		resultSize *= d
	}
	result := make([]float64, resultSize)
	for i, av := range aValues {
		for j, bv := range bValues {
			result[i*bSize+j] = av * bv
		}
	}
	return result
}

func (s *MetalBackend) Marginalize(values []float64, shape []int, axis int) ([]float64, []int) {
	cpu := gpu.NewCPUBackend()
	return cpu.Marginalize(values, shape, axis)
}

func (s *MetalBackend) FactorReduce(values []float64, shape []int, axis int, index int) ([]float64, []int) {
	cpu := gpu.NewCPUBackend()
	return cpu.FactorReduce(values, shape, axis, index)
}

func (s *MetalBackend) FactorMaximize(values []float64, shape []int, axis int) ([]float64, []int) {
	cpu := gpu.NewCPUBackend()
	return cpu.FactorMaximize(values, shape, axis)
}

// --- Batch operations ---

func (s *MetalBackend) BatchMatMul(a, b []float64, batchSize, m, k, n int) []float64 {
	aStride := m * k
	bStride := k * n
	rStride := m * n
	result := make([]float64, batchSize*rStride)
	for batch := 0; batch < batchSize; batch++ {
		batchResult := s.MatMul(
			a[batch*aStride:(batch+1)*aStride],
			b[batch*bStride:(batch+1)*bStride],
			m, k, n,
		)
		copy(result[batch*rStride:], batchResult)
	}
	return result
}

func (s *MetalBackend) BatchNormalize(a []float64, batchSize, n int) []float64 {
	result := make([]float64, len(a))
	for batch := 0; batch < batchSize; batch++ {
		off := batch * n
		normalized := s.Normalize(a[off : off+n])
		copy(result[off:], normalized)
	}
	return result
}

// --- Memory management (passthrough, no real GPU) ---

func (s *MetalBackend) Alloc(size int) []float64 { return make([]float64, size) }
func (s *MetalBackend) Free(data []float64)      {}
func (s *MetalBackend) CopyToDevice(data []float64) []float64 {
	dst := make([]float64, len(data))
	copy(dst, data)
	return dst
}
func (s *MetalBackend) CopyFromDevice(data []float64) []float64 {
	dst := make([]float64, len(data))
	copy(dst, data)
	return dst
}

// --- Device info (simulated Apple M1) ---

func (s *MetalBackend) DeviceCount() int { return 1 }
func (s *MetalBackend) DeviceName(index int) string {
	if index == 0 {
		return "Software Metal (Apple M1 simulator)"
	}
	return ""
}
func (s *MetalBackend) MemoryUsed() int64  { return 0 }
func (s *MetalBackend) MemoryTotal() int64 { return 8 * 1024 * 1024 * 1024 } // 8 GB simulated

// --- Interface assertions ---

var _ gpu.Backend = (*MetalBackend)(nil)
var _ gpu.GPUBackend = (*MetalBackend)(nil)

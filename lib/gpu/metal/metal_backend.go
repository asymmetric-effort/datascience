//go:build metal && darwin && cgo

// Package metal provides an Apple Metal GPU backend for the gpu.Backend interface.
// It uses Metal Performance Shaders for MatMul and custom compute shaders for
// element-wise operations. Internally computes in float32; converts at boundaries.
package metal

import (
	"math"
	"unsafe"

	"github.com/asymmetric-effort/datascience/lib/gpu"
)

// MetalBackend implements gpu.Backend using Apple Metal.
//
// Calls run on the GPU, in float32, only when they are large enough to be
// faster there; the rest run on the CPU in float64. See routing.go.
type MetalBackend struct {
	ctx *metalCtx
	cpu *gpu.CPUBackend

	// alwaysGPU disables size-based routing so tests exercise the shaders.
	alwaysGPU bool
}

// New creates a MetalBackend. Returns error if Metal is unavailable.
func New() (*MetalBackend, error) {
	ctx, err := initMetal()
	if err != nil {
		return nil, err
	}
	return &MetalBackend{ctx: ctx, cpu: gpu.NewCPUBackend()}, nil
}

func (m *MetalBackend) Name() string               { return "metal" }
func (m *MetalBackend) IsAvailable() bool          { return m.ctx != nil && isMetalAvailable() }
func (m *MetalBackend) DeviceType() gpu.DeviceType { return gpu.MPS }
func (m *MetalBackend) Close() error {
	if m.ctx != nil {
		m.ctx.close()
		m.ctx = nil
	}
	return nil
}

// --- Helper: round-trip through GPU for element-wise ops ---

// gpuElementwise runs an element-wise GPU op on float64 input, handling conversion.
func (m *MetalBackend) gpuBinaryOp(a, b []float64, op func(ag, bg, rg unsafe.Pointer, count int)) []float64 {
	n := len(a)
	if n == 0 {
		return []float64{}
	}
	a32 := float64ToFloat32(a)
	b32 := float64ToFloat32(b)

	aBuf := m.ctx.gpuAlloc(n)
	bBuf := m.ctx.gpuAlloc(n)
	rBuf := m.ctx.gpuAlloc(n)
	defer gpuFree(aBuf)
	defer gpuFree(bBuf)
	defer gpuFree(rBuf)

	m.ctx.copyToGPU(aBuf, a32)
	m.ctx.copyToGPU(bBuf, b32)
	op(aBuf, bBuf, rBuf, n)

	r32 := make([]float32, n)
	m.ctx.copyFromGPU(r32, rBuf)
	return float32ToFloat64(r32)
}

func (m *MetalBackend) gpuUnaryOp(a []float64, op func(ag, rg unsafe.Pointer, count int)) []float64 {
	n := len(a)
	if n == 0 {
		return []float64{}
	}
	a32 := float64ToFloat32(a)

	aBuf := m.ctx.gpuAlloc(n)
	rBuf := m.ctx.gpuAlloc(n)
	defer gpuFree(aBuf)
	defer gpuFree(rBuf)

	m.ctx.copyToGPU(aBuf, a32)
	op(aBuf, rBuf, n)

	r32 := make([]float32, n)
	m.ctx.copyFromGPU(r32, rBuf)
	return float32ToFloat64(r32)
}

func (m *MetalBackend) gpuReduction(a []float64, op func(ag, rg unsafe.Pointer, count int)) float64 {
	n := len(a)
	if n == 0 {
		return 0
	}
	a32 := float64ToFloat32(a)

	aBuf := m.ctx.gpuAlloc(n)
	rBuf := m.ctx.gpuAlloc(1)
	defer gpuFree(aBuf)
	defer gpuFree(rBuf)

	m.ctx.copyToGPU(aBuf, a32)
	op(aBuf, rBuf, n)

	r32 := make([]float32, 1)
	m.ctx.copyFromGPU(r32, rBuf)
	return float64(r32[0])
}

// --- Backend implementation ---

func (m *MetalBackend) MatMul(a, b []float64, rows, k, n int) []float64 {
	if !m.useGPU(rows*k*n, minMatMul) {
		return m.cpu.MatMul(a, b, rows, k, n)
	}
	a32 := float64ToFloat32(a)
	b32 := float64ToFloat32(b)

	aBuf := m.ctx.gpuAlloc(rows * k)
	bBuf := m.ctx.gpuAlloc(k * n)
	rBuf := m.ctx.gpuAlloc(rows * n)
	defer gpuFree(aBuf)
	defer gpuFree(bBuf)
	defer gpuFree(rBuf)

	m.ctx.copyToGPU(aBuf, a32)
	m.ctx.copyToGPU(bBuf, b32)
	m.ctx.matmul(aBuf, bBuf, rBuf, rows, k, n)

	r32 := make([]float32, rows*n)
	m.ctx.copyFromGPU(r32, rBuf)
	return float32ToFloat64(r32)
}

func (m *MetalBackend) ElementWiseMul(a, b []float64) []float64 {
	if !m.useGPU(len(a), never) {
		return m.cpu.ElementWiseMul(a, b)
	}
	return m.gpuBinaryOp(a, b, m.ctx.elementwiseMul)
}

func (m *MetalBackend) ElementWiseAdd(a, b []float64) []float64 {
	if !m.useGPU(len(a), never) {
		return m.cpu.ElementWiseAdd(a, b)
	}
	return m.gpuBinaryOp(a, b, m.ctx.elementwiseAdd)
}

func (m *MetalBackend) ElementWiseSub(a, b []float64) []float64 {
	if !m.useGPU(len(a), never) {
		return m.cpu.ElementWiseSub(a, b)
	}
	return m.gpuBinaryOp(a, b, m.ctx.elementwiseSub)
}

func (m *MetalBackend) ElementWiseDiv(a, b []float64) []float64 {
	if !m.useGPU(len(a), never) {
		return m.cpu.ElementWiseDiv(a, b)
	}
	return m.gpuBinaryOp(a, b, m.ctx.elementwiseDiv)
}

func (m *MetalBackend) ScalarMul(a []float64, s float64) []float64 {
	if !m.useGPU(len(a), never) {
		return m.cpu.ScalarMul(a, s)
	}
	n := len(a)
	if n == 0 {
		return []float64{}
	}
	a32 := float64ToFloat32(a)

	aBuf := m.ctx.gpuAlloc(n)
	rBuf := m.ctx.gpuAlloc(n)
	defer gpuFree(aBuf)
	defer gpuFree(rBuf)

	m.ctx.copyToGPU(aBuf, a32)
	m.ctx.scalarMul(aBuf, float32(s), rBuf, n)

	r32 := make([]float32, n)
	m.ctx.copyFromGPU(r32, rBuf)
	return float32ToFloat64(r32)
}

func (m *MetalBackend) ScalarAdd(a []float64, s float64) []float64 {
	if !m.useGPU(len(a), never) {
		return m.cpu.ScalarAdd(a, s)
	}
	n := len(a)
	if n == 0 {
		return []float64{}
	}
	a32 := float64ToFloat32(a)

	aBuf := m.ctx.gpuAlloc(n)
	rBuf := m.ctx.gpuAlloc(n)
	defer gpuFree(aBuf)
	defer gpuFree(rBuf)

	m.ctx.copyToGPU(aBuf, a32)
	m.ctx.scalarAdd(aBuf, float32(s), rBuf, n)

	r32 := make([]float32, n)
	m.ctx.copyFromGPU(r32, rBuf)
	return float32ToFloat64(r32)
}

func (m *MetalBackend) Exp(a []float64) []float64 {
	if !m.useGPU(len(a), minExp) {
		return m.cpu.Exp(a)
	}
	return m.gpuUnaryOp(a, m.ctx.expGPU)
}

func (m *MetalBackend) Log(a []float64) []float64 {
	if !m.useGPU(len(a), minLog) {
		return m.cpu.Log(a)
	}
	return m.gpuUnaryOp(a, m.ctx.logGPU)
}

func (m *MetalBackend) Sqrt(a []float64) []float64 {
	if !m.useGPU(len(a), never) {
		return m.cpu.Sqrt(a)
	}
	return m.gpuUnaryOp(a, m.ctx.sqrtGPU)
}

func (m *MetalBackend) Abs(a []float64) []float64 {
	if !m.useGPU(len(a), never) {
		return m.cpu.Abs(a)
	}
	return m.gpuUnaryOp(a, m.ctx.absGPU)
}

func (m *MetalBackend) Sum(a []float64) float64 {
	if !m.useGPU(len(a), never) {
		return m.cpu.Sum(a)
	}
	return m.gpuReduction(a, m.ctx.sumGPU)
}

func (m *MetalBackend) Max(a []float64) float64 {
	if len(a) > 0 && !m.useGPU(len(a), never) {
		return m.cpu.Max(a)
	}
	return m.gpuReduction(a, m.ctx.maxGPU)
}

func (m *MetalBackend) Min(a []float64) float64 {
	if len(a) > 0 && !m.useGPU(len(a), never) {
		return m.cpu.Min(a)
	}
	return m.gpuReduction(a, m.ctx.minGPU)
}

func (m *MetalBackend) Normalize(a []float64) []float64 {
	if !m.useGPU(len(a), never) {
		return m.cpu.Normalize(a)
	}
	return m.gpuUnaryOp(a, m.ctx.normalizeGPU)
}

func (m *MetalBackend) Softmax(a []float64) []float64 {
	if !m.useGPU(len(a), minSoftmax) {
		return m.cpu.Softmax(a)
	}
	return m.gpuUnaryOp(a, m.ctx.softmaxGPU)
}

// --- ArgMax/ArgMin/Dot: CPU fallback (small data, not worth GPU dispatch) ---

func (m *MetalBackend) ArgMax(a []float64) int {
	idx := 0
	for i, v := range a {
		if v > a[idx] {
			idx = i
		}
	}
	return idx
}

func (m *MetalBackend) ArgMin(a []float64) int {
	idx := 0
	for i, v := range a {
		if v < a[idx] {
			idx = i
		}
	}
	return idx
}

func (m *MetalBackend) Dot(a, b []float64) float64 {
	var s float64
	for i := range a {
		s += a[i] * b[i]
	}
	return s
}

// --- Factor operations: CPU fallback (complex indexing, not easily parallelizable) ---

func (m *MetalBackend) FactorProduct(aValues []float64, aShape []int, bValues []float64, bShape []int, resultShape []int) []float64 {
	// CPU fallback: outer product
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

func (m *MetalBackend) Marginalize(values []float64, shape []int, axis int) ([]float64, []int) {
	// Delegate to CPU backend logic
	cpu := gpu.NewCPUBackend()
	return cpu.Marginalize(values, shape, axis)
}

func (m *MetalBackend) FactorReduce(values []float64, shape []int, axis int, index int) ([]float64, []int) {
	cpu := gpu.NewCPUBackend()
	return cpu.FactorReduce(values, shape, axis, index)
}

func (m *MetalBackend) FactorMaximize(values []float64, shape []int, axis int) ([]float64, []int) {
	cpu := gpu.NewCPUBackend()
	return cpu.FactorMaximize(values, shape, axis)
}

func (m *MetalBackend) LogSumExp(a []float64) float64 {
	maxVal := m.Max(a)
	var s float64
	for _, v := range a {
		s += math.Exp(v - maxVal)
	}
	return maxVal + math.Log(s)
}

// --- Batch operations ---

func (m *MetalBackend) BatchMatMul(a, b []float64, batchSize, rows, k, n int) []float64 {
	aStride := rows * k
	bStride := k * n
	rStride := rows * n
	result := make([]float64, batchSize*rStride)
	for batch := 0; batch < batchSize; batch++ {
		batchResult := m.MatMul(
			a[batch*aStride:(batch+1)*aStride],
			b[batch*bStride:(batch+1)*bStride],
			rows, k, n,
		)
		copy(result[batch*rStride:], batchResult)
	}
	return result
}

func (m *MetalBackend) BatchNormalize(a []float64, batchSize, n int) []float64 {
	result := make([]float64, len(a))
	for batch := 0; batch < batchSize; batch++ {
		off := batch * n
		slice := a[off : off+n]
		normalized := m.Normalize(slice)
		copy(result[off:], normalized)
	}
	return result
}

// --- Memory management ---

func (m *MetalBackend) Alloc(size int) []float64 {
	return make([]float64, size)
}

func (m *MetalBackend) Free(data []float64) {
	// No-op at the Go level; GPU buffers are managed per-operation.
}

func (m *MetalBackend) CopyToDevice(data []float64) []float64 {
	dst := make([]float64, len(data))
	copy(dst, data)
	return dst
}

func (m *MetalBackend) CopyFromDevice(data []float64) []float64 {
	dst := make([]float64, len(data))
	copy(dst, data)
	return dst
}

// --- Device info ---

func (m *MetalBackend) DeviceCount() int {
	return metalDeviceCount()
}

func (m *MetalBackend) DeviceName(index int) string {
	if index == 0 {
		return m.ctx.deviceName()
	}
	return ""
}

func (m *MetalBackend) MemoryUsed() int64 {
	return m.ctx.memoryUsed()
}

func (m *MetalBackend) MemoryTotal() int64 {
	return m.ctx.memoryTotal()
}

// --- Interface assertions ---

var _ gpu.Backend = (*MetalBackend)(nil)
var _ gpu.GPUBackend = (*MetalBackend)(nil)

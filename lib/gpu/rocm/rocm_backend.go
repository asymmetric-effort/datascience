//go:build rocm && cgo

// Package rocm provides an AMD ROCm/HIP GPU backend implementing gpu.Backend.
// It uses rocBLAS for matrix multiplication and custom HIP compute kernels for
// element-wise operations. All internal computation uses float64 (double)
// natively on the GPU, giving full double precision.
package rocm

import (
	"math"
	"unsafe"

	"github.com/asymmetric-effort/datascience/lib/gpu"
)

// ROCmBackend implements gpu.Backend using AMD ROCm/HIP.
type ROCmBackend struct {
	ctx *rocmCtx
}

// New creates a ROCmBackend. Returns error if ROCm/HIP is unavailable.
func New() (*ROCmBackend, error) {
	ctx, err := initROCm()
	if err != nil {
		return nil, err
	}
	return &ROCmBackend{ctx: ctx}, nil
}

func (r *ROCmBackend) Name() string               { return "rocm" }
func (r *ROCmBackend) IsAvailable() bool          { return r.ctx != nil && isROCmAvailable() }
func (r *ROCmBackend) DeviceType() gpu.DeviceType { return gpu.ROCm }
func (r *ROCmBackend) Close() error {
	if r.ctx != nil {
		r.ctx.close()
		r.ctx = nil
	}
	return nil
}

// --- Helper: round-trip through GPU for element-wise ops ---

// gpuBinaryOp runs a binary GPU op on float64 input.
func (r *ROCmBackend) gpuBinaryOp(a, b []float64, op func(ag, bg, rg unsafe.Pointer, count int)) []float64 {
	n := len(a)
	if n == 0 {
		return []float64{}
	}

	aBuf := r.ctx.gpuAlloc(n)
	bBuf := r.ctx.gpuAlloc(n)
	rBuf := r.ctx.gpuAlloc(n)
	defer gpuFree(aBuf)
	defer gpuFree(bBuf)
	defer gpuFree(rBuf)

	r.ctx.copyToGPU(aBuf, a)
	r.ctx.copyToGPU(bBuf, b)
	op(aBuf, bBuf, rBuf, n)

	result := make([]float64, n)
	r.ctx.copyFromGPU(result, rBuf)
	return result
}

func (r *ROCmBackend) gpuUnaryOp(a []float64, op func(ag, rg unsafe.Pointer, count int)) []float64 {
	n := len(a)
	if n == 0 {
		return []float64{}
	}

	aBuf := r.ctx.gpuAlloc(n)
	rBuf := r.ctx.gpuAlloc(n)
	defer gpuFree(aBuf)
	defer gpuFree(rBuf)

	r.ctx.copyToGPU(aBuf, a)
	op(aBuf, rBuf, n)

	result := make([]float64, n)
	r.ctx.copyFromGPU(result, rBuf)
	return result
}

func (r *ROCmBackend) gpuReduction(a []float64, op func(ag, rg unsafe.Pointer, count int)) float64 {
	n := len(a)
	if n == 0 {
		return 0
	}

	aBuf := r.ctx.gpuAlloc(n)
	rBuf := r.ctx.gpuAlloc(1)
	defer gpuFree(aBuf)
	defer gpuFree(rBuf)

	r.ctx.copyToGPU(aBuf, a)
	op(aBuf, rBuf, n)

	result := make([]float64, 1)
	r.ctx.copyFromGPU(result, rBuf)
	return result[0]
}

// --- Backend implementation ---

func (r *ROCmBackend) MatMul(a, b []float64, rows, k, n int) []float64 {
	if rows == 0 || k == 0 || n == 0 {
		return make([]float64, rows*n)
	}
	aBuf := r.ctx.gpuAlloc(rows * k)
	bBuf := r.ctx.gpuAlloc(k * n)
	rBuf := r.ctx.gpuAlloc(rows * n)
	defer gpuFree(aBuf)
	defer gpuFree(bBuf)
	defer gpuFree(rBuf)

	r.ctx.copyToGPU(aBuf, a)
	r.ctx.copyToGPU(bBuf, b)
	r.ctx.matmul(aBuf, bBuf, rBuf, rows, k, n)

	result := make([]float64, rows*n)
	r.ctx.copyFromGPU(result, rBuf)
	return result
}

func (r *ROCmBackend) ElementWiseMul(a, b []float64) []float64 {
	return r.gpuBinaryOp(a, b, r.ctx.elementwiseMul)
}

func (r *ROCmBackend) ElementWiseAdd(a, b []float64) []float64 {
	return r.gpuBinaryOp(a, b, r.ctx.elementwiseAdd)
}

func (r *ROCmBackend) ElementWiseSub(a, b []float64) []float64 {
	return r.gpuBinaryOp(a, b, r.ctx.elementwiseSub)
}

func (r *ROCmBackend) ElementWiseDiv(a, b []float64) []float64 {
	return r.gpuBinaryOp(a, b, r.ctx.elementwiseDiv)
}

func (r *ROCmBackend) ScalarMul(a []float64, s float64) []float64 {
	n := len(a)
	if n == 0 {
		return []float64{}
	}

	aBuf := r.ctx.gpuAlloc(n)
	rBuf := r.ctx.gpuAlloc(n)
	defer gpuFree(aBuf)
	defer gpuFree(rBuf)

	r.ctx.copyToGPU(aBuf, a)
	r.ctx.scalarMul(aBuf, s, rBuf, n)

	result := make([]float64, n)
	r.ctx.copyFromGPU(result, rBuf)
	return result
}

func (r *ROCmBackend) ScalarAdd(a []float64, s float64) []float64 {
	n := len(a)
	if n == 0 {
		return []float64{}
	}

	aBuf := r.ctx.gpuAlloc(n)
	rBuf := r.ctx.gpuAlloc(n)
	defer gpuFree(aBuf)
	defer gpuFree(rBuf)

	r.ctx.copyToGPU(aBuf, a)
	r.ctx.scalarAdd(aBuf, s, rBuf, n)

	result := make([]float64, n)
	r.ctx.copyFromGPU(result, rBuf)
	return result
}

func (r *ROCmBackend) Exp(a []float64) []float64 {
	return r.gpuUnaryOp(a, r.ctx.expGPU)
}

func (r *ROCmBackend) Log(a []float64) []float64 {
	return r.gpuUnaryOp(a, r.ctx.logGPU)
}

func (r *ROCmBackend) Sqrt(a []float64) []float64 {
	return r.gpuUnaryOp(a, r.ctx.sqrtGPU)
}

func (r *ROCmBackend) Abs(a []float64) []float64 {
	return r.gpuUnaryOp(a, r.ctx.absGPU)
}

func (r *ROCmBackend) Sum(a []float64) float64 {
	return r.gpuReduction(a, r.ctx.sumGPU)
}

func (r *ROCmBackend) Max(a []float64) float64 {
	return r.gpuReduction(a, r.ctx.maxGPU)
}

func (r *ROCmBackend) Min(a []float64) float64 {
	return r.gpuReduction(a, r.ctx.minGPU)
}

func (r *ROCmBackend) Normalize(a []float64) []float64 {
	return r.gpuUnaryOp(a, r.ctx.normalizeGPU)
}

func (r *ROCmBackend) Softmax(a []float64) []float64 {
	return r.gpuUnaryOp(a, r.ctx.softmaxGPU)
}

// --- ArgMax/ArgMin/Dot: CPU fallback (small data, not worth GPU dispatch) ---

func (r *ROCmBackend) ArgMax(a []float64) int {
	idx := 0
	for i, v := range a {
		if v > a[idx] {
			idx = i
		}
	}
	return idx
}

func (r *ROCmBackend) ArgMin(a []float64) int {
	idx := 0
	for i, v := range a {
		if v < a[idx] {
			idx = i
		}
	}
	return idx
}

func (r *ROCmBackend) Dot(a, b []float64) float64 {
	var s float64
	for i := range a {
		s += a[i] * b[i]
	}
	return s
}

// --- Factor operations: CPU fallback (complex indexing, not easily parallelizable) ---

func (r *ROCmBackend) FactorProduct(aValues []float64, aShape []int, bValues []float64, bShape []int, resultShape []int) []float64 {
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

func (r *ROCmBackend) Marginalize(values []float64, shape []int, axis int) ([]float64, []int) {
	cpu := gpu.NewCPUBackend()
	return cpu.Marginalize(values, shape, axis)
}

func (r *ROCmBackend) FactorReduce(values []float64, shape []int, axis int, index int) ([]float64, []int) {
	cpu := gpu.NewCPUBackend()
	return cpu.FactorReduce(values, shape, axis, index)
}

func (r *ROCmBackend) FactorMaximize(values []float64, shape []int, axis int) ([]float64, []int) {
	cpu := gpu.NewCPUBackend()
	return cpu.FactorMaximize(values, shape, axis)
}

func (r *ROCmBackend) LogSumExp(a []float64) float64 {
	maxVal := r.Max(a)
	var s float64
	for _, v := range a {
		s += math.Exp(v - maxVal)
	}
	return maxVal + math.Log(s)
}

// --- Batch operations ---

func (r *ROCmBackend) BatchMatMul(a, b []float64, batchSize, rows, k, n int) []float64 {
	aStride := rows * k
	bStride := k * n
	rStride := rows * n
	result := make([]float64, batchSize*rStride)
	for batch := 0; batch < batchSize; batch++ {
		batchResult := r.MatMul(
			a[batch*aStride:(batch+1)*aStride],
			b[batch*bStride:(batch+1)*bStride],
			rows, k, n,
		)
		copy(result[batch*rStride:], batchResult)
	}
	return result
}

func (r *ROCmBackend) BatchNormalize(a []float64, batchSize, n int) []float64 {
	result := make([]float64, len(a))
	for batch := 0; batch < batchSize; batch++ {
		off := batch * n
		slice := a[off : off+n]
		normalized := r.Normalize(slice)
		copy(result[off:], normalized)
	}
	return result
}

// --- Memory management ---

func (r *ROCmBackend) Alloc(size int) []float64 {
	return make([]float64, size)
}

func (r *ROCmBackend) Free(data []float64) {
	// No-op at the Go level; GPU buffers are managed per-operation.
}

func (r *ROCmBackend) CopyToDevice(data []float64) []float64 {
	dst := make([]float64, len(data))
	copy(dst, data)
	return dst
}

func (r *ROCmBackend) CopyFromDevice(data []float64) []float64 {
	dst := make([]float64, len(data))
	copy(dst, data)
	return dst
}

// --- Device info ---

func (r *ROCmBackend) DeviceCount() int {
	return rocmDeviceCount()
}

func (r *ROCmBackend) DeviceName(index int) string {
	if index == 0 {
		return r.ctx.deviceName()
	}
	return ""
}

func (r *ROCmBackend) MemoryUsed() int64 {
	return r.ctx.memoryUsed()
}

func (r *ROCmBackend) MemoryTotal() int64 {
	return r.ctx.memoryTotal()
}

// --- Interface assertions ---

var _ gpu.Backend = (*ROCmBackend)(nil)
var _ gpu.GPUBackend = (*ROCmBackend)(nil)

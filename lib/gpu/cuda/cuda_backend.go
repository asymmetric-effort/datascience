//go:build cuda && cgo

// Package cuda provides an NVIDIA CUDA GPU backend for the gpu.Backend interface.
// It uses cuBLAS for matrix multiplication and custom CUDA kernels for
// element-wise operations. All computation uses native float64 (double) precision.
package cuda

import (
	"math"
	"unsafe"

	"github.com/asymmetric-effort/datascience/lib/gpu"
)

// CUDABackend implements gpu.Backend using NVIDIA CUDA.
type CUDABackend struct {
	ctx *cudaCtx
}

// New creates a CUDABackend. Returns error if CUDA is unavailable.
func New() (*CUDABackend, error) {
	ctx, err := initCUDA()
	if err != nil {
		return nil, err
	}
	return &CUDABackend{ctx: ctx}, nil
}

func (c *CUDABackend) Name() string               { return "cuda" }
func (c *CUDABackend) IsAvailable() bool          { return c.ctx != nil && isCUDAAvailable() }
func (c *CUDABackend) DeviceType() gpu.DeviceType { return gpu.CUDA }
func (c *CUDABackend) Close() error {
	if c.ctx != nil {
		c.ctx.close()
		c.ctx = nil
	}
	return nil
}

// --- Helper: round-trip through GPU for element-wise ops ---

// gpuBinaryOp runs a binary GPU op on float64 input, handling alloc/copy.
func (c *CUDABackend) gpuBinaryOp(a, b []float64, op func(ag, bg, rg unsafe.Pointer, count int)) []float64 {
	n := len(a)
	if n == 0 {
		return []float64{}
	}

	aBuf := c.ctx.gpuAlloc(n)
	bBuf := c.ctx.gpuAlloc(n)
	rBuf := c.ctx.gpuAlloc(n)
	defer gpuFree(aBuf)
	defer gpuFree(bBuf)
	defer gpuFree(rBuf)

	c.ctx.copyToGPU(aBuf, a)
	c.ctx.copyToGPU(bBuf, b)
	op(aBuf, bBuf, rBuf, n)

	result := make([]float64, n)
	c.ctx.copyFromGPU(result, rBuf)
	return result
}

func (c *CUDABackend) gpuUnaryOp(a []float64, op func(ag, rg unsafe.Pointer, count int)) []float64 {
	n := len(a)
	if n == 0 {
		return []float64{}
	}

	aBuf := c.ctx.gpuAlloc(n)
	rBuf := c.ctx.gpuAlloc(n)
	defer gpuFree(aBuf)
	defer gpuFree(rBuf)

	c.ctx.copyToGPU(aBuf, a)
	op(aBuf, rBuf, n)

	result := make([]float64, n)
	c.ctx.copyFromGPU(result, rBuf)
	return result
}

func (c *CUDABackend) gpuReduction(a []float64, op func(ag, rg unsafe.Pointer, count int)) float64 {
	n := len(a)
	if n == 0 {
		return 0
	}

	aBuf := c.ctx.gpuAlloc(n)
	rBuf := c.ctx.gpuAlloc(1)
	defer gpuFree(aBuf)
	defer gpuFree(rBuf)

	c.ctx.copyToGPU(aBuf, a)
	op(aBuf, rBuf, n)

	result := make([]float64, 1)
	c.ctx.copyFromGPU(result, rBuf)
	return result[0]
}

// --- Backend implementation ---

func (c *CUDABackend) MatMul(a, b []float64, rows, k, n int) []float64 {
	if rows == 0 || k == 0 || n == 0 {
		return make([]float64, rows*n)
	}
	aBuf := c.ctx.gpuAlloc(rows * k)
	bBuf := c.ctx.gpuAlloc(k * n)
	rBuf := c.ctx.gpuAlloc(rows * n)
	defer gpuFree(aBuf)
	defer gpuFree(bBuf)
	defer gpuFree(rBuf)

	c.ctx.copyToGPU(aBuf, a)
	c.ctx.copyToGPU(bBuf, b)
	c.ctx.matmul(aBuf, bBuf, rBuf, rows, k, n)

	result := make([]float64, rows*n)
	c.ctx.copyFromGPU(result, rBuf)
	return result
}

func (c *CUDABackend) ElementWiseMul(a, b []float64) []float64 {
	return c.gpuBinaryOp(a, b, c.ctx.elementwiseMul)
}

func (c *CUDABackend) ElementWiseAdd(a, b []float64) []float64 {
	return c.gpuBinaryOp(a, b, c.ctx.elementwiseAdd)
}

func (c *CUDABackend) ElementWiseSub(a, b []float64) []float64 {
	return c.gpuBinaryOp(a, b, c.ctx.elementwiseSub)
}

func (c *CUDABackend) ElementWiseDiv(a, b []float64) []float64 {
	return c.gpuBinaryOp(a, b, c.ctx.elementwiseDiv)
}

func (c *CUDABackend) ScalarMul(a []float64, s float64) []float64 {
	n := len(a)
	if n == 0 {
		return []float64{}
	}

	aBuf := c.ctx.gpuAlloc(n)
	rBuf := c.ctx.gpuAlloc(n)
	defer gpuFree(aBuf)
	defer gpuFree(rBuf)

	c.ctx.copyToGPU(aBuf, a)
	c.ctx.scalarMul(aBuf, s, rBuf, n)

	result := make([]float64, n)
	c.ctx.copyFromGPU(result, rBuf)
	return result
}

func (c *CUDABackend) ScalarAdd(a []float64, s float64) []float64 {
	n := len(a)
	if n == 0 {
		return []float64{}
	}

	aBuf := c.ctx.gpuAlloc(n)
	rBuf := c.ctx.gpuAlloc(n)
	defer gpuFree(aBuf)
	defer gpuFree(rBuf)

	c.ctx.copyToGPU(aBuf, a)
	c.ctx.scalarAdd(aBuf, s, rBuf, n)

	result := make([]float64, n)
	c.ctx.copyFromGPU(result, rBuf)
	return result
}

func (c *CUDABackend) Exp(a []float64) []float64 {
	return c.gpuUnaryOp(a, c.ctx.expGPU)
}

func (c *CUDABackend) Log(a []float64) []float64 {
	return c.gpuUnaryOp(a, c.ctx.logGPU)
}

func (c *CUDABackend) Sqrt(a []float64) []float64 {
	return c.gpuUnaryOp(a, c.ctx.sqrtGPU)
}

func (c *CUDABackend) Abs(a []float64) []float64 {
	return c.gpuUnaryOp(a, c.ctx.absGPU)
}

func (c *CUDABackend) Sum(a []float64) float64 {
	return c.gpuReduction(a, c.ctx.sumGPU)
}

func (c *CUDABackend) Max(a []float64) float64 {
	return c.gpuReduction(a, c.ctx.maxGPU)
}

func (c *CUDABackend) Min(a []float64) float64 {
	return c.gpuReduction(a, c.ctx.minGPU)
}

func (c *CUDABackend) Normalize(a []float64) []float64 {
	return c.gpuUnaryOp(a, c.ctx.normalizeGPU)
}

func (c *CUDABackend) Softmax(a []float64) []float64 {
	return c.gpuUnaryOp(a, c.ctx.softmaxGPU)
}

// --- ArgMax/ArgMin/Dot: CPU fallback (small data, not worth GPU dispatch) ---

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

// --- Factor operations: CPU fallback (complex indexing, not easily parallelizable) ---

func (c *CUDABackend) FactorProduct(aValues []float64, aShape []int, bValues []float64, bShape []int, resultShape []int) []float64 {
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

func (c *CUDABackend) LogSumExp(a []float64) float64 {
	maxVal := c.Max(a)
	var s float64
	for _, v := range a {
		s += math.Exp(v - maxVal)
	}
	return maxVal + math.Log(s)
}

// --- Batch operations ---

func (c *CUDABackend) BatchMatMul(a, b []float64, batchSize, rows, k, n int) []float64 {
	aStride := rows * k
	bStride := k * n
	rStride := rows * n
	result := make([]float64, batchSize*rStride)
	for batch := 0; batch < batchSize; batch++ {
		batchResult := c.MatMul(
			a[batch*aStride:(batch+1)*aStride],
			b[batch*bStride:(batch+1)*bStride],
			rows, k, n,
		)
		copy(result[batch*rStride:], batchResult)
	}
	return result
}

func (c *CUDABackend) BatchNormalize(a []float64, batchSize, n int) []float64 {
	result := make([]float64, len(a))
	for batch := 0; batch < batchSize; batch++ {
		off := batch * n
		slice := a[off : off+n]
		normalized := c.Normalize(slice)
		copy(result[off:], normalized)
	}
	return result
}

// --- Memory management ---

func (c *CUDABackend) Alloc(size int) []float64 {
	return make([]float64, size)
}

func (c *CUDABackend) Free(data []float64) {
	// No-op at the Go level; GPU buffers are managed per-operation.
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

// --- Device info ---

func (c *CUDABackend) DeviceCount() int {
	return cudaDeviceCount()
}

func (c *CUDABackend) DeviceName(index int) string {
	if index == 0 {
		return c.ctx.deviceName()
	}
	return ""
}

func (c *CUDABackend) MemoryUsed() int64 {
	return c.ctx.memoryUsed()
}

func (c *CUDABackend) MemoryTotal() int64 {
	return c.ctx.memoryTotal()
}

// --- Interface assertions ---

var _ gpu.Backend = (*CUDABackend)(nil)
var _ gpu.GPUBackend = (*CUDABackend)(nil)

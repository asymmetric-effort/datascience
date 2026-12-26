//go:build cuda && cgo

package cuda

import (
	"math"
	"unsafe"

	"github.com/asymmetric-effort/datascience/lib/gpu"
)

// --- KernelBackend implementation for CUDABackend ---

func (c *CUDABackend) ReLU(a []float64) []float64 {
	return c.gpuUnaryOp(a, c.ctx.reluGPU)
}

func (c *CUDABackend) LeakyReLU(a []float64, alpha float64) []float64 {
	n := len(a)
	if n == 0 {
		return []float64{}
	}
	aBuf := c.ctx.gpuAlloc(n)
	rBuf := c.ctx.gpuAlloc(n)
	defer gpuFree(aBuf)
	defer gpuFree(rBuf)
	c.ctx.copyToGPU(aBuf, a)
	c.ctx.leakyReluGPU(aBuf, alpha, rBuf, n)
	result := make([]float64, n)
	c.ctx.copyFromGPU(result, rBuf)
	return result
}

func (c *CUDABackend) ELU(a []float64, alpha float64) []float64 {
	n := len(a)
	if n == 0 {
		return []float64{}
	}
	aBuf := c.ctx.gpuAlloc(n)
	rBuf := c.ctx.gpuAlloc(n)
	defer gpuFree(aBuf)
	defer gpuFree(rBuf)
	c.ctx.copyToGPU(aBuf, a)
	c.ctx.eluGPU(aBuf, alpha, rBuf, n)
	result := make([]float64, n)
	c.ctx.copyFromGPU(result, rBuf)
	return result
}

func (c *CUDABackend) GELU(a []float64) []float64 {
	return c.gpuUnaryOp(a, c.ctx.geluGPU)
}

func (c *CUDABackend) Swish(a []float64) []float64 {
	return c.gpuUnaryOp(a, c.ctx.swishGPU)
}

func (c *CUDABackend) Sigmoid(a []float64) []float64 {
	return c.gpuUnaryOp(a, c.ctx.sigmoidGPU)
}

func (c *CUDABackend) Tanh(a []float64) []float64 {
	return c.gpuUnaryOp(a, c.ctx.tanhGPU)
}

func (c *CUDABackend) Clamp(a []float64, min, max float64) []float64 {
	n := len(a)
	if n == 0 {
		return []float64{}
	}
	aBuf := c.ctx.gpuAlloc(n)
	rBuf := c.ctx.gpuAlloc(n)
	defer gpuFree(aBuf)
	defer gpuFree(rBuf)
	c.ctx.copyToGPU(aBuf, a)
	c.ctx.clampGPU(aBuf, min, max, rBuf, n)
	result := make([]float64, n)
	c.ctx.copyFromGPU(result, rBuf)
	return result
}

func (c *CUDABackend) ReLUGrad(x, grad []float64) []float64 {
	return c.gpuBinaryOp(x, grad, c.ctx.reluGradGPU)
}

func (c *CUDABackend) SigmoidGrad(out, grad []float64) []float64 {
	return c.gpuBinaryOp(out, grad, c.ctx.sigmoidGradGPU)
}

func (c *CUDABackend) TanhGrad(out, grad []float64) []float64 {
	return c.gpuBinaryOp(out, grad, c.ctx.tanhGradGPU)
}

func (c *CUDABackend) FusedMulAdd(a, b, cc []float64) []float64 {
	n := len(a)
	if n == 0 {
		return []float64{}
	}
	aBuf := c.ctx.gpuAlloc(n)
	bBuf := c.ctx.gpuAlloc(n)
	cBuf := c.ctx.gpuAlloc(n)
	rBuf := c.ctx.gpuAlloc(n)
	defer gpuFree(aBuf)
	defer gpuFree(bBuf)
	defer gpuFree(cBuf)
	defer gpuFree(rBuf)
	c.ctx.copyToGPU(aBuf, a)
	c.ctx.copyToGPU(bBuf, b)
	c.ctx.copyToGPU(cBuf, cc)
	c.ctx.fusedMulAddGPU(aBuf, bBuf, cBuf, rBuf, n)
	result := make([]float64, n)
	c.ctx.copyFromGPU(result, rBuf)
	return result
}

func (c *CUDABackend) Pow(a []float64, exp float64) []float64 {
	n := len(a)
	if n == 0 {
		return []float64{}
	}
	aBuf := c.ctx.gpuAlloc(n)
	rBuf := c.ctx.gpuAlloc(n)
	defer gpuFree(aBuf)
	defer gpuFree(rBuf)
	c.ctx.copyToGPU(aBuf, a)
	c.ctx.powGPU(aBuf, exp, rBuf, n)
	result := make([]float64, n)
	c.ctx.copyFromGPU(result, rBuf)
	return result
}

func (c *CUDABackend) Sign(a []float64) []float64 {
	return c.gpuUnaryOp(a, c.ctx.signGPU)
}

func (c *CUDABackend) Transpose(a []float64, rows, cols int) []float64 {
	// CPU fallback — transpose is memory-bound, not compute-bound
	r := make([]float64, len(a))
	for i := 0; i < rows; i++ {
		for j := 0; j < cols; j++ {
			r[j*rows+i] = a[i*cols+j]
		}
	}
	return r
}

func (c *CUDABackend) SumSquares(a []float64) float64 {
	n := len(a)
	if n == 0 {
		return 0
	}
	aBuf := c.ctx.gpuAlloc(n)
	rBuf := c.ctx.gpuAlloc(1)
	defer gpuFree(aBuf)
	defer gpuFree(rBuf)
	c.ctx.copyToGPU(aBuf, a)
	c.ctx.sumSquaresGPU(aBuf, rBuf, n)
	result := make([]float64, 1)
	c.ctx.copyFromGPU(result, rBuf)
	return result[0]
}

func (c *CUDABackend) Mean(a []float64) float64 {
	return c.Sum(a) / float64(len(a))
}

func (c *CUDABackend) Variance(a []float64) float64 {
	mean := c.Mean(a)
	var s float64
	for _, v := range a {
		d := v - mean
		s += d * d
	}
	return s / float64(len(a))
}

func (c *CUDABackend) L2Norm(a []float64) float64 {
	return math.Sqrt(c.SumSquares(a))
}

func (c *CUDABackend) Fill(size int, value float64) []float64 {
	r := make([]float64, size)
	for i := range r {
		r[i] = value
	}
	return r
}

func (c *CUDABackend) Arange(start, stop, step float64) []float64 {
	var r []float64
	for v := start; v < stop; v += step {
		r = append(r, v)
	}
	return r
}

func (c *CUDABackend) Threshold(a []float64, threshold, value float64) []float64 {
	n := len(a)
	if n == 0 {
		return []float64{}
	}
	aBuf := c.ctx.gpuAlloc(n)
	rBuf := c.ctx.gpuAlloc(n)
	defer gpuFree(aBuf)
	defer gpuFree(rBuf)
	c.ctx.copyToGPU(aBuf, a)
	c.ctx.thresholdGPU(aBuf, threshold, value, rBuf, n)
	result := make([]float64, n)
	c.ctx.copyFromGPU(result, rBuf)
	return result
}

var _ gpu.KernelBackend = (*CUDABackend)(nil)

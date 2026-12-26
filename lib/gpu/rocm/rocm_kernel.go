//go:build rocm && cgo

package rocm

import (
	"math"
	"unsafe"

	"github.com/asymmetric-effort/datascience/lib/gpu"
)

// --- KernelBackend implementation for ROCmBackend ---

func (r *ROCmBackend) ReLU(a []float64) []float64 {
	return r.gpuUnaryOp(a, r.ctx.reluGPU)
}

func (r *ROCmBackend) LeakyReLU(a []float64, alpha float64) []float64 {
	n := len(a)
	if n == 0 {
		return []float64{}
	}
	aBuf := r.ctx.gpuAlloc(n)
	rBuf := r.ctx.gpuAlloc(n)
	defer gpuFree(aBuf)
	defer gpuFree(rBuf)
	r.ctx.copyToGPU(aBuf, a)
	r.ctx.leakyReluGPU(aBuf, alpha, rBuf, n)
	result := make([]float64, n)
	r.ctx.copyFromGPU(result, rBuf)
	return result
}

func (r *ROCmBackend) ELU(a []float64, alpha float64) []float64 {
	n := len(a)
	if n == 0 {
		return []float64{}
	}
	aBuf := r.ctx.gpuAlloc(n)
	rBuf := r.ctx.gpuAlloc(n)
	defer gpuFree(aBuf)
	defer gpuFree(rBuf)
	r.ctx.copyToGPU(aBuf, a)
	r.ctx.eluGPU(aBuf, alpha, rBuf, n)
	result := make([]float64, n)
	r.ctx.copyFromGPU(result, rBuf)
	return result
}

func (r *ROCmBackend) GELU(a []float64) []float64 {
	return r.gpuUnaryOp(a, r.ctx.geluGPU)
}

func (r *ROCmBackend) Swish(a []float64) []float64 {
	return r.gpuUnaryOp(a, r.ctx.swishGPU)
}

func (r *ROCmBackend) Sigmoid(a []float64) []float64 {
	return r.gpuUnaryOp(a, r.ctx.sigmoidGPU)
}

func (r *ROCmBackend) Tanh(a []float64) []float64 {
	return r.gpuUnaryOp(a, r.ctx.tanhGPU)
}

func (r *ROCmBackend) Clamp(a []float64, min, max float64) []float64 {
	n := len(a)
	if n == 0 {
		return []float64{}
	}
	aBuf := r.ctx.gpuAlloc(n)
	rBuf := r.ctx.gpuAlloc(n)
	defer gpuFree(aBuf)
	defer gpuFree(rBuf)
	r.ctx.copyToGPU(aBuf, a)
	r.ctx.clampGPU(aBuf, min, max, rBuf, n)
	result := make([]float64, n)
	r.ctx.copyFromGPU(result, rBuf)
	return result
}

func (r *ROCmBackend) ReLUGrad(x, grad []float64) []float64 {
	return r.gpuBinaryOp(x, grad, r.ctx.reluGradGPU)
}

func (r *ROCmBackend) SigmoidGrad(out, grad []float64) []float64 {
	return r.gpuBinaryOp(out, grad, r.ctx.sigmoidGradGPU)
}

func (r *ROCmBackend) TanhGrad(out, grad []float64) []float64 {
	return r.gpuBinaryOp(out, grad, r.ctx.tanhGradGPU)
}

func (r *ROCmBackend) FusedMulAdd(a, b, c []float64) []float64 {
	n := len(a)
	if n == 0 {
		return []float64{}
	}
	aBuf := r.ctx.gpuAlloc(n)
	bBuf := r.ctx.gpuAlloc(n)
	cBuf := r.ctx.gpuAlloc(n)
	rBuf := r.ctx.gpuAlloc(n)
	defer gpuFree(aBuf)
	defer gpuFree(bBuf)
	defer gpuFree(cBuf)
	defer gpuFree(rBuf)
	r.ctx.copyToGPU(aBuf, a)
	r.ctx.copyToGPU(bBuf, b)
	r.ctx.copyToGPU(cBuf, c)
	r.ctx.fusedMulAddGPU(aBuf, bBuf, cBuf, rBuf, n)
	result := make([]float64, n)
	r.ctx.copyFromGPU(result, rBuf)
	return result
}

func (r *ROCmBackend) Pow(a []float64, exp float64) []float64 {
	n := len(a)
	if n == 0 {
		return []float64{}
	}
	aBuf := r.ctx.gpuAlloc(n)
	rBuf := r.ctx.gpuAlloc(n)
	defer gpuFree(aBuf)
	defer gpuFree(rBuf)
	r.ctx.copyToGPU(aBuf, a)
	r.ctx.powGPU(aBuf, exp, rBuf, n)
	result := make([]float64, n)
	r.ctx.copyFromGPU(result, rBuf)
	return result
}

func (r *ROCmBackend) Sign(a []float64) []float64 {
	return r.gpuUnaryOp(a, r.ctx.signGPU)
}

func (r *ROCmBackend) Transpose(a []float64, rows, cols int) []float64 {
	// CPU fallback — transpose is memory-bound, not compute-bound
	result := make([]float64, len(a))
	for i := 0; i < rows; i++ {
		for j := 0; j < cols; j++ {
			result[j*rows+i] = a[i*cols+j]
		}
	}
	return result
}

func (r *ROCmBackend) SumSquares(a []float64) float64 {
	n := len(a)
	if n == 0 {
		return 0
	}
	aBuf := r.ctx.gpuAlloc(n)
	rBuf := r.ctx.gpuAlloc(1)
	defer gpuFree(aBuf)
	defer gpuFree(rBuf)
	r.ctx.copyToGPU(aBuf, a)
	r.ctx.sumSquaresGPU(aBuf, rBuf, n)
	result := make([]float64, 1)
	r.ctx.copyFromGPU(result, rBuf)
	return result[0]
}

func (r *ROCmBackend) Mean(a []float64) float64 {
	return r.Sum(a) / float64(len(a))
}

func (r *ROCmBackend) Variance(a []float64) float64 {
	mean := r.Mean(a)
	var s float64
	for _, v := range a {
		d := v - mean
		s += d * d
	}
	return s / float64(len(a))
}

func (r *ROCmBackend) L2Norm(a []float64) float64 {
	return math.Sqrt(r.SumSquares(a))
}

func (r *ROCmBackend) Fill(size int, value float64) []float64 {
	result := make([]float64, size)
	for i := range result {
		result[i] = value
	}
	return result
}

func (r *ROCmBackend) Arange(start, stop, step float64) []float64 {
	var result []float64
	for v := start; v < stop; v += step {
		result = append(result, v)
	}
	return result
}

func (r *ROCmBackend) Threshold(a []float64, threshold, value float64) []float64 {
	n := len(a)
	if n == 0 {
		return []float64{}
	}
	aBuf := r.ctx.gpuAlloc(n)
	rBuf := r.ctx.gpuAlloc(n)
	defer gpuFree(aBuf)
	defer gpuFree(rBuf)
	r.ctx.copyToGPU(aBuf, a)
	r.ctx.thresholdGPU(aBuf, threshold, value, rBuf, n)
	result := make([]float64, n)
	r.ctx.copyFromGPU(result, rBuf)
	return result
}

var _ gpu.KernelBackend = (*ROCmBackend)(nil)

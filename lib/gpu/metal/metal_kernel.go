//go:build metal && darwin && cgo

package metal

import (
	"math"

	"github.com/asymmetric-effort/datascience/lib/gpu"
)

// --- KernelBackend implementation for MetalBackend ---

func (m *MetalBackend) ReLU(a []float64) []float64 {
	if !m.useGPU(len(a), never) {
		return m.cpu.ReLU(a)
	}
	return m.gpuUnaryOp(a, m.ctx.reluGPU)
}

func (m *MetalBackend) LeakyReLU(a []float64, alpha float64) []float64 {
	if !m.useGPU(len(a), never) {
		return m.cpu.LeakyReLU(a, alpha)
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
	m.ctx.leakyReluGPU(aBuf, float32(alpha), rBuf, n)
	r32 := make([]float32, n)
	m.ctx.copyFromGPU(r32, rBuf)
	return float32ToFloat64(r32)
}

func (m *MetalBackend) ELU(a []float64, alpha float64) []float64 {
	if !m.useGPU(len(a), minELU) {
		return m.cpu.ELU(a, alpha)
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
	m.ctx.eluGPU(aBuf, float32(alpha), rBuf, n)
	r32 := make([]float32, n)
	m.ctx.copyFromGPU(r32, rBuf)
	return float32ToFloat64(r32)
}

func (m *MetalBackend) GELU(a []float64) []float64 {
	if !m.useGPU(len(a), minGELU) {
		return m.cpu.GELU(a)
	}
	return m.gpuUnaryOp(a, m.ctx.geluGPU)
}

func (m *MetalBackend) Swish(a []float64) []float64 {
	if !m.useGPU(len(a), minSwish) {
		return m.cpu.Swish(a)
	}
	return m.gpuUnaryOp(a, m.ctx.swishGPU)
}

func (m *MetalBackend) Sigmoid(a []float64) []float64 {
	if !m.useGPU(len(a), minSigmoid) {
		return m.cpu.Sigmoid(a)
	}
	return m.gpuUnaryOp(a, m.ctx.sigmoidGPU)
}

func (m *MetalBackend) Tanh(a []float64) []float64 {
	if !m.useGPU(len(a), minTanh) {
		return m.cpu.Tanh(a)
	}
	return m.gpuUnaryOp(a, m.ctx.tanhGPU)
}

func (m *MetalBackend) Clamp(a []float64, min, max float64) []float64 {
	if !m.useGPU(len(a), minClamp) {
		return m.cpu.Clamp(a, min, max)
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
	m.ctx.clampGPU(aBuf, float32(min), float32(max), rBuf, n)
	r32 := make([]float32, n)
	m.ctx.copyFromGPU(r32, rBuf)
	return float32ToFloat64(r32)
}

func (m *MetalBackend) ReLUGrad(x, grad []float64) []float64 {
	if !m.useGPU(len(x), never) {
		return m.cpu.ReLUGrad(x, grad)
	}
	return m.gpuBinaryOp(x, grad, m.ctx.reluGradGPU)
}

func (m *MetalBackend) SigmoidGrad(out, grad []float64) []float64 {
	if !m.useGPU(len(out), never) {
		return m.cpu.SigmoidGrad(out, grad)
	}
	return m.gpuBinaryOp(out, grad, m.ctx.sigmoidGradGPU)
}

func (m *MetalBackend) TanhGrad(out, grad []float64) []float64 {
	if !m.useGPU(len(out), never) {
		return m.cpu.TanhGrad(out, grad)
	}
	return m.gpuBinaryOp(out, grad, m.ctx.tanhGradGPU)
}

func (m *MetalBackend) FusedMulAdd(a, b, c []float64) []float64 {
	if !m.useGPU(len(a), never) {
		return m.cpu.FusedMulAdd(a, b, c)
	}
	n := len(a)
	if n == 0 {
		return []float64{}
	}
	a32 := float64ToFloat32(a)
	b32 := float64ToFloat32(b)
	c32 := float64ToFloat32(c)
	aBuf := m.ctx.gpuAlloc(n)
	bBuf := m.ctx.gpuAlloc(n)
	cBuf := m.ctx.gpuAlloc(n)
	rBuf := m.ctx.gpuAlloc(n)
	defer gpuFree(aBuf)
	defer gpuFree(bBuf)
	defer gpuFree(cBuf)
	defer gpuFree(rBuf)
	m.ctx.copyToGPU(aBuf, a32)
	m.ctx.copyToGPU(bBuf, b32)
	m.ctx.copyToGPU(cBuf, c32)
	m.ctx.fusedMulAddGPU(aBuf, bBuf, cBuf, rBuf, n)
	r32 := make([]float32, n)
	m.ctx.copyFromGPU(r32, rBuf)
	return float32ToFloat64(r32)
}

func (m *MetalBackend) Pow(a []float64, exp float64) []float64 {
	if !m.useGPU(len(a), minPow) {
		return m.cpu.Pow(a, exp)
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
	m.ctx.powGPU(aBuf, float32(exp), rBuf, n)
	r32 := make([]float32, n)
	m.ctx.copyFromGPU(r32, rBuf)
	return float32ToFloat64(r32)
}

func (m *MetalBackend) Sign(a []float64) []float64 {
	if !m.useGPU(len(a), never) {
		return m.cpu.Sign(a)
	}
	return m.gpuUnaryOp(a, m.ctx.signGPU)
}

func (m *MetalBackend) Transpose(a []float64, rows, cols int) []float64 {
	// CPU fallback — transpose is memory-bound, not compute-bound
	r := make([]float64, len(a))
	for i := 0; i < rows; i++ {
		for j := 0; j < cols; j++ {
			r[j*rows+i] = a[i*cols+j]
		}
	}
	return r
}

func (m *MetalBackend) SumSquares(a []float64) float64 {
	if !m.useGPU(len(a), never) {
		return m.cpu.SumSquares(a)
	}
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
	m.ctx.sumSquaresGPU(aBuf, rBuf, n)
	r32 := make([]float32, 1)
	m.ctx.copyFromGPU(r32, rBuf)
	return float64(r32[0])
}

func (m *MetalBackend) Mean(a []float64) float64 {
	return m.Sum(a) / float64(len(a))
}

func (m *MetalBackend) Variance(a []float64) float64 {
	mean := m.Mean(a)
	var s float64
	for _, v := range a {
		d := v - mean
		s += d * d
	}
	return s / float64(len(a))
}

func (m *MetalBackend) L2Norm(a []float64) float64 {
	return math.Sqrt(m.SumSquares(a))
}

func (m *MetalBackend) Fill(size int, value float64) []float64 {
	r := make([]float64, size)
	for i := range r {
		r[i] = value
	}
	return r
}

func (m *MetalBackend) Arange(start, stop, step float64) []float64 {
	var r []float64
	for v := start; v < stop; v += step {
		r = append(r, v)
	}
	return r
}

func (m *MetalBackend) Threshold(a []float64, threshold, value float64) []float64 {
	if !m.useGPU(len(a), never) {
		return m.cpu.Threshold(a, threshold, value)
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
	m.ctx.thresholdGPU(aBuf, float32(threshold), float32(value), rBuf, n)
	r32 := make([]float32, n)
	m.ctx.copyFromGPU(r32, rBuf)
	return float32ToFloat64(r32)
}

var _ gpu.KernelBackend = (*MetalBackend)(nil)

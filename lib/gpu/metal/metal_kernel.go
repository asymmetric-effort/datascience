//go:build metal && darwin && cgo

package metal

import (
	"github.com/asymmetric-effort/datascience/lib/gpu"
)

// --- KernelBackend implementation for MetalBackend ---

// ReLU returns max(0, x) for each element via GPU compute kernel.
func (m *MetalBackend) ReLU(a []float64) []float64 {
	return m.gpuUnaryOp(a, m.ctx.reluGPU)
}

// Sigmoid returns 1/(1+exp(-x)) for each element via GPU compute kernel.
func (m *MetalBackend) Sigmoid(a []float64) []float64 {
	return m.gpuUnaryOp(a, m.ctx.sigmoidGPU)
}

// Tanh returns tanh(x) for each element via GPU compute kernel.
func (m *MetalBackend) Tanh(a []float64) []float64 {
	return m.gpuUnaryOp(a, m.ctx.tanhGPU)
}

// Clamp clamps each element to [min, max] via GPU compute kernel.
func (m *MetalBackend) Clamp(a []float64, min, max float64) []float64 {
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

// FusedMulAdd computes a * b + c element-wise via GPU compute kernel.
func (m *MetalBackend) FusedMulAdd(a, b, c []float64) []float64 {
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

// SumSquares returns sum(x*x) via GPU reduction.
func (m *MetalBackend) SumSquares(a []float64) float64 {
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

// Mean returns the arithmetic mean via GPU operations.
func (m *MetalBackend) Mean(a []float64) float64 {
	return m.Sum(a) / float64(len(a))
}

// Variance returns the population variance.
func (m *MetalBackend) Variance(a []float64) float64 {
	mean := m.Mean(a)
	// Compute (a - mean)^2 sum on CPU (reduction chain not worth GPU dispatch)
	var s float64
	for _, v := range a {
		d := v - mean
		s += d * d
	}
	return s / float64(len(a))
}

// clampGPU wrapper needs to match the unary dispatch signature — handled above.
// fusedMulAddGPU wrapper needs triple-input — handled above.
// sumSquaresGPU wrapper needs reduction — handled above.

var _ gpu.KernelBackend = (*MetalBackend)(nil)

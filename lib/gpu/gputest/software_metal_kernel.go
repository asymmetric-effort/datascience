package gputest

import (
	"math"

	"github.com/asymmetric-effort/datascience/lib/gpu"
)

// --- KernelBackend implementation for SoftwareMetalBackend ---
// All operations computed in float32 internally, matching real Metal hardware.

// ReLU returns max(0, x) for each element in float32.
func (s *SoftwareMetalBackend) ReLU(a []float64) []float64 {
	a32 := f64to32(a)
	r32 := make([]float32, len(a))
	for i, v := range a32 {
		if v > 0 {
			r32[i] = v
		}
	}
	return f32to64(r32)
}

// Sigmoid returns 1/(1+exp(-x)) for each element in float32.
func (s *SoftwareMetalBackend) Sigmoid(a []float64) []float64 {
	a32 := f64to32(a)
	r32 := make([]float32, len(a))
	for i, v := range a32 {
		r32[i] = float32(1.0 / (1.0 + math.Exp(float64(-v))))
	}
	return f32to64(r32)
}

// Tanh returns the hyperbolic tangent of each element in float32.
func (s *SoftwareMetalBackend) Tanh(a []float64) []float64 {
	a32 := f64to32(a)
	r32 := make([]float32, len(a))
	for i, v := range a32 {
		r32[i] = float32(math.Tanh(float64(v)))
	}
	return f32to64(r32)
}

// Clamp clamps each element to [min, max] in float32.
func (s *SoftwareMetalBackend) Clamp(a []float64, min, max float64) []float64 {
	a32 := f64to32(a)
	min32 := float32(min)
	max32 := float32(max)
	r32 := make([]float32, len(a))
	for i, v := range a32 {
		if v < min32 {
			r32[i] = min32
		} else if v > max32 {
			r32[i] = max32
		} else {
			r32[i] = v
		}
	}
	return f32to64(r32)
}

// FusedMulAdd computes a * b + c element-wise in float32.
func (s *SoftwareMetalBackend) FusedMulAdd(a, b, c []float64) []float64 {
	a32, b32, c32 := f64to32(a), f64to32(b), f64to32(c)
	r32 := make([]float32, len(a))
	for i := range a32 {
		r32[i] = a32[i]*b32[i] + c32[i]
	}
	return f32to64(r32)
}

// SumSquares returns the sum of x*x in float32 accumulation.
func (s *SoftwareMetalBackend) SumSquares(a []float64) float64 {
	a32 := f64to32(a)
	var sum float32
	for _, v := range a32 {
		sum += v * v
	}
	return float64(sum)
}

// Mean returns the arithmetic mean in float32.
func (s *SoftwareMetalBackend) Mean(a []float64) float64 {
	a32 := f64to32(a)
	var sum float32
	for _, v := range a32 {
		sum += v
	}
	return float64(sum / float32(len(a32)))
}

// Variance returns the population variance in float32.
func (s *SoftwareMetalBackend) Variance(a []float64) float64 {
	a32 := f64to32(a)
	var sum float32
	for _, v := range a32 {
		sum += v
	}
	mean := sum / float32(len(a32))
	var varSum float32
	for _, v := range a32 {
		d := v - mean
		varSum += d * d
	}
	return float64(varSum / float32(len(a32)))
}

var _ gpu.KernelBackend = (*SoftwareMetalBackend)(nil)

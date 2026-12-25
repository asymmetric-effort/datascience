package gputest

import (
	"math"

	"github.com/asymmetric-effort/datascience/lib/gpu"
)

// --- KernelBackend implementation for SoftwareCUDABackend ---
// All operations in float64, matching NVIDIA CUDA native double precision.

// ReLU returns max(0, x) for each element.
func (c *SoftwareCUDABackend) ReLU(a []float64) []float64 {
	r := make([]float64, len(a))
	for i, v := range a {
		if v > 0 {
			r[i] = v
		}
	}
	return r
}

// Sigmoid returns 1/(1+exp(-x)) for each element.
func (c *SoftwareCUDABackend) Sigmoid(a []float64) []float64 {
	r := make([]float64, len(a))
	for i, v := range a {
		r[i] = 1.0 / (1.0 + math.Exp(-v))
	}
	return r
}

// Tanh returns the hyperbolic tangent of each element.
func (c *SoftwareCUDABackend) Tanh(a []float64) []float64 {
	r := make([]float64, len(a))
	for i, v := range a {
		r[i] = math.Tanh(v)
	}
	return r
}

// Clamp clamps each element to [min, max].
func (c *SoftwareCUDABackend) Clamp(a []float64, min, max float64) []float64 {
	r := make([]float64, len(a))
	for i, v := range a {
		if v < min {
			r[i] = min
		} else if v > max {
			r[i] = max
		} else {
			r[i] = v
		}
	}
	return r
}

// FusedMulAdd computes a * b + c element-wise.
func (c *SoftwareCUDABackend) FusedMulAdd(a, b, cv []float64) []float64 {
	r := make([]float64, len(a))
	for i := range a {
		r[i] = a[i]*b[i] + cv[i]
	}
	return r
}

// SumSquares returns the sum of x*x for each element.
func (c *SoftwareCUDABackend) SumSquares(a []float64) float64 {
	var s float64
	for _, v := range a {
		s += v * v
	}
	return s
}

// Mean returns the arithmetic mean of all elements.
func (c *SoftwareCUDABackend) Mean(a []float64) float64 {
	return c.Sum(a) / float64(len(a))
}

// Variance returns the population variance of all elements.
func (c *SoftwareCUDABackend) Variance(a []float64) float64 {
	mean := c.Mean(a)
	var s float64
	for _, v := range a {
		d := v - mean
		s += d * d
	}
	return s / float64(len(a))
}

var _ gpu.KernelBackend = (*SoftwareCUDABackend)(nil)

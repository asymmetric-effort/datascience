package gpu

import "math"

// --- KernelBackend implementation for CPUBackend ---

// ReLU returns max(0, x) for each element.
func (c *CPUBackend) ReLU(a []float64) []float64 {
	r := make([]float64, len(a))
	for i, v := range a {
		if v > 0 {
			r[i] = v
		}
	}
	return r
}

// Sigmoid returns 1/(1+exp(-x)) for each element.
func (c *CPUBackend) Sigmoid(a []float64) []float64 {
	r := make([]float64, len(a))
	for i, v := range a {
		r[i] = 1.0 / (1.0 + math.Exp(-v))
	}
	return r
}

// Tanh returns the hyperbolic tangent of each element.
func (c *CPUBackend) Tanh(a []float64) []float64 {
	r := make([]float64, len(a))
	for i, v := range a {
		r[i] = math.Tanh(v)
	}
	return r
}

// Clamp clamps each element to the range [min, max].
func (c *CPUBackend) Clamp(a []float64, min, max float64) []float64 {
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
func (c *CPUBackend) FusedMulAdd(a, b, cv []float64) []float64 {
	r := make([]float64, len(a))
	for i := range a {
		r[i] = a[i]*b[i] + cv[i]
	}
	return r
}

// SumSquares returns the sum of x*x for each element.
func (c *CPUBackend) SumSquares(a []float64) float64 {
	var s float64
	for _, v := range a {
		s += v * v
	}
	return s
}

// Mean returns the arithmetic mean of all elements.
func (c *CPUBackend) Mean(a []float64) float64 {
	return c.Sum(a) / float64(len(a))
}

// Variance returns the population variance of all elements.
func (c *CPUBackend) Variance(a []float64) float64 {
	mean := c.Mean(a)
	var s float64
	for _, v := range a {
		d := v - mean
		s += d * d
	}
	return s / float64(len(a))
}

var _ KernelBackend = (*CPUBackend)(nil)

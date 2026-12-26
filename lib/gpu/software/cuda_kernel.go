package software

import (
	"math"

	"github.com/asymmetric-effort/datascience/lib/gpu"
)

// --- KernelBackend implementation for CUDABackend ---
// All operations in float64, matching NVIDIA CUDA native double precision.

func (c *CUDABackend) ReLU(a []float64) []float64 {
	r := make([]float64, len(a))
	for i, v := range a {
		if v > 0 {
			r[i] = v
		}
	}
	return r
}

func (c *CUDABackend) LeakyReLU(a []float64, alpha float64) []float64 {
	r := make([]float64, len(a))
	for i, v := range a {
		if v > 0 {
			r[i] = v
		} else {
			r[i] = alpha * v
		}
	}
	return r
}

func (c *CUDABackend) ELU(a []float64, alpha float64) []float64 {
	r := make([]float64, len(a))
	for i, v := range a {
		if v > 0 {
			r[i] = v
		} else {
			r[i] = alpha * (math.Exp(v) - 1)
		}
	}
	return r
}

func (c *CUDABackend) GELU(a []float64) []float64 {
	k := math.Sqrt(2.0 / math.Pi)
	r := make([]float64, len(a))
	for i, x := range a {
		r[i] = 0.5 * x * (1 + math.Tanh(k*(x+0.044715*x*x*x)))
	}
	return r
}

func (c *CUDABackend) Swish(a []float64) []float64 {
	r := make([]float64, len(a))
	for i, x := range a {
		r[i] = x / (1.0 + math.Exp(-x))
	}
	return r
}

func (c *CUDABackend) Sigmoid(a []float64) []float64 {
	r := make([]float64, len(a))
	for i, v := range a {
		r[i] = 1.0 / (1.0 + math.Exp(-v))
	}
	return r
}

func (c *CUDABackend) Tanh(a []float64) []float64 {
	r := make([]float64, len(a))
	for i, v := range a {
		r[i] = math.Tanh(v)
	}
	return r
}

func (c *CUDABackend) Clamp(a []float64, min, max float64) []float64 {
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

func (c *CUDABackend) ReLUGrad(x, grad []float64) []float64 {
	r := make([]float64, len(x))
	for i, v := range x {
		if v > 0 {
			r[i] = grad[i]
		}
	}
	return r
}

func (c *CUDABackend) SigmoidGrad(out, grad []float64) []float64 {
	r := make([]float64, len(out))
	for i, o := range out {
		r[i] = grad[i] * o * (1 - o)
	}
	return r
}

func (c *CUDABackend) TanhGrad(out, grad []float64) []float64 {
	r := make([]float64, len(out))
	for i, o := range out {
		r[i] = grad[i] * (1 - o*o)
	}
	return r
}

func (c *CUDABackend) FusedMulAdd(a, b, cv []float64) []float64 {
	r := make([]float64, len(a))
	for i := range a {
		r[i] = a[i]*b[i] + cv[i]
	}
	return r
}

func (c *CUDABackend) Pow(a []float64, exp float64) []float64 {
	r := make([]float64, len(a))
	for i, v := range a {
		r[i] = math.Pow(v, exp)
	}
	return r
}

func (c *CUDABackend) Sign(a []float64) []float64 {
	r := make([]float64, len(a))
	for i, v := range a {
		if v > 0 {
			r[i] = 1
		} else if v < 0 {
			r[i] = -1
		}
	}
	return r
}

func (c *CUDABackend) Transpose(a []float64, rows, cols int) []float64 {
	r := make([]float64, len(a))
	for i := 0; i < rows; i++ {
		for j := 0; j < cols; j++ {
			r[j*rows+i] = a[i*cols+j]
		}
	}
	return r
}

func (c *CUDABackend) SumSquares(a []float64) float64 {
	var s float64
	for _, v := range a {
		s += v * v
	}
	return s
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
	r := make([]float64, len(a))
	for i, v := range a {
		if v > threshold {
			r[i] = v
		} else {
			r[i] = value
		}
	}
	return r
}

var _ gpu.KernelBackend = (*CUDABackend)(nil)

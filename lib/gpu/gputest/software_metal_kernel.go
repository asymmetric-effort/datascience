package gputest

import (
	"math"

	"github.com/asymmetric-effort/datascience/lib/gpu"
)

// --- KernelBackend implementation for SoftwareMetalBackend ---
// All operations computed in float32 internally, matching real Metal hardware.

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

func (s *SoftwareMetalBackend) LeakyReLU(a []float64, alpha float64) []float64 {
	a32 := f64to32(a)
	alpha32 := float32(alpha)
	r32 := make([]float32, len(a))
	for i, v := range a32 {
		if v > 0 {
			r32[i] = v
		} else {
			r32[i] = alpha32 * v
		}
	}
	return f32to64(r32)
}

func (s *SoftwareMetalBackend) ELU(a []float64, alpha float64) []float64 {
	a32 := f64to32(a)
	alpha32 := float32(alpha)
	r32 := make([]float32, len(a))
	for i, v := range a32 {
		if v > 0 {
			r32[i] = v
		} else {
			r32[i] = alpha32 * (float32(math.Exp(float64(v))) - 1)
		}
	}
	return f32to64(r32)
}

func (s *SoftwareMetalBackend) GELU(a []float64) []float64 {
	a32 := f64to32(a)
	k := float32(math.Sqrt(2.0 / math.Pi))
	r32 := make([]float32, len(a))
	for i, x := range a32 {
		r32[i] = 0.5 * x * (1 + float32(math.Tanh(float64(k*(x+0.044715*x*x*x)))))
	}
	return f32to64(r32)
}

func (s *SoftwareMetalBackend) Swish(a []float64) []float64 {
	a32 := f64to32(a)
	r32 := make([]float32, len(a))
	for i, x := range a32 {
		r32[i] = x / (1.0 + float32(math.Exp(float64(-x))))
	}
	return f32to64(r32)
}

func (s *SoftwareMetalBackend) Sigmoid(a []float64) []float64 {
	a32 := f64to32(a)
	r32 := make([]float32, len(a))
	for i, v := range a32 {
		r32[i] = float32(1.0 / (1.0 + math.Exp(float64(-v))))
	}
	return f32to64(r32)
}

func (s *SoftwareMetalBackend) Tanh(a []float64) []float64 {
	a32 := f64to32(a)
	r32 := make([]float32, len(a))
	for i, v := range a32 {
		r32[i] = float32(math.Tanh(float64(v)))
	}
	return f32to64(r32)
}

func (s *SoftwareMetalBackend) Clamp(a []float64, min, max float64) []float64 {
	a32 := f64to32(a)
	min32, max32 := float32(min), float32(max)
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

func (s *SoftwareMetalBackend) ReLUGrad(x, grad []float64) []float64 {
	x32 := f64to32(x)
	g32 := f64to32(grad)
	r32 := make([]float32, len(x))
	for i, v := range x32 {
		if v > 0 {
			r32[i] = g32[i]
		}
	}
	return f32to64(r32)
}

func (s *SoftwareMetalBackend) SigmoidGrad(out, grad []float64) []float64 {
	o32 := f64to32(out)
	g32 := f64to32(grad)
	r32 := make([]float32, len(out))
	for i, o := range o32 {
		r32[i] = g32[i] * o * (1 - o)
	}
	return f32to64(r32)
}

func (s *SoftwareMetalBackend) TanhGrad(out, grad []float64) []float64 {
	o32 := f64to32(out)
	g32 := f64to32(grad)
	r32 := make([]float32, len(out))
	for i, o := range o32 {
		r32[i] = g32[i] * (1 - o*o)
	}
	return f32to64(r32)
}

func (s *SoftwareMetalBackend) FusedMulAdd(a, b, c []float64) []float64 {
	a32, b32, c32 := f64to32(a), f64to32(b), f64to32(c)
	r32 := make([]float32, len(a))
	for i := range a32 {
		r32[i] = a32[i]*b32[i] + c32[i]
	}
	return f32to64(r32)
}

func (s *SoftwareMetalBackend) Pow(a []float64, exp float64) []float64 {
	a32 := f64to32(a)
	r32 := make([]float32, len(a))
	for i, v := range a32 {
		r32[i] = float32(math.Pow(float64(v), exp))
	}
	return f32to64(r32)
}

func (s *SoftwareMetalBackend) Sign(a []float64) []float64 {
	a32 := f64to32(a)
	r32 := make([]float32, len(a))
	for i, v := range a32 {
		if v > 0 {
			r32[i] = 1
		} else if v < 0 {
			r32[i] = -1
		}
	}
	return f32to64(r32)
}

func (s *SoftwareMetalBackend) Transpose(a []float64, rows, cols int) []float64 {
	a32 := f64to32(a)
	r32 := make([]float32, len(a))
	for i := 0; i < rows; i++ {
		for j := 0; j < cols; j++ {
			r32[j*rows+i] = a32[i*cols+j]
		}
	}
	return f32to64(r32)
}

func (s *SoftwareMetalBackend) SumSquares(a []float64) float64 {
	a32 := f64to32(a)
	var sum float32
	for _, v := range a32 {
		sum += v * v
	}
	return float64(sum)
}

func (s *SoftwareMetalBackend) Mean(a []float64) float64 {
	a32 := f64to32(a)
	var sum float32
	for _, v := range a32 {
		sum += v
	}
	return float64(sum / float32(len(a32)))
}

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

func (s *SoftwareMetalBackend) L2Norm(a []float64) float64 {
	return math.Sqrt(s.SumSquares(a))
}

func (s *SoftwareMetalBackend) Fill(size int, value float64) []float64 {
	v32 := float32(value)
	r32 := make([]float32, size)
	for i := range r32 {
		r32[i] = v32
	}
	return f32to64(r32)
}

func (s *SoftwareMetalBackend) Arange(start, stop, step float64) []float64 {
	s32 := float32(start)
	stop32 := float32(stop)
	step32 := float32(step)
	var r32 []float32
	for v := s32; v < stop32; v += step32 {
		r32 = append(r32, v)
	}
	return f32to64(r32)
}

func (s *SoftwareMetalBackend) Threshold(a []float64, threshold, value float64) []float64 {
	a32 := f64to32(a)
	t32, v32 := float32(threshold), float32(value)
	r32 := make([]float32, len(a))
	for i, x := range a32 {
		if x > t32 {
			r32[i] = x
		} else {
			r32[i] = v32
		}
	}
	return f32to64(r32)
}

var _ gpu.KernelBackend = (*SoftwareMetalBackend)(nil)

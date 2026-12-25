//go:build unit

package gputest

import (
	"testing"

	"github.com/asymmetric-effort/datascience/lib/gpu"
)

// --- ROCm kernel tests: verify delegation to CUDA backend ---

func TestROCmKernel_ExactMatchesCUDA(t *testing.T) {
	rocm := NewSoftwareROCmBackend()
	cuda := NewSoftwareCUDABackend()

	inputs := []float64{-3, -1, 0, 1, 3}

	t.Run("ReLU", func(t *testing.T) {
		rocmR := rocm.ReLU(inputs)
		cudaR := cuda.ReLU(inputs)
		for i := range rocmR {
			if rocmR[i] != cudaR[i] {
				t.Errorf("[%d]: rocm=%v cuda=%v", i, rocmR[i], cudaR[i])
			}
		}
	})

	t.Run("Sigmoid", func(t *testing.T) {
		rocmR := rocm.Sigmoid(inputs)
		cudaR := cuda.Sigmoid(inputs)
		for i := range rocmR {
			if rocmR[i] != cudaR[i] {
				t.Errorf("[%d]: rocm=%v cuda=%v", i, rocmR[i], cudaR[i])
			}
		}
	})

	t.Run("Tanh", func(t *testing.T) {
		rocmR := rocm.Tanh(inputs)
		cudaR := cuda.Tanh(inputs)
		for i := range rocmR {
			if rocmR[i] != cudaR[i] {
				t.Errorf("[%d]: rocm=%v cuda=%v", i, rocmR[i], cudaR[i])
			}
		}
	})

	t.Run("Clamp", func(t *testing.T) {
		rocmR := rocm.Clamp(inputs, -1, 1)
		cudaR := cuda.Clamp(inputs, -1, 1)
		for i := range rocmR {
			if rocmR[i] != cudaR[i] {
				t.Errorf("[%d]: rocm=%v cuda=%v", i, rocmR[i], cudaR[i])
			}
		}
	})

	t.Run("FusedMulAdd", func(t *testing.T) {
		a := []float64{1, 2, 3}
		b := []float64{4, 5, 6}
		c := []float64{7, 8, 9}
		rocmR := rocm.FusedMulAdd(a, b, c)
		cudaR := cuda.FusedMulAdd(a, b, c)
		for i := range rocmR {
			if rocmR[i] != cudaR[i] {
				t.Errorf("[%d]: rocm=%v cuda=%v", i, rocmR[i], cudaR[i])
			}
		}
	})

	t.Run("SumSquares", func(t *testing.T) {
		data := []float64{1, 2, 3, 4, 5}
		if rocm.SumSquares(data) != cuda.SumSquares(data) {
			t.Errorf("rocm=%v cuda=%v", rocm.SumSquares(data), cuda.SumSquares(data))
		}
	})

	t.Run("Mean", func(t *testing.T) {
		data := []float64{1, 2, 3, 4, 5}
		if rocm.Mean(data) != cuda.Mean(data) {
			t.Errorf("rocm=%v cuda=%v", rocm.Mean(data), cuda.Mean(data))
		}
	})

	t.Run("Variance", func(t *testing.T) {
		data := []float64{1, 2, 3, 4, 5}
		if rocm.Variance(data) != cuda.Variance(data) {
			t.Errorf("rocm=%v cuda=%v", rocm.Variance(data), cuda.Variance(data))
		}
	})
}

// --- ROCm also matches CPU exactly (both float64) ---

func TestROCmKernel_ExactMatchesCPU(t *testing.T) {
	rocm := NewSoftwareROCmBackend()
	cpu := gpu.NewCPUBackend()

	data := []float64{1.123456789012345, 2.234567890123456, 3.345678901234567}
	if rocm.Mean(data) != cpu.Mean(data) {
		t.Errorf("mean: rocm=%v cpu=%v", rocm.Mean(data), cpu.Mean(data))
	}
	if rocm.Variance(data) != cpu.Variance(data) {
		t.Errorf("variance: rocm=%v cpu=%v", rocm.Variance(data), cpu.Variance(data))
	}
}

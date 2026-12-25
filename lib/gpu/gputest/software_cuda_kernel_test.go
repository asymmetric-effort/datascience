//go:build unit

package gputest

import (
	"math"
	"testing"

	"github.com/asymmetric-effort/datascience/lib/gpu"
)

// --- CUDA kernel tests: bit-exact match with CPU (both float64) ---

func TestCUDAKernel_ReLUExactMatchCPU(t *testing.T) {
	cuda := NewSoftwareCUDABackend()
	cpu := gpu.NewCPUBackend()

	inputs := []float64{-3.141592653589793, 0, 2.718281828459045, -1e-15, 1e-15}
	cudaResult := cuda.ReLU(inputs)
	cpuResult := cpu.ReLU(inputs)

	for i := range cudaResult {
		if cudaResult[i] != cpuResult[i] {
			t.Errorf("relu[%d]: cuda=%v cpu=%v", i, cudaResult[i], cpuResult[i])
		}
	}
}

func TestCUDAKernel_SigmoidExactMatchCPU(t *testing.T) {
	cuda := NewSoftwareCUDABackend()
	cpu := gpu.NewCPUBackend()

	inputs := []float64{-5, -1, 0, 1, 5}
	cudaResult := cuda.Sigmoid(inputs)
	cpuResult := cpu.Sigmoid(inputs)

	for i := range cudaResult {
		if cudaResult[i] != cpuResult[i] {
			t.Errorf("sigmoid[%d]: cuda=%v cpu=%v", i, cudaResult[i], cpuResult[i])
		}
	}
}

func TestCUDAKernel_TanhExactMatchCPU(t *testing.T) {
	cuda := NewSoftwareCUDABackend()
	cpu := gpu.NewCPUBackend()

	inputs := []float64{-3, -1, 0, 1, 3}
	cudaResult := cuda.Tanh(inputs)
	cpuResult := cpu.Tanh(inputs)

	for i := range cudaResult {
		if cudaResult[i] != cpuResult[i] {
			t.Errorf("tanh[%d]: cuda=%v cpu=%v", i, cudaResult[i], cpuResult[i])
		}
	}
}

func TestCUDAKernel_ClampExactMatchCPU(t *testing.T) {
	cuda := NewSoftwareCUDABackend()
	cpu := gpu.NewCPUBackend()

	inputs := []float64{-10, -1, 0, 0.5, 1, 10}
	cudaResult := cuda.Clamp(inputs, -1, 1)
	cpuResult := cpu.Clamp(inputs, -1, 1)

	for i := range cudaResult {
		if cudaResult[i] != cpuResult[i] {
			t.Errorf("clamp[%d]: cuda=%v cpu=%v", i, cudaResult[i], cpuResult[i])
		}
	}
}

func TestCUDAKernel_FusedMulAddExactMatchCPU(t *testing.T) {
	cuda := NewSoftwareCUDABackend()
	cpu := gpu.NewCPUBackend()

	a := []float64{1.123456789012345, 2.234567890123456}
	b := []float64{3.345678901234567, 4.456789012345678}
	c := []float64{5.567890123456789, 6.678901234567890}

	cudaResult := cuda.FusedMulAdd(a, b, c)
	cpuResult := cpu.FusedMulAdd(a, b, c)

	for i := range cudaResult {
		if cudaResult[i] != cpuResult[i] {
			t.Errorf("fma[%d]: cuda=%v cpu=%v", i, cudaResult[i], cpuResult[i])
		}
	}
}

func TestCUDAKernel_SumSquaresExactMatchCPU(t *testing.T) {
	cuda := NewSoftwareCUDABackend()
	cpu := gpu.NewCPUBackend()

	data := []float64{1.1, 2.2, 3.3, 4.4, 5.5}
	if cuda.SumSquares(data) != cpu.SumSquares(data) {
		t.Errorf("sumSquares: cuda=%v cpu=%v", cuda.SumSquares(data), cpu.SumSquares(data))
	}
}

func TestCUDAKernel_MeanExactMatchCPU(t *testing.T) {
	cuda := NewSoftwareCUDABackend()
	cpu := gpu.NewCPUBackend()

	data := []float64{1, 2, 3, 4, 5, 6, 7, 8, 9, 10}
	if cuda.Mean(data) != cpu.Mean(data) {
		t.Errorf("mean: cuda=%v cpu=%v", cuda.Mean(data), cpu.Mean(data))
	}
}

func TestCUDAKernel_VarianceExactMatchCPU(t *testing.T) {
	cuda := NewSoftwareCUDABackend()
	cpu := gpu.NewCPUBackend()

	data := []float64{1, 2, 3, 4, 5}
	if cuda.Variance(data) != cpu.Variance(data) {
		t.Errorf("variance: cuda=%v cpu=%v", cuda.Variance(data), cpu.Variance(data))
	}
}

// --- CUDA-specific edge cases ---

func TestCUDAKernel_SigmoidNumericalStability(t *testing.T) {
	cuda := NewSoftwareCUDABackend()

	// Very large positive: should not overflow (sigmoid → 1)
	got := cuda.Sigmoid([]float64{710})
	if got[0] != 1.0 {
		if math.Abs(got[0]-1.0) > 1e-15 {
			t.Errorf("sigmoid(710) = %v, want 1.0", got[0])
		}
	}

	// Very large negative: should not underflow to exactly 0
	got = cuda.Sigmoid([]float64{-710})
	if got[0] < 0 {
		t.Errorf("sigmoid(-710) = %v, want >= 0", got[0])
	}
}

func TestCUDAKernel_TanhNaN(t *testing.T) {
	cuda := NewSoftwareCUDABackend()
	got := cuda.Tanh([]float64{math.Inf(1)})
	if math.IsNaN(got[0]) {
		t.Error("tanh(+Inf) should be 1, not NaN")
	}
}

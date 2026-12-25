//go:build unit

package gputest

import (
	"math"
	"testing"

	"github.com/asymmetric-effort/datascience/lib/gpu"
)

// --- Metal kernel precision tests (float32 boundary behavior) ---

func TestMetalKernel_SigmoidPrecision(t *testing.T) {
	metal := NewSoftwareMetalBackend()
	cpu := gpu.NewCPUBackend()

	// Test sigmoid near the transition zone where float32 precision matters
	inputs := []float64{-5, -2, -1, -0.5, 0, 0.5, 1, 2, 5}
	metalResult := metal.Sigmoid(inputs)
	cpuResult := cpu.Sigmoid(inputs)

	for i := range metalResult {
		diff := math.Abs(metalResult[i] - cpuResult[i])
		if diff > 1e-6 {
			t.Errorf("sigmoid(%v): metal=%v cpu=%v diff=%e",
				inputs[i], metalResult[i], cpuResult[i], diff)
		}
	}
}

func TestMetalKernel_TanhPrecision(t *testing.T) {
	metal := NewSoftwareMetalBackend()
	cpu := gpu.NewCPUBackend()

	inputs := []float64{-3, -1, -0.1, 0, 0.1, 1, 3}
	metalResult := metal.Tanh(inputs)
	cpuResult := cpu.Tanh(inputs)

	for i := range metalResult {
		diff := math.Abs(metalResult[i] - cpuResult[i])
		if diff > 1e-6 {
			t.Errorf("tanh(%v): metal=%v cpu=%v diff=%e",
				inputs[i], metalResult[i], cpuResult[i], diff)
		}
	}
}

func TestMetalKernel_ReLUExact(t *testing.T) {
	// ReLU should be exact even in float32 (no transcendentals involved)
	metal := NewSoftwareMetalBackend()
	inputs := []float64{-100, -1, -0.001, 0, 0.001, 1, 100}
	got := metal.ReLU(inputs)

	for i, v := range inputs {
		want := math.Max(0, v)
		// Allow float32 rounding on the positive side
		if math.Abs(got[i]-want) > 1e-6 {
			t.Errorf("relu(%v): got=%v want=%v", v, got[i], want)
		}
	}
}

func TestMetalKernel_FusedMulAddPrecision(t *testing.T) {
	metal := NewSoftwareMetalBackend()
	cpu := gpu.NewCPUBackend()

	// Large values where float32 precision matters
	a := []float64{1e6, 1e-6, 1.234567890}
	b := []float64{1e-6, 1e6, 9.876543210}
	c := []float64{0.5, 0.5, 0.5}

	metalResult := metal.FusedMulAdd(a, b, c)
	cpuResult := cpu.FusedMulAdd(a, b, c)

	for i := range metalResult {
		relErr := math.Abs(metalResult[i]-cpuResult[i]) / math.Max(math.Abs(cpuResult[i]), 1e-15)
		if relErr > 1e-5 {
			t.Errorf("fma[%d]: metal=%v cpu=%v relErr=%e", i, metalResult[i], cpuResult[i], relErr)
		}
	}
}

func TestMetalKernel_VariancePrecision(t *testing.T) {
	metal := NewSoftwareMetalBackend()
	cpu := gpu.NewCPUBackend()

	// Values with known variance
	data := make([]float64, 100)
	for i := range data {
		data[i] = float64(i) / 10.0
	}

	metalVar := metal.Variance(data)
	cpuVar := cpu.Variance(data)

	relErr := math.Abs(metalVar-cpuVar) / cpuVar
	if relErr > 1e-5 {
		t.Errorf("variance: metal=%v cpu=%v relErr=%e", metalVar, cpuVar, relErr)
	}
}

func TestMetalKernel_MeanLargeArray(t *testing.T) {
	metal := NewSoftwareMetalBackend()
	cpu := gpu.NewCPUBackend()

	// Float32 accumulation error grows with array size
	n := 10000
	data := make([]float64, n)
	for i := range data {
		data[i] = 1.0 / float64(n) // Each element = 0.0001, sum should = 1.0
	}

	metalMean := metal.Mean(data)
	cpuMean := cpu.Mean(data)

	// Float32 accumulation over 10k values introduces measurable error
	diff := math.Abs(metalMean - cpuMean)
	if diff > 1e-3 { // generous tolerance for float32 accumulation
		t.Errorf("mean of 10k values: metal=%v cpu=%v diff=%e", metalMean, cpuMean, diff)
	}
	t.Logf("Float32 accumulation drift over %d values: %e", n, diff)
}

func TestMetalKernel_SumSquaresOverflow(t *testing.T) {
	metal := NewSoftwareMetalBackend()

	// float32 max is ~3.4e38, so squaring values > ~1.8e19 would overflow
	// Test with reasonable values
	data := []float64{1000, 2000, 3000}
	got := metal.SumSquares(data)
	want := 1e6 + 4e6 + 9e6       // 14,000,000
	if math.Abs(got-want) > 1.0 { // float32 rounding at this scale
		t.Errorf("sumSquares: got=%v want=%v", got, want)
	}
}

func TestMetalKernel_ClampPreservesFloat32(t *testing.T) {
	metal := NewSoftwareMetalBackend()

	// Values that round differently in float32
	data := []float64{0.1 + 0.2} // 0.30000000000000004 in float64
	got := metal.Clamp(data, 0, 1)

	// In float32, 0.1+0.2 rounds to exactly 0.3
	if got[0] < 0 || got[0] > 1 {
		t.Errorf("clamp result out of range: %v", got[0])
	}
}

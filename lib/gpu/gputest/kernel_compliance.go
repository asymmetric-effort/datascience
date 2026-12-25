package gputest

import (
	"math"
	"testing"

	"github.com/asymmetric-effort/datascience/lib/gpu"
)

// RunKernelComplianceSuite tests all KernelBackend methods with known inputs.
// tol is the numerical tolerance (1e-12 for float64 backends, 1e-6 for float32).
func RunKernelComplianceSuite(t *testing.T, b gpu.KernelBackend, tol float64) {
	t.Helper()

	// --- Activation functions ---

	t.Run("ReLU/positive", func(t *testing.T) {
		got := b.ReLU([]float64{1, 2, 3})
		want := []float64{1, 2, 3}
		if !FloatsNear(got, want, tol) {
			t.Errorf("got %v, want %v", got, want)
		}
	})

	t.Run("ReLU/negative", func(t *testing.T) {
		got := b.ReLU([]float64{-1, -2, -3})
		want := []float64{0, 0, 0}
		if !FloatsNear(got, want, tol) {
			t.Errorf("got %v, want %v", got, want)
		}
	})

	t.Run("ReLU/mixed", func(t *testing.T) {
		got := b.ReLU([]float64{-2, 0, 3, -1, 5})
		want := []float64{0, 0, 3, 0, 5}
		if !FloatsNear(got, want, tol) {
			t.Errorf("got %v, want %v", got, want)
		}
	})

	t.Run("Sigmoid/zero", func(t *testing.T) {
		got := b.Sigmoid([]float64{0})
		if math.Abs(got[0]-0.5) > tol {
			t.Errorf("sigmoid(0) = %v, want 0.5", got[0])
		}
	})

	t.Run("Sigmoid/large_positive", func(t *testing.T) {
		got := b.Sigmoid([]float64{10})
		if got[0] < 0.9999 {
			t.Errorf("sigmoid(10) = %v, want ~1.0", got[0])
		}
	})

	t.Run("Sigmoid/large_negative", func(t *testing.T) {
		got := b.Sigmoid([]float64{-10})
		if got[0] > 0.0001 {
			t.Errorf("sigmoid(-10) = %v, want ~0.0", got[0])
		}
	})

	t.Run("Sigmoid/symmetry", func(t *testing.T) {
		pos := b.Sigmoid([]float64{2})
		neg := b.Sigmoid([]float64{-2})
		// sigmoid(x) + sigmoid(-x) = 1
		if math.Abs(pos[0]+neg[0]-1.0) > tol {
			t.Errorf("sigmoid(2) + sigmoid(-2) = %v, want 1.0", pos[0]+neg[0])
		}
	})

	t.Run("Sigmoid/range", func(t *testing.T) {
		inputs := []float64{-5, -1, 0, 1, 5}
		got := b.Sigmoid(inputs)
		for i, v := range got {
			if v < 0 || v > 1 {
				t.Errorf("sigmoid(%v) = %v, want in [0,1]", inputs[i], v)
			}
		}
		// Should be monotonically increasing
		for i := 1; i < len(got); i++ {
			if got[i] < got[i-1] {
				t.Errorf("sigmoid not monotonic: %v > %v", got[i-1], got[i])
			}
		}
	})

	t.Run("Tanh/zero", func(t *testing.T) {
		got := b.Tanh([]float64{0})
		if math.Abs(got[0]) > tol {
			t.Errorf("tanh(0) = %v, want 0", got[0])
		}
	})

	t.Run("Tanh/symmetry", func(t *testing.T) {
		pos := b.Tanh([]float64{1.5})
		neg := b.Tanh([]float64{-1.5})
		// tanh(-x) = -tanh(x)
		if math.Abs(pos[0]+neg[0]) > tol {
			t.Errorf("tanh(1.5) + tanh(-1.5) = %v, want 0", pos[0]+neg[0])
		}
	})

	t.Run("Tanh/range", func(t *testing.T) {
		inputs := []float64{-10, -1, 0, 1, 10}
		got := b.Tanh(inputs)
		for i, v := range got {
			if v < -1 || v > 1 {
				t.Errorf("tanh(%v) = %v, want in [-1,1]", inputs[i], v)
			}
		}
	})

	t.Run("Tanh/saturation", func(t *testing.T) {
		got := b.Tanh([]float64{20})
		if math.Abs(got[0]-1.0) > tol {
			t.Errorf("tanh(20) = %v, want ~1.0", got[0])
		}
	})

	// --- Clamp ---

	t.Run("Clamp/within_range", func(t *testing.T) {
		got := b.Clamp([]float64{0.5}, 0, 1)
		if math.Abs(got[0]-0.5) > tol {
			t.Errorf("clamp(0.5, 0, 1) = %v, want 0.5", got[0])
		}
	})

	t.Run("Clamp/below_min", func(t *testing.T) {
		got := b.Clamp([]float64{-5}, 0, 1)
		if math.Abs(got[0]-0) > tol {
			t.Errorf("clamp(-5, 0, 1) = %v, want 0", got[0])
		}
	})

	t.Run("Clamp/above_max", func(t *testing.T) {
		got := b.Clamp([]float64{5}, 0, 1)
		if math.Abs(got[0]-1) > tol {
			t.Errorf("clamp(5, 0, 1) = %v, want 1", got[0])
		}
	})

	t.Run("Clamp/mixed", func(t *testing.T) {
		got := b.Clamp([]float64{-10, 0.5, 10}, -1, 1)
		want := []float64{-1, 0.5, 1}
		if !FloatsNear(got, want, tol) {
			t.Errorf("got %v, want %v", got, want)
		}
	})

	t.Run("Clamp/at_boundaries", func(t *testing.T) {
		got := b.Clamp([]float64{0, 1}, 0, 1)
		want := []float64{0, 1}
		if !FloatsNear(got, want, tol) {
			t.Errorf("got %v, want %v", got, want)
		}
	})

	// --- Fused operations ---

	t.Run("FusedMulAdd/basic", func(t *testing.T) {
		a := []float64{1, 2, 3}
		bv := []float64{4, 5, 6}
		cv := []float64{7, 8, 9}
		got := b.FusedMulAdd(a, bv, cv)
		want := []float64{11, 18, 27} // 1*4+7, 2*5+8, 3*6+9
		if !FloatsNear(got, want, tol) {
			t.Errorf("got %v, want %v", got, want)
		}
	})

	t.Run("FusedMulAdd/zeros", func(t *testing.T) {
		a := []float64{0, 0, 0}
		bv := []float64{1, 2, 3}
		cv := []float64{4, 5, 6}
		got := b.FusedMulAdd(a, bv, cv)
		want := []float64{4, 5, 6}
		if !FloatsNear(got, want, tol) {
			t.Errorf("got %v, want %v", got, want)
		}
	})

	t.Run("FusedMulAdd/identity", func(t *testing.T) {
		a := []float64{2, 3}
		bv := []float64{1, 1}
		cv := []float64{0, 0}
		got := b.FusedMulAdd(a, bv, cv)
		want := []float64{2, 3}
		if !FloatsNear(got, want, tol) {
			t.Errorf("got %v, want %v", got, want)
		}
	})

	// --- Reduction variants ---

	t.Run("SumSquares/basic", func(t *testing.T) {
		got := b.SumSquares([]float64{3, 4})
		want := 25.0 // 9 + 16
		if math.Abs(got-want) > tol {
			t.Errorf("got %v, want %v", got, want)
		}
	})

	t.Run("SumSquares/single", func(t *testing.T) {
		got := b.SumSquares([]float64{5})
		want := 25.0
		if math.Abs(got-want) > tol {
			t.Errorf("got %v, want %v", got, want)
		}
	})

	t.Run("SumSquares/negative", func(t *testing.T) {
		got := b.SumSquares([]float64{-3, -4})
		want := 25.0
		if math.Abs(got-want) > tol {
			t.Errorf("got %v, want %v", got, want)
		}
	})

	t.Run("Mean/basic", func(t *testing.T) {
		got := b.Mean([]float64{1, 2, 3, 4, 5})
		want := 3.0
		if math.Abs(got-want) > tol {
			t.Errorf("got %v, want %v", got, want)
		}
	})

	t.Run("Mean/single", func(t *testing.T) {
		got := b.Mean([]float64{42})
		if math.Abs(got-42) > tol {
			t.Errorf("got %v, want 42", got)
		}
	})

	t.Run("Mean/negative", func(t *testing.T) {
		got := b.Mean([]float64{-2, 0, 2})
		if math.Abs(got) > tol {
			t.Errorf("got %v, want 0", got)
		}
	})

	t.Run("Variance/constant", func(t *testing.T) {
		got := b.Variance([]float64{5, 5, 5, 5})
		if math.Abs(got) > tol {
			t.Errorf("variance of constant = %v, want 0", got)
		}
	})

	t.Run("Variance/basic", func(t *testing.T) {
		// Var([1,2,3,4,5]) = mean of squared deviations
		// mean = 3, deviations: [-2,-1,0,1,2], squares: [4,1,0,1,4], mean = 2
		got := b.Variance([]float64{1, 2, 3, 4, 5})
		want := 2.0
		if math.Abs(got-want) > tol {
			t.Errorf("got %v, want %v", got, want)
		}
	})

	t.Run("Variance/symmetric", func(t *testing.T) {
		// [-1, 1] has mean 0, variance 1
		got := b.Variance([]float64{-1, 1})
		want := 1.0
		if math.Abs(got-want) > tol {
			t.Errorf("got %v, want %v", got, want)
		}
	})
}

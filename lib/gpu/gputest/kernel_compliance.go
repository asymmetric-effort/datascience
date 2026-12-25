package gputest

import (
	"testing"

	"github.com/asymmetric-effort/datascience/lib/gpu"
)

// RunKernelComplianceSuite tests all KernelBackend methods with known inputs.
// tol is the numerical tolerance (1e-12 for float64 backends, 1e-6 for float32).
func RunKernelComplianceSuite(t *testing.T, b gpu.KernelBackend, tol float64) {
	t.Helper()

	// --- ReLU ---

	t.Run("ReLU/positive", func(t *testing.T) {
		assertFloatsNear(t, "relu pos", b.ReLU([]float64{1, 2, 3}), []float64{1, 2, 3}, tol)
	})

	t.Run("ReLU/negative", func(t *testing.T) {
		assertFloatsNear(t, "relu neg", b.ReLU([]float64{-1, -2, -3}), []float64{0, 0, 0}, tol)
	})

	t.Run("ReLU/mixed", func(t *testing.T) {
		assertFloatsNear(t, "relu mix", b.ReLU([]float64{-2, 0, 3, -1, 5}), []float64{0, 0, 3, 0, 5}, tol)
	})

	// --- Sigmoid ---

	t.Run("Sigmoid/zero", func(t *testing.T) {
		assertNear(t, "sig(0)", b.Sigmoid([]float64{0})[0], 0.5, tol)
	})

	t.Run("Sigmoid/large_positive", func(t *testing.T) {
		assertTrue(t, "sig(10)>0.9999", b.Sigmoid([]float64{10})[0] > 0.9999)
	})

	t.Run("Sigmoid/large_negative", func(t *testing.T) {
		assertTrue(t, "sig(-10)<0.0001", b.Sigmoid([]float64{-10})[0] < 0.0001)
	})

	t.Run("Sigmoid/symmetry", func(t *testing.T) {
		pos := b.Sigmoid([]float64{2})[0]
		neg := b.Sigmoid([]float64{-2})[0]
		assertNear(t, "sig sym", pos+neg, 1.0, tol)
	})

	t.Run("Sigmoid/range", func(t *testing.T) {
		got := b.Sigmoid([]float64{-5, -1, 0, 1, 5})
		for i, v := range got {
			assertInRange(t, formatIdx("sig range", i), v, 0, 1)
		}
		assertMonotonic(t, "sig mono", got)
	})

	// --- Tanh ---

	t.Run("Tanh/zero", func(t *testing.T) {
		assertNear(t, "tanh(0)", b.Tanh([]float64{0})[0], 0, tol)
	})

	t.Run("Tanh/symmetry", func(t *testing.T) {
		pos := b.Tanh([]float64{1.5})[0]
		neg := b.Tanh([]float64{-1.5})[0]
		assertNear(t, "tanh sym", pos+neg, 0, tol)
	})

	t.Run("Tanh/range", func(t *testing.T) {
		got := b.Tanh([]float64{-10, -1, 0, 1, 10})
		for i, v := range got {
			assertInRange(t, formatIdx("tanh range", i), v, -1, 1)
		}
	})

	t.Run("Tanh/saturation", func(t *testing.T) {
		assertNear(t, "tanh(20)", b.Tanh([]float64{20})[0], 1.0, tol)
	})

	// --- Clamp ---

	t.Run("Clamp/within_range", func(t *testing.T) {
		assertNear(t, "clamp in", b.Clamp([]float64{0.5}, 0, 1)[0], 0.5, tol)
	})

	t.Run("Clamp/below_min", func(t *testing.T) {
		assertNear(t, "clamp lo", b.Clamp([]float64{-5}, 0, 1)[0], 0, tol)
	})

	t.Run("Clamp/above_max", func(t *testing.T) {
		assertNear(t, "clamp hi", b.Clamp([]float64{5}, 0, 1)[0], 1, tol)
	})

	t.Run("Clamp/mixed", func(t *testing.T) {
		assertFloatsNear(t, "clamp mix", b.Clamp([]float64{-10, 0.5, 10}, -1, 1), []float64{-1, 0.5, 1}, tol)
	})

	t.Run("Clamp/at_boundaries", func(t *testing.T) {
		assertFloatsNear(t, "clamp bounds", b.Clamp([]float64{0, 1}, 0, 1), []float64{0, 1}, tol)
	})

	// --- FusedMulAdd ---

	t.Run("FusedMulAdd/basic", func(t *testing.T) {
		assertFloatsNear(t, "fma", b.FusedMulAdd([]float64{1, 2, 3}, []float64{4, 5, 6}, []float64{7, 8, 9}),
			[]float64{11, 18, 27}, tol)
	})

	t.Run("FusedMulAdd/zeros", func(t *testing.T) {
		assertFloatsNear(t, "fma zero", b.FusedMulAdd([]float64{0, 0, 0}, []float64{1, 2, 3}, []float64{4, 5, 6}),
			[]float64{4, 5, 6}, tol)
	})

	t.Run("FusedMulAdd/identity", func(t *testing.T) {
		assertFloatsNear(t, "fma id", b.FusedMulAdd([]float64{2, 3}, []float64{1, 1}, []float64{0, 0}),
			[]float64{2, 3}, tol)
	})

	// --- SumSquares ---

	t.Run("SumSquares/basic", func(t *testing.T) {
		assertNear(t, "ss 3,4", b.SumSquares([]float64{3, 4}), 25.0, tol)
	})

	t.Run("SumSquares/single", func(t *testing.T) {
		assertNear(t, "ss 5", b.SumSquares([]float64{5}), 25.0, tol)
	})

	t.Run("SumSquares/negative", func(t *testing.T) {
		assertNear(t, "ss neg", b.SumSquares([]float64{-3, -4}), 25.0, tol)
	})

	// --- Mean ---

	t.Run("Mean/basic", func(t *testing.T) {
		assertNear(t, "mean", b.Mean([]float64{1, 2, 3, 4, 5}), 3.0, tol)
	})

	t.Run("Mean/single", func(t *testing.T) {
		assertNear(t, "mean single", b.Mean([]float64{42}), 42, tol)
	})

	t.Run("Mean/negative", func(t *testing.T) {
		assertNear(t, "mean neg", b.Mean([]float64{-2, 0, 2}), 0, tol)
	})

	// --- Variance ---

	t.Run("Variance/constant", func(t *testing.T) {
		assertNear(t, "var const", b.Variance([]float64{5, 5, 5, 5}), 0, tol)
	})

	t.Run("Variance/basic", func(t *testing.T) {
		assertNear(t, "var", b.Variance([]float64{1, 2, 3, 4, 5}), 2.0, tol)
	})

	t.Run("Variance/symmetric", func(t *testing.T) {
		assertNear(t, "var sym", b.Variance([]float64{-1, 1}), 1.0, tol)
	})
}
